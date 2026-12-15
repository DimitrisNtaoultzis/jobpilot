"""The analysis workflow as a LangGraph graph: state, nodes and edges."""

import asyncio
import logging
import operator
from dataclasses import dataclass
from typing import Annotated, Any, NotRequired, Protocol, TypedDict

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph, add_messages
from langgraph.graph.state import CompiledStateGraph
from langgraph.runtime import Runtime
from langgraph.types import interrupt

from .cover_letter import write_cover_letter
from .extraction import extract_skills
from .gap_analysis import GapReview, apply_gap_review, review_gaps
from .llm import get_failed_generation
from .matching import compare_skills
from .resource_agent import (
    LAST_TURN_REMINDER,
    MAX_AGENT_TURNS,
    PREFETCH_LIMIT,
    SEARCH_LIMIT,
    TOOLS,
    SearchLearningResources,
    SubmitLearningPlan,
    build_messages,
    format_results,
    parse_plan,
    recover_submit_call,
    select_resources,
)
from .schemas import AnalysisStep, AnalyzeResponse, IncompleteStep, SkillResources

logger = logging.getLogger(__name__)


class AnalysisState(TypedDict):
    """The data that flows between the nodes of the analysis graph.

    Each node reads the state and returns only the keys it changes; LangGraph merges
    them in. Dependencies (the chat model, the resource finder) are not data, so they
    do not belong here: the checkpointer would try to serialize everything in the state.
    """

    # Inputs: set once when the graph starts (already validated by AnalyzeRequest)
    cv_text: str
    job_title: str
    job_description: str
    # Outputs: missing at the start, filled in by the nodes
    job_skills: NotRequired[list[str]]  # extract node
    cv_skills: NotRequired[list[str]]  # extract node
    # compare node; gap_analysis and apply_resource_plan replace it with updated copies
    result: NotRequired[AnalyzeResponse]

    # Resource agent. These keys have a reducer (the 2nd argument of Annotated): what a
    # node returns for them is ADDED to the current value instead of replacing it.
    # The conversation with the LLM; add_messages appends (and updates by message id).
    messages: NotRequired[Annotated[list[AnyMessage], add_messages]]
    # Every search result of this run (prefetch + agent searches); operator.add concatenates
    # lists. Python only accepts resources that appear here (the LLM cannot invent URLs).
    found_resources: NotRequired[Annotated[list[SkillResources], operator.add]]
    # How many times the LLM has answered, to stop the loop (MAX_AGENT_TURNS)
    agent_turns: NotRequired[int]

    # human_review node: the user's answer when the graph resumes after the review
    letter_requested: NotRequired[bool]
    # write_letter node (runs only if the user asked for it); None when the letter
    # could not be written or failed its checks
    cover_letter: NotRequired[str | None]


class FindResources(Protocol):
    """Anything callable like ResourceFinder: the real one, or a fake in tests.

    A Protocol is structural typing ("duck typing" a type checker understands): no
    inheritance needed, matching the call signature is enough.
    """

    def __call__(self, skills: list[str], limit: int = 3) -> list[SkillResources]: ...


@dataclass(frozen=True)
class AnalysisContext:
    """Dependencies for one run, passed with graph.ainvoke(state, context=...).

    The graph is compiled once; every run gets its own context, so tests can pass fakes.
    """

    model: BaseChatModel
    find_resources: FindResources


def mark_incomplete(result: AnalyzeResponse, step: IncompleteStep) -> AnalyzeResponse:
    """A copy of the result that says this step failed and a fallback was used."""
    return result.model_copy(update={"incomplete_steps": [*result.incomplete_steps, step]})


async def extract(state: AnalysisState, runtime: Runtime[AnalysisContext]) -> dict[str, Any]:
    """Node: the LLM extracts the skills of the job posting and of the CV."""
    extraction = await extract_skills(
        runtime.context.model, state["cv_text"], state["job_title"], state["job_description"]
    )
    # Return only the keys this node changes; LangGraph merges them into the state.
    return {"job_skills": extraction.job_skills, "cv_skills": extraction.cv_skills}


def compare(state: AnalysisState) -> dict[str, Any]:
    """Node: plain code compares the two skill lists (no LLM, no dependencies)."""
    return {"result": compare_skills(state["job_skills"], state["cv_skills"])}


async def gap_analysis(state: AnalysisState, runtime: Runtime[AnalysisContext]) -> dict[str, Any]:
    """Node: the LLM reviews the missing skills (covered by the CV? how important?)."""
    result = state["result"]
    try:
        review = await review_gaps(
            runtime.context.model,
            result.missing_skills,
            state["cv_skills"],
            state["job_title"],
            state["job_description"],
        )
    except Exception:
        # Graceful degradation: with an empty review the guardrails keep every missing
        # skill as a must_have gap, so skill_gaps stays complete and consistent.
        logger.exception("Gap review failed")
        review = GapReview(covered=[], gaps=[])
        result = mark_incomplete(result, "gap_review")
    return {"result": apply_gap_review(result, state["cv_skills"], review)}


async def prefetch_resources(
    state: AnalysisState, runtime: Runtime[AnalysisContext]
) -> dict[str, Any]:
    """Node: search resources for every gap and start the conversation with the agent."""
    gaps = state["result"].missing_skills
    try:
        # Blocking work (embedding, sync query) in a worker thread: the event loop
        # keeps serving other requests meanwhile.
        found = await asyncio.to_thread(runtime.context.find_resources, gaps, PREFETCH_LIMIT)
    except Exception:
        # Graceful degradation: the skill analysis is useful on its own, so keep it
        # without resources (the agent could not search either without the database).
        logger.exception("Learning resource search failed")
        # No found_resources: route_after_prefetch skips the agent
        return {"result": mark_incomplete(state["result"], "resources")}
    return {"found_resources": found, "messages": build_messages(gaps, found)}


async def resource_agent(state: AnalysisState, runtime: Runtime[AnalysisContext]) -> dict[str, Any]:
    """Node: one turn of the LLM, which answers with a tool call (search again or submit)."""
    turn = state.get("agent_turns", 0) + 1
    messages = state["messages"]
    tools = TOOLS
    if turn >= MAX_AGENT_TURNS:
        # The last turn must submit, so the turn limit never throws away the work done.
        # Naming the tool in tool_choice is not enough: gpt-oss still tried to search,
        # and Groq rejected the answer (400). A tool the model cannot see, it cannot call.
        tools = [SubmitLearningPlan]
        # Sent with this call only, not stored in the state
        messages = [*messages, HumanMessage(LAST_TURN_REMINDER)]
    # "required": the model must call a tool, never answer with free text
    model = runtime.context.model.bind_tools(tools, tool_choice="required")
    try:
        answer = await model.ainvoke(messages)
    except Exception as exc:
        # The model may have written a good plan as text instead of calling the tool
        rejected = get_failed_generation(exc)
        answer = recover_submit_call(rejected) if rejected else None
        if answer is None:
            # Graceful degradation: no new AI message, so apply_resource_plan finds no
            # plan and falls back to the top prefetch result for every gap.
            logger.exception("Resource agent failed")
            return {"agent_turns": turn}
        logger.warning("Resource agent: recovered a plan written as text")
    return {"messages": [answer], "agent_turns": turn}


async def run_tools(state: AnalysisState, runtime: Runtime[AnalysisContext]) -> dict[str, Any]:
    """Node: run the searches the LLM asked for and answer each tool call.

    Every tool call must get a ToolMessage with its id, or the next LLM call is rejected,
    so even a failed or malformed call gets an answer (an error the LLM can read).
    """
    tool_messages = []
    found = []
    for tool_call in state["messages"][-1].tool_calls:
        query = tool_call["args"].get("query")
        if tool_call["name"] != SearchLearningResources.__name__ or not isinstance(query, str):
            content = "Error: only SearchLearningResources with a text query can run here."
        else:
            try:
                results = await asyncio.to_thread(
                    runtime.context.find_resources, [query], SEARCH_LIMIT
                )
            except Exception:
                logger.exception("Learning resource search failed")
                content = "Search failed. Choose from the results you already have."
            else:
                found.extend(results)
                content = format_results(results)
        tool_messages.append(ToolMessage(content, tool_call_id=tool_call["id"]))
    return {"messages": tool_messages, "found_resources": found}


def apply_resource_plan(state: AnalysisState) -> dict[str, Any]:
    """Node: check the agent's plan (Python guardrails) and put the resources in the result."""
    result = state["result"]
    last = state["messages"][-1]
    # No AI message last (the agent failed): no plan, select_resources falls back
    plan = parse_plan(last) if isinstance(last, AIMessage) else None
    resources = select_resources(result.missing_skills, state["found_resources"], plan)
    if plan is None:
        result = mark_incomplete(result, "resources")
    # Never mutate the state in place: return a new value and let LangGraph store it.
    return {"result": result.model_copy(update={"learning_resources": resources})}


def human_review(state: AnalysisState) -> dict[str, Any]:
    """Node: pause the graph until the user has reviewed the analysis.

    interrupt() saves the state (checkpointer) and ends this run; the result is shown to
    the user. A later run with Command(resume={"write_letter": ...}) and the same
    thread_id starts this node AGAIN from its first line, and then interrupt() returns
    the resume value. So this node does nothing else: no LLM call may run twice.

    Resume with a full decision, never an empty dict: LangGraph reads {} as a map of
    interrupt ids that answers none of them, and the run silently stays paused.
    """
    decision = interrupt(state["result"])
    return {"letter_requested": bool(decision.get("write_letter", False))}


async def write_letter(state: AnalysisState, runtime: Runtime[AnalysisContext]) -> dict[str, Any]:
    """Node: the LLM writes a cover letter from the CV, the job posting and the analysis.

    Runs after human_review, only if the user asked for a letter: the analysis and the
    letter are separate runs, so their tokens do not count against the same minute.
    """
    result = state["result"]
    try:
        # Checked inside, with one rewrite if needed
        letter = await write_cover_letter(
            runtime.context.model,
            state["cv_text"],
            state["job_title"],
            state["job_description"],
            result.matched_skills,
            result.missing_skills,
        )
    except Exception:
        # The analysis is still useful without a letter. Never log the letter itself:
        # it is built from the CV (personal data).
        logger.exception("Cover letter failed")
        return {"cover_letter": None}
    return {"cover_letter": letter}


def route_after_compare(state: AnalysisState) -> str:
    """Conditional edge: review the gaps only when some skills are missing."""
    return "gap_analysis" if state["result"].missing_skills else "human_review"


def route_after_gap_analysis(state: AnalysisState) -> str:
    """Conditional edge: search for resources only when real gaps are left."""
    return "prefetch_resources" if state["result"].missing_skills else "human_review"


def route_after_prefetch(state: AnalysisState) -> str:
    """Conditional edge: start the agent only if the search worked."""
    return "resource_agent" if state.get("found_resources") else "human_review"


def route_after_agent(state: AnalysisState) -> str:
    """Conditional edge: run the requested searches, or finish.

    Finish when the LLM submitted, failed (no AI message last) or used all its turns.
    """
    last = state["messages"][-1]
    if not isinstance(last, AIMessage) or state["agent_turns"] >= MAX_AGENT_TURNS:
        return "apply_resource_plan"
    names = {tool_call["name"] for tool_call in last.tool_calls}
    if SubmitLearningPlan.__name__ in names or not names:
        return "apply_resource_plan"
    return "run_tools"


def route_after_review(state: AnalysisState) -> str:
    """Conditional edge: write the cover letter only if the user asked for it."""
    return "write_letter" if state["letter_requested"] else END


def route_after_letter(state: AnalysisState) -> str:
    """Conditional edge: finish, or pause again if the letter failed.

    A failed letter (e.g. Groq's tokens-per-minute limit) goes back to human_review, so
    the user can ask again later; finishing would force a whole new analysis.
    """
    return END if state["cover_letter"] is not None else "human_review"


# The progress step that each node belongs to, for /analyze/stream. Nodes that are not
# here (compare, apply_resource_plan, human_review) take no noticeable time.
STEP_BY_NODE: dict[str, AnalysisStep] = {
    "extract": "extracting_skills",
    "gap_analysis": "reviewing_gaps",
    "prefetch_resources": "finding_resources",
    "resource_agent": "finding_resources",
    "run_tools": "finding_resources",
}


def build_graph(checkpointer: BaseCheckpointSaver | None = None) -> CompiledStateGraph:
    """Wire the nodes: a workflow (extract, compare, gap_analysis, prefetch_resources)
    with an agent loop (resource_agent <-> run_tools, then apply_resource_plan). Every
    path then stops at human_review; after the user's answer, write_letter may run, and
    a failed letter goes back to human_review (a retry loop through the user).

    human_review needs a checkpointer to save the paused state, so without one a run
    fails when it reaches the interrupt.
    """
    builder = StateGraph(AnalysisState, context_schema=AnalysisContext)

    builder.add_node(extract)  # the node name is the function name
    builder.add_node(compare)
    builder.add_node(gap_analysis)
    builder.add_node(prefetch_resources)
    builder.add_node(resource_agent)
    builder.add_node(run_tools)
    builder.add_node(apply_resource_plan)
    builder.add_node(human_review)
    builder.add_node(write_letter)

    builder.add_edge(START, "extract")
    builder.add_edge("extract", "compare")
    # path_map lists the possible targets, so LangGraph can validate and draw the graph
    builder.add_conditional_edges("compare", route_after_compare, ["gap_analysis", "human_review"])
    builder.add_conditional_edges(
        "gap_analysis", route_after_gap_analysis, ["prefetch_resources", "human_review"]
    )
    builder.add_conditional_edges(
        "prefetch_resources", route_after_prefetch, ["resource_agent", "human_review"]
    )
    # The agent loop: the LLM asks for searches, run_tools answers, the LLM decides again
    builder.add_conditional_edges(
        "resource_agent", route_after_agent, ["run_tools", "apply_resource_plan"]
    )
    builder.add_edge("run_tools", "resource_agent")
    builder.add_edge("apply_resource_plan", "human_review")
    # The human in the loop: the graph pauses here and resumes with the user's answer
    builder.add_conditional_edges("human_review", route_after_review, ["write_letter", END])
    builder.add_conditional_edges("write_letter", route_after_letter, [END, "human_review"])

    # compile() checks the structure (e.g. no node without a way in) and returns a runnable
    return builder.compile(checkpointer=checkpointer)
