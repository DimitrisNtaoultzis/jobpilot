import asyncio
import json
import uuid
from contextlib import asynccontextmanager

import httpx2
import pytest
from fakes import FakeModel, FakeResourceFinder, rate_limit_error, submit_call
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import ValidationError

from jobpilot.ai_service.checkpoints import create_serializer
from jobpilot.ai_service.extraction import SkillExtraction
from jobpilot.ai_service.gap_analysis import GapReview, ReviewedGap
from jobpilot.ai_service.graph import build_graph
from jobpilot.ai_service.llm import get_chat_model
from jobpilot.ai_service.main import (
    BUSY_RETRY_AFTER,
    app,
    get_analysis_graph,
    get_resource_finder,
    get_run_lock,
)
from jobpilot.ai_service.schemas import (
    MAX_CV_LENGTH,
    MAX_JOB_DESCRIPTION_LENGTH,
    AnalyzeResponse,
    ResourceMatch,
    ReviewDecision,
    SkillResources,
)

VALID_PAYLOAD = {
    "cv_text": "Python developer",
    "job_title": "Backend Engineer",
    "job_description": "We need Python",
}

LETTER = "Dear hiring team,\n\nI build Python services."


DOCKER_RESOURCES = SkillResources(
    skill="Docker",
    resources=[
        ResourceMatch(
            title="Docker Get Started",
            url="https://docs.docker.com/get-started/",
            description="Official Docker tutorial.",
            similarity=0.8,
        )
    ],
)


@pytest.fixture
def api_client():
    # Not named "client": that name belongs to pytest-django's Django test client.
    # TestClient without "with" does not run the lifespan: no pool, no model loading.
    return TestClient(app)


@pytest.fixture
def fake_model():
    model = FakeModel(
        SkillExtraction(job_skills=["Python", "Docker"], cv_skills=["python"]),
        GapReview(covered=[], gaps=[ReviewedGap(skill="Docker", priority="nice_to_have")]),
        # The resource agent submits at once (it runs only when the finder finds something)
        turns=[submit_call(Docker=["https://docs.docker.com/get-started/"])],
        text=LETTER,  # the cover letter, for the tests that resume the run
    )
    # Dependency injection pays off: /analyze gets the fake, its code stays unchanged.
    app.dependency_overrides[get_chat_model] = lambda: model
    yield model
    app.dependency_overrides.pop(get_chat_model)


@pytest.fixture(autouse=True)
def fake_finder():
    """Every test gets a finder that returns no resources (the lifespan never runs here)."""
    finder = FakeResourceFinder()
    app.dependency_overrides[get_resource_finder] = lambda: finder
    yield finder
    app.dependency_overrides.pop(get_resource_finder)


@pytest.fixture(autouse=True)
def in_memory_graph():
    """Every test gets the real graph with an in-memory checkpointer (no database)."""
    graph = build_graph(InMemorySaver(serde=create_serializer()))
    app.dependency_overrides[get_analysis_graph] = lambda: graph
    yield graph
    app.dependency_overrides.pop(get_analysis_graph)


@pytest.fixture(autouse=True)
def run_lock():
    """Every test gets its own lock: an asyncio.Lock cannot be shared between event loops."""
    lock = asyncio.Lock()
    app.dependency_overrides[get_run_lock] = lambda: lock
    yield lock
    app.dependency_overrides.pop(get_run_lock)


def test_health(api_client):
    response = api_client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_analyze_returns_the_response_shape(api_client, fake_model):
    response = api_client.post("/analyze", json=VALID_PAYLOAD)

    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"thread_id", "analysis"}
    uuid.UUID(body["thread_id"])  # raises if it is not a valid UUID
    assert set(body["analysis"]) == {
        "required_skills",
        "matched_skills",
        "missing_skills",
        "match_score",
        "skill_gaps",
        "learning_resources",
        "incomplete_steps",
    }


def test_analyze_compares_the_extracted_skills(api_client, fake_model):
    response = api_client.post("/analyze", json=VALID_PAYLOAD)

    assert response.json()["analysis"] == {
        "required_skills": ["Python", "Docker"],
        "matched_skills": ["Python"],
        "missing_skills": ["Docker"],
        "match_score": 0.5,
        "skill_gaps": [{"skill": "Docker", "priority": "nice_to_have"}],  # from the review
        "learning_resources": [],  # the default fake finder finds nothing
        "incomplete_steps": [],
    }


def test_analyze_searches_resources_for_the_missing_skills(api_client, fake_model, fake_finder):
    fake_finder.results = [DOCKER_RESOURCES]

    response = api_client.post("/analyze", json=VALID_PAYLOAD)

    assert fake_finder.skills == ["Docker"]  # only the missing skills, not "Python"
    assert response.json()["analysis"]["learning_resources"] == [DOCKER_RESOURCES.model_dump()]


def test_analyze_skips_the_search_when_nothing_is_missing(api_client, fake_model, fake_finder):
    fake_model.responses[SkillExtraction] = SkillExtraction(
        job_skills=["Python"], cv_skills=["Python"]
    )

    response = api_client.post("/analyze", json=VALID_PAYLOAD)

    assert fake_finder.skills is None  # never called: no database round trip
    assert response.json()["analysis"]["learning_resources"] == []


def test_analyze_still_succeeds_when_the_search_fails(api_client, fake_model, fake_finder):
    fake_finder.error = RuntimeError("database is down")

    response = api_client.post("/analyze", json=VALID_PAYLOAD)

    # Graceful degradation: the skill analysis is returned without resources
    assert response.status_code == 200
    assert response.json()["analysis"]["missing_skills"] == ["Docker"]
    assert response.json()["analysis"]["learning_resources"] == []
    assert response.json()["analysis"]["incomplete_steps"] == ["resources"]
    assert "database is down" not in response.text


def test_analyze_uses_strict_structured_output_and_sends_the_texts(api_client, fake_model):
    api_client.post("/analyze", json=VALID_PAYLOAD)

    call = fake_model.call_for(SkillExtraction)
    assert call.kwargs == {"method": "json_schema", "strict": True}
    user_message = call.messages[-1].content
    assert "Python developer" in user_message  # the CV text
    assert "We need Python" in user_message  # the job description


def test_analyze_returns_502_when_the_model_fails(api_client, fake_model):
    fake_model.errors[SkillExtraction] = RuntimeError("Groq is down")

    response = api_client.post("/analyze", json=VALID_PAYLOAD)

    assert response.status_code == 502
    assert "Groq is down" not in response.text  # internal details stay in the logs


def test_analyze_returns_503_with_retry_after_when_rate_limited(api_client, fake_model):
    fake_model.errors[SkillExtraction] = rate_limit_error(retry_after="7")

    response = api_client.post("/analyze", json=VALID_PAYLOAD)

    assert response.status_code == 503
    assert response.headers["Retry-After"] == "7"
    assert "secret details" not in response.text


def test_analyze_still_succeeds_when_the_gap_review_fails(api_client, fake_model):
    fake_model.errors[GapReview] = RuntimeError("Groq is down")

    response = api_client.post("/analyze", json=VALID_PAYLOAD)

    # Graceful degradation: plain matching is kept, every gap is a cautious must_have
    assert response.status_code == 200
    assert response.json()["analysis"]["skill_gaps"] == [
        {"skill": "Docker", "priority": "must_have"}
    ]


def start_analysis(api_client):
    """Run /analyze and return the thread id of the paused run."""
    response = api_client.post("/analyze", json=VALID_PAYLOAD)
    assert response.status_code == 200
    return response.json()["thread_id"]


def resume(api_client, thread_id, write_letter):
    return api_client.post(f"/analyze/{thread_id}/resume", json={"write_letter": write_letter})


def test_resume_writes_the_letter_when_asked(api_client, fake_model):
    thread_id = start_analysis(api_client)

    response = resume(api_client, thread_id, write_letter=True)

    assert response.status_code == 200
    assert response.json() == {"cover_letter": LETTER}


def test_resume_without_a_letter_when_the_user_declines(api_client, fake_model):
    thread_id = start_analysis(api_client)

    response = resume(api_client, thread_id, write_letter=False)

    assert response.status_code == 200
    assert response.json() == {"cover_letter": None}
    assert fake_model.text_calls_made() == []  # no tokens spent on a letter


def test_resume_returns_404_for_an_unknown_analysis(api_client, fake_model):
    response = resume(api_client, uuid.uuid4(), write_letter=True)

    assert response.status_code == 404


def test_resume_returns_409_when_the_analysis_is_finished(api_client, fake_model):
    thread_id = start_analysis(api_client)
    resume(api_client, thread_id, write_letter=True)

    response = resume(api_client, thread_id, write_letter=True)

    assert response.status_code == 409
    assert len(fake_model.text_calls_made()) == 1  # the letter was not written twice


def test_resume_rejects_an_empty_decision(api_client, fake_model):
    thread_id = start_analysis(api_client)

    response = api_client.post(f"/analyze/{thread_id}/resume", json={})

    assert response.status_code == 422
    # The run is still paused, so a valid decision works afterwards
    assert resume(api_client, thread_id, write_letter=False).status_code == 200


def test_resume_rejects_a_thread_id_that_is_not_a_uuid(api_client, fake_model):
    response = resume(api_client, "not-a-uuid", write_letter=True)

    assert response.status_code == 422


def test_resume_returns_502_when_the_letter_fails_and_can_be_retried(api_client, fake_model):
    fake_model.text = [RuntimeError("Groq is down"), LETTER]
    thread_id = start_analysis(api_client)

    failed = resume(api_client, thread_id, write_letter=True)

    assert failed.status_code == 502
    assert "Groq is down" not in failed.text
    # The run paused again at the review: the same request works later
    retried = resume(api_client, thread_id, write_letter=True)
    assert retried.status_code == 200
    assert retried.json() == {"cover_letter": LETTER}


def test_analyze_rejects_a_missing_field(api_client):
    payload = {k: v for k, v in VALID_PAYLOAD.items() if k != "job_description"}

    response = api_client.post("/analyze", json=payload)

    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", "job_description"]


# Empty, whitespace only (stripped first), and one character over the limit.
@pytest.mark.parametrize("cv_text", ["", "   ", "x" * (MAX_CV_LENGTH + 1)])
def test_analyze_rejects_invalid_cv_text(api_client, cv_text):
    response = api_client.post("/analyze", json={**VALID_PAYLOAD, "cv_text": cv_text})

    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", "cv_text"]


def test_analyze_rejects_a_too_long_job_description(api_client):
    too_long = "x" * (MAX_JOB_DESCRIPTION_LENGTH + 1)

    response = api_client.post("/analyze", json={**VALID_PAYLOAD, "job_description": too_long})

    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", "job_description"]


def test_response_schema_rejects_a_score_above_one():
    with pytest.raises(ValidationError):
        AnalyzeResponse(required_skills=[], matched_skills=[], missing_skills=[], match_score=1.5)


def test_review_decision_accepts_a_boolean():
    assert ReviewDecision.model_validate({"write_letter": True}).write_letter is True
    assert ReviewDecision.model_validate({"write_letter": False}).write_letter is False


@pytest.mark.parametrize(
    "body",
    [
        {},  # LangGraph would read Command(resume={}) as no answer and stay paused
        {"write_leter": True},  # a typo must not pass as "no letter"
        {"write_letter": True, "extra": 1},
        {"write_letter": "yes"},  # strict: only a JSON boolean
        {"write_letter": 1},
        {"write_letter": None},
    ],
)
def test_review_decision_rejects_anything_but_one_boolean(body):
    with pytest.raises(ValidationError):
        ReviewDecision.model_validate(body)


# --- One graph run at a time ---


class SlowGraph:
    """Wraps the real graph: every run takes a moment, and overlapping runs are counted."""

    def __init__(self, graph):
        self.graph = graph
        self.active = 0
        self.max_active = 0

    async def aget_state(self, config):
        return await self.graph.aget_state(config)

    @asynccontextmanager
    async def slow_run(self):
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        try:
            await asyncio.sleep(0.05)  # lets the other requests run meanwhile
            yield
        finally:
            self.active -= 1

    async def ainvoke(self, *args, **kwargs):
        async with self.slow_run():
            return await self.graph.ainvoke(*args, **kwargs)

    async def astream(self, *args, **kwargs):
        async with self.slow_run():
            async for item in self.graph.astream(*args, **kwargs):
                yield item


@pytest.fixture
def slow_graph(in_memory_graph):
    graph = SlowGraph(in_memory_graph)
    app.dependency_overrides[get_analysis_graph] = lambda: graph
    return graph  # in_memory_graph removes the override


def post_together(*requests):
    """Send several (path, body) POST requests at the same time, in one event loop.

    TestClient is synchronous: it would send them one after the other.
    """

    async def send_all():
        transport = httpx2.ASGITransport(app=app)
        async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
            return await asyncio.gather(*(client.post(path, json=body) for path, body in requests))

    return asyncio.run(send_all())


def test_two_resumes_at_the_same_time_write_one_letter(api_client, fake_model, slow_graph):
    thread_id = start_analysis(api_client)
    request = (f"/analyze/{thread_id}/resume", {"write_letter": True})

    responses = post_together(request, request)

    assert sorted(response.status_code for response in responses) == [200, 409]
    assert len(fake_model.text_calls_made()) == 1


def test_two_analyses_never_run_at_the_same_time(fake_model, slow_graph):
    responses = post_together(("/analyze", VALID_PAYLOAD), ("/analyze", VALID_PAYLOAD))

    assert [response.status_code for response in responses] == [200, 200]
    assert slow_graph.max_active == 1


def hold(lock):
    """Take the lock, as if another run were active.

    Tests that need a busy service do this instead of racing two requests: which of the
    two gets the lock first is not fixed (FastAPI resolves sync dependencies in threads).
    """
    asyncio.run(lock.acquire())


def test_a_request_that_waits_too_long_gets_503(api_client, fake_model, run_lock, monkeypatch):
    monkeypatch.setattr("jobpilot.ai_service.main.RUN_WAIT_SECONDS", 0.01)
    hold(run_lock)

    response = api_client.post("/analyze", json=VALID_PAYLOAD)

    assert response.status_code == 503
    assert response.headers["Retry-After"] == str(BUSY_RETRY_AFTER)
    assert fake_model.calls == []  # nothing ran without the lock


def test_a_failed_analysis_lets_the_next_one_run(api_client, fake_model, run_lock):
    fake_model.errors[SkillExtraction] = RuntimeError("Groq is down")
    assert api_client.post("/analyze", json=VALID_PAYLOAD).status_code == 502

    assert not run_lock.locked()
    fake_model.errors.clear()
    assert api_client.post("/analyze", json=VALID_PAYLOAD).status_code == 200


# --- /analyze/stream: the analysis as Server-Sent Events ---

STREAM_URL = "/analyze/stream"


def parse_events(response):
    """[(event, data), ...] from the text of an SSE response (pings are skipped)."""
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    events = []
    for block in response.text.split("\n\n"):
        fields = dict(line.split(": ", 1) for line in block.splitlines() if line[:1] != ":")
        if fields:
            events.append((fields["event"], json.loads(fields["data"])))
    return events


def test_the_steps_arrive_in_order_and_the_result_is_last(api_client, fake_model, fake_finder):
    fake_finder.results = [DOCKER_RESOURCES]

    events = parse_events(api_client.post(STREAM_URL, json=VALID_PAYLOAD))

    # finding_resources appears once, although several nodes work on it
    assert events[:-1] == [
        ("step", {"step": "extracting_skills"}),
        ("step", {"step": "reviewing_gaps"}),
        ("step", {"step": "finding_resources"}),
    ]
    name, result = events[-1]
    assert name == "result"
    assert set(result) == {"thread_id", "analysis"}  # the same answer as /analyze
    assert result["analysis"]["learning_resources"] == [DOCKER_RESOURCES.model_dump()]


def test_a_streamed_analysis_can_be_resumed(api_client, fake_model):
    _, result = parse_events(api_client.post(STREAM_URL, json=VALID_PAYLOAD))[-1]

    response = api_client.post(
        f"/analyze/{result['thread_id']}/resume", json={"write_letter": True}
    )

    assert response.status_code == 200
    assert response.json()["cover_letter"]


def test_the_stream_never_contains_the_cv(api_client, fake_model):
    # LangGraph's own events include the whole state: only step names may go out
    payload = {**VALID_PAYLOAD, "cv_text": "Jane Doe, jane@example.com"}

    response = api_client.post(STREAM_URL, json=payload)

    assert parse_events(response)[-1][0] == "result"
    assert "Jane Doe" not in response.text
    assert "jane@example.com" not in response.text


def test_a_rate_limit_becomes_an_error_event(api_client, fake_model):
    fake_model.errors[SkillExtraction] = rate_limit_error(retry_after="7")

    response = api_client.post(STREAM_URL, json=VALID_PAYLOAD)

    name, error = parse_events(response)[-1]
    assert name == "error"
    assert error["retry_after"] == 7
    assert "secret details" not in response.text


def test_any_other_failure_becomes_an_error_event(api_client, fake_model):
    fake_model.errors[SkillExtraction] = RuntimeError("Groq is down")

    response = api_client.post(STREAM_URL, json=VALID_PAYLOAD)

    name, error = parse_events(response)[-1]
    assert name == "error"
    assert error["retry_after"] is None
    assert "Groq is down" not in response.text


def test_a_failed_step_is_reported_in_the_result(api_client, fake_model):
    fake_model.errors[GapReview] = RuntimeError("Groq is down")

    name, result = parse_events(api_client.post(STREAM_URL, json=VALID_PAYLOAD))[-1]

    assert name == "result"
    assert result["analysis"]["incomplete_steps"] == ["gap_review"]


def test_invalid_input_is_a_normal_422(api_client, fake_model):
    # Validation runs before the stream starts, so the status code can still say it
    assert api_client.post(STREAM_URL, json={"cv_text": "x"}).status_code == 422


class LockFreedWhenSomeoneWaits(asyncio.Lock):
    """A lock whose other holder finishes as soon as a request starts to wait for it."""

    async def acquire(self):
        if self.locked():
            asyncio.get_running_loop().call_soon(self.release)
        return await super().acquire()


def test_a_waiting_request_is_told_that_it_is_queued(api_client, fake_model):
    lock = LockFreedWhenSomeoneWaits()
    app.dependency_overrides[get_run_lock] = lambda: lock  # the run_lock fixture removes it
    hold(lock)

    events = parse_events(api_client.post(STREAM_URL, json=VALID_PAYLOAD))

    assert events[0] == ("queued", {})
    assert events[1] == ("step", {"step": "extracting_skills"})
    assert events[-1][0] == "result"


def test_waiting_too_long_becomes_an_error_event(api_client, fake_model, run_lock, monkeypatch):
    monkeypatch.setattr("jobpilot.ai_service.main.RUN_WAIT_SECONDS", 0.01)
    hold(run_lock)

    queued, (name, error) = parse_events(api_client.post(STREAM_URL, json=VALID_PAYLOAD))

    assert queued == ("queued", {})
    assert name == "error"
    assert error["retry_after"] == BUSY_RETRY_AFTER


def test_a_streamed_and_a_normal_analysis_never_run_at_the_same_time(fake_model, slow_graph):
    post_together(("/analyze", VALID_PAYLOAD), (STREAM_URL, VALID_PAYLOAD))

    assert slow_graph.max_active == 1


class HangingModel:
    """A model whose answer never comes; it records that its call was cancelled."""

    def __init__(self):
        self.cancelled = False

    def with_structured_output(self, schema, **kwargs):
        return self

    async def ainvoke(self, messages):
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            self.cancelled = True
            raise


def test_a_client_that_leaves_stops_the_run_and_frees_the_lock(run_lock):
    model = HangingModel()
    app.dependency_overrides[get_chat_model] = lambda: model
    body = json.dumps(VALID_PAYLOAD).encode()
    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1",
        "method": "POST",
        "path": STREAM_URL,
        "raw_path": STREAM_URL.encode(),
        "query_string": b"",
        "headers": [(b"content-type", b"application/json")],
    }

    async def run():
        """Talk ASGI directly: the test clients cannot disconnect in the middle."""
        left = asyncio.Event()
        messages = [{"type": "http.request", "body": body, "more_body": False}]

        async def receive():
            if messages:
                return messages.pop()
            await left.wait()
            return {"type": "http.disconnect"}

        async def send(message):
            if b"extracting_skills" in message.get("body", b""):
                assert run_lock.locked()
                left.set()  # the client leaves after the first step

        async with asyncio.timeout(5):
            await app(scope, receive, send)

    try:
        asyncio.run(run())
    finally:
        app.dependency_overrides.pop(get_chat_model)

    assert model.cancelled
    assert not run_lock.locked()


@pytest.mark.parametrize("path", ["/analyze", STREAM_URL])
def test_both_endpoints_return_the_same_analysis(api_client, fake_model, path):
    response = api_client.post(path, json=VALID_PAYLOAD)

    body = response.json() if path == "/analyze" else parse_events(response)[-1][1]
    assert body["analysis"]["missing_skills"] == ["Docker"]
    assert body["analysis"]["match_score"] == 0.5
