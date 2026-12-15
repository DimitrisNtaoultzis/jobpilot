"""Chat model factory: the one place that knows which LLM provider we use.

The rest of the service depends only on LangChain's generic BaseChatModel, so the
provider can change here, and tests can swap in a fake model.
"""

import math

from groq import BadRequestError, RateLimitError
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_groq import ChatGroq

from .config import get_settings

# Seconds to wait after a rate limit when Groq does not say: its token limit is per minute
DEFAULT_RETRY_AFTER = 60


def get_chat_model() -> BaseChatModel:
    """Return the configured chat model (Groq)."""
    settings = get_settings()
    return ChatGroq(
        model=settings.groq_model,
        # Passed explicitly: pydantic-settings reads .env without putting it in os.environ.
        api_key=settings.groq_api_key,
        temperature=0,  # stable output: the same input should give the same extraction
        reasoning_effort="low",  # fewer reasoning tokens (we have an 8K tokens/minute limit)
        timeout=60,  # seconds; every network call needs a timeout
        # Retries on 429, 5xx and network errors. On 429 the SDK waits as long as Groq asks
        # (Retry-After, up to 60 s); one analysis can hit the tokens-per-minute limit twice.
        max_retries=4,
    )


def get_failed_generation(error: Exception) -> str | None:
    """The model's answer inside a Groq "tool_use_failed" error, or None for other errors.

    When a tool call is required but the model answers with text, Groq rejects the
    request (400) and puts that text in the error. It is raw LLM output: validate it.
    """
    if not isinstance(error, BadRequestError) or not isinstance(error.body, dict):
        return None
    details = error.body.get("error")
    if not isinstance(details, dict) or details.get("code") != "tool_use_failed":
        return None
    return details.get("failed_generation")


def get_retry_after(error: Exception) -> int | None:
    """How many seconds to wait after a Groq rate limit error (429), or None for other errors.

    We only see this error after the SDK has used up its own retries (max_retries).
    """
    if not isinstance(error, RateLimitError):
        return None
    try:
        seconds = float(error.response.headers["retry-after"])
    except (KeyError, ValueError):  # no header, or not a number
        return DEFAULT_RETRY_AFTER
    if not math.isfinite(seconds) or seconds <= 0:
        return DEFAULT_RETRY_AFTER
    return math.ceil(seconds)
