import httpx
import pytest
from fakes import rate_limit_error, tool_use_failed_error
from groq import BadRequestError

from jobpilot.ai_service.llm import DEFAULT_RETRY_AFTER, get_failed_generation, get_retry_after


def bad_request(body):
    request = httpx.Request("POST", "https://example.com")
    return BadRequestError("400", response=httpx.Response(400, request=request), body=body)


def test_the_rejected_answer_is_read_from_the_groq_error():
    assert get_failed_generation(tool_use_failed_error("the answer")) == "the answer"


@pytest.mark.parametrize(
    "error",
    [
        RuntimeError("not a Groq error"),
        bad_request({"error": {"code": "other", "failed_generation": "x"}}),
        bad_request({"error": {"code": "tool_use_failed"}}),  # no answer inside
        bad_request({"error": "just text"}),
        bad_request("not JSON"),
        bad_request(None),
    ],
)
def test_other_errors_have_no_rejected_answer(error):
    assert get_failed_generation(error) is None


@pytest.mark.parametrize(
    ("headers", "seconds"),
    [
        ({"retry_after": "7"}, 7),
        ({"retry_after": "7.2"}, 8),  # rounded up: never tell the client to come too early
        ({"retry_after": "soon"}, DEFAULT_RETRY_AFTER),
        ({"retry_after": "inf"}, DEFAULT_RETRY_AFTER),
        ({"retry_after": "-5"}, DEFAULT_RETRY_AFTER),
        ({}, DEFAULT_RETRY_AFTER),
    ],
)
def test_the_wait_is_read_from_a_rate_limit_error(headers, seconds):
    assert get_retry_after(rate_limit_error(**headers)) == seconds


def test_other_errors_have_no_wait():
    assert get_retry_after(RuntimeError("Groq is down")) is None
