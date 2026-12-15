import httpx
import pytest
from fakes import tool_use_failed_error
from groq import BadRequestError

from jobpilot.ai_service.llm import get_failed_generation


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
