"""Endpoint routing and shared retry.

The pipeline runs bulk work on one server and the judgment passes on another.
Two things had to be true before that was possible: each role has to be
health-checked against the server that actually serves it, and a call that fails
has to be retried rather than silently dropped.
"""

from __future__ import annotations

import httpx
import pytest

from gutenberg_reader import llm
from gutenberg_reader.config import Config
from gutenberg_reader.llm import LLMError, LLMRouter, call_json_with_retries


class _StubClient:
    """Stands in for LLMClient without a server."""

    def __init__(self, base_url, api_key="EMPTY", timeout=300.0, template_kwargs=None):
        self.base_url = base_url
        self.timeout = timeout
        self.template_kwargs = template_kwargs or {}
        self.calls: list[str] = []

    def health_check(self, model=None):
        # Each fake endpoint serves exactly one model, named after its host.
        served = "big-model" if "mac" in self.base_url else "small-model"
        if model and model != served:
            raise LLMError(f"Model {model!r} not found at {self.base_url}")
        return served

    def chat_json(self, model, messages, **kw):
        self.calls.append(model)
        return {"model": model, "endpoint": self.base_url}


@pytest.fixture
def stub(monkeypatch):
    monkeypatch.setattr(llm, "LLMClient", _StubClient)


def test_router_dispatches_by_model(stub):
    r = LLMRouter()
    small = r.register("http://gpu:8000/v1")
    big = r.register("http://mac:8000/v1")

    assert (small, big) == ("small-model", "big-model")
    assert r.chat_json(small, [])["endpoint"] == "http://gpu:8000/v1"
    assert r.chat_json(big, [])["endpoint"] == "http://mac:8000/v1"


def test_validator_is_checked_against_its_own_endpoint(stub):
    """The blocker this replaces: validation_model was health-checked against
    the *processing* endpoint, so pointing --validator at a model only the
    second box serves killed the run at startup."""
    r = LLMRouter()
    r.register("http://gpu:8000/v1")
    assert r.register("http://mac:8000/v1", model="big-model") == "big-model"

    # And the same model name against the wrong endpoint still fails loudly.
    with pytest.raises(LLMError, match="not found"):
        r.register("http://gpu:8000/v1", model="big-model")


def test_unregistered_model_names_what_is_registered(stub):
    r = LLMRouter()
    r.register("http://gpu:8000/v1")
    with pytest.raises(LLMError, match="small-model"):
        r.chat_json("nonexistent", [])


def test_per_role_timeouts_reach_the_client(stub):
    """A large model on other hardware takes far longer per call than a 4B on a
    4090; a structure pass measured against PG 6400 hit the old fixed 300s."""
    r = LLMRouter()
    r.register("http://gpu:8000/v1", timeout=300.0)
    r.register("http://mac:8000/v1", timeout=1800.0)
    assert r._client("small-model").timeout == 300.0
    assert r._client("big-model").timeout == 1800.0


# ── Shared retry ─────────────────────────────────────────────────────────────

class _Flaky:
    def __init__(self, fail_times):
        self.fail_times = fail_times
        self.attempts = 0

    def chat_json(self, model, messages, **kw):
        self.attempts += 1
        if self.attempts <= self.fail_times:
            raise LLMError("boom")
        return {"ok": True}


def test_retry_succeeds_after_transient_failures():
    c = _Flaky(fail_times=2)
    assert call_json_with_retries(c, "m", [], retries=3) == {"ok": True}
    assert c.attempts == 3


def test_retry_returns_none_when_exhausted():
    """None rather than an exception: one bad window costs its own text, not the
    chapter. The caller is then responsible for recording the loss."""
    c = _Flaky(fail_times=99)
    assert call_json_with_retries(c, "m", [], retries=3) is None
    assert c.attempts == 3


# ── Endpoint inheritance ─────────────────────────────────────────────────────

def test_endpoints_inherit_down_the_chain():
    c = Config(book_id="1", base_url="http://gpu:8000/v1")
    assert c.validator_base_url == "http://gpu:8000/v1"
    assert c.structure_base_url == "http://gpu:8000/v1"


def test_structure_follows_the_validator_endpoint():
    """Structure is a judgment call, so it defaults to wherever the validator
    runs rather than to the bulk-work box."""
    c = Config(book_id="1", base_url="http://gpu:8000/v1",
               validator_base_url="http://mac:8000/v1")
    assert c.structure_base_url == "http://mac:8000/v1"
    assert c.validator_base_url == "http://mac:8000/v1"


def test_template_kwargs_are_per_endpoint(stub):
    """Chain-of-thought is waste on the structure pass — measured at 5,131
    completion tokens versus 316 for the same correct answer — but it may be
    worth having elsewhere, so it is set per endpoint rather than globally."""
    r = LLMRouter()
    r.register("http://gpu:8000/v1")
    r.register("http://mac:8000/v1", template_kwargs={"enable_thinking": False})
    assert r._client("small-model").template_kwargs == {}
    assert r._client("big-model").template_kwargs == {"enable_thinking": False}


# ── A stalled response is a short failure with a different retry ──────────────


class _Resp:
    def __init__(self, body):
        self._body = body
        self.status_code = 200

    def raise_for_status(self):
        pass

    def json(self):
        return self._body


def _stalling_client(monkeypatch, answers, whitespace_tokens=(7, 8)):
    """An LLMClient whose HTTP layer returns the given finish reasons in turn.
    Its /tokenize answers with the given ids for any whitespace run, or
    fails like a server without the endpoint when None."""
    client = llm.LLMClient("http://gpu:8000/v1")
    seen: list[dict] = []
    replies = iter(answers)

    def post(url, json):
        if url.endswith("/tokenize"):
            if whitespace_tokens is None:
                raise httpx.ConnectError("no tokenize endpoint")
            assert json["prompt"].strip() == ""
            return _Resp({"tokens": list(whitespace_tokens)})
        seen.append(json)
        finish, content = next(replies)
        return _Resp({"choices": [{"finish_reason": finish,
                                   "message": {"content": content}}],
                      "usage": {"completion_tokens": 16384}})

    monkeypatch.setattr(client._client, "post", post)
    return client, seen


def test_every_request_carries_a_token_cap(monkeypatch):
    """The stall PG 2131 hit — whitespace under guided decoding — ran to the
    65k context, nine minutes a call, three calls a chapter. Capped, it is
    a short failure."""
    client, seen = _stalling_client(monkeypatch, [("stop", '{"ok": 1}')])
    client.chat_json("m", [], schema={"type": "object"})
    assert seen[0]["max_tokens"] == llm.DEFAULT_MAX_TOKENS


def test_a_cut_response_is_reported_as_a_stall(monkeypatch):
    client, _ = _stalling_client(monkeypatch, [("length", '{"roster_issues": [')])
    with pytest.raises(llm.LLMStalled, match="max_tokens"):
        client.chat_json("m", [], schema={"type": "object"})


def test_the_retry_after_a_stall_changes_the_sampling(monkeypatch):
    """Retrying the identical greedy request stalls identically; the retry
    has to change what the model may prefer."""
    client, seen = _stalling_client(monkeypatch, [
        ("length", '{"roster_issues": ['), ("stop", '{"roster_issues": []}')])
    out = call_json_with_retries(client, "m", [], schema={"type": "object"},
                                 retries=3, temperature=0.0)
    assert out == {"roster_issues": []}
    assert "repetition_penalty" not in seen[0] and "logit_bias" not in seen[0]
    # The whitespace the grammar allows anywhere is what the model emits
    # when it wants a token the grammar masks; the retry takes that away
    # and stays greedy, so the repair is as repeatable as the stall.
    assert seen[1]["repetition_penalty"] == llm.STALL_RETRY_REPETITION_PENALTY
    assert seen[1]["logit_bias"] == {"7": llm.STALL_WHITESPACE_BIAS, "8": llm.STALL_WHITESPACE_BIAS}
    assert seen[1]["temperature"] == 0.0


def test_the_whitespace_tokens_are_looked_up_once_per_model(monkeypatch):
    client, seen = _stalling_client(monkeypatch, [
        ("length", "{"), ("length", "{"), ("stop", '{"a": 1}')])
    calls = []
    orig = client.whitespace_token_ids

    def counting(model):
        calls.append(model)
        return orig(model)
    monkeypatch.setattr(client, "whitespace_token_ids", counting)
    assert call_json_with_retries(client, "m", [], retries=3) == {"a": 1}
    assert calls == ["m", "m"]
    assert client._whitespace_tokens == {"m": [7, 8]}


def test_without_a_tokenize_endpoint_the_retry_samples_instead(monkeypatch):
    """A server that cannot name its whitespace tokens still gets a retry
    that differs from the greedy request: sampled, with a seed."""
    client, seen = _stalling_client(monkeypatch, [
        ("length", "{"), ("stop", '{"a": 1}')], whitespace_tokens=None)
    assert call_json_with_retries(client, "m", [], retries=3, temperature=0.0) == {"a": 1}
    assert "logit_bias" not in seen[1]
    assert seen[1]["temperature"] == llm.STALL_RETRY_TEMPERATURE
    assert seen[1]["seed"] == 1
    assert seen[1]["repetition_penalty"] == llm.STALL_RETRY_REPETITION_PENALTY


def test_a_caller_can_cap_the_answer_below_the_default(monkeypatch):
    """An answer of known size is capped tighter, so a stall is a short
    failure; the default stands for everyone else."""
    client, seen = _stalling_client(monkeypatch, [("stop", '{"a": 1}'), ("stop", '{"a": 1}')])
    call_json_with_retries(client, "m", [], retries=1, max_tokens=4096)
    call_json_with_retries(client, "m", [], retries=1)
    assert seen[0]["max_tokens"] == 4096
    assert seen[1]["max_tokens"] == llm.DEFAULT_MAX_TOKENS


def test_an_ordinary_failure_retries_unchanged(monkeypatch):
    client, seen = _stalling_client(monkeypatch, [
        ("stop", "not json"), ("stop", '{"a": 1}')])
    assert call_json_with_retries(client, "m", [], retries=3) == {"a": 1}
    assert "repetition_penalty" not in seen[1]
