import time

import scan_engine_real
from scan_engine_real import PerplexityClient, run_real_scan_perplexity


class _Resp:
    def __init__(self, status, body=None, headers=None, text=""):
        self.status_code = status
        self._body = body or {}
        self.headers = headers or {}
        self.text = text

    def json(self):
        return self._body


_OK_BODY = {
    "choices": [{"message": {"content": "Acme Corp is in Toronto."}}],
    "search_results": [{"title": "Acme", "url": "https://acme.com"}],
}


def test_limiter_spaces_request_starts(monkeypatch):
    monkeypatch.setattr(scan_engine_real.settings, "PERPLEXITY_MAX_REQUESTS_PER_SECOND", 20.0)
    limiter = scan_engine_real._StartRateLimiter()
    starts = []
    for _ in range(4):
        limiter.wait()
        starts.append(time.monotonic())
    gaps = [b - a for a, b in zip(starts, starts[1:])]
    assert all(g >= 0.045 for g in gaps)


def test_chat_web_retries_429_using_retry_after(monkeypatch):
    monkeypatch.setattr(scan_engine_real.settings, "PERPLEXITY_MAX_REQUESTS_PER_SECOND", 50.0)
    monkeypatch.setattr(scan_engine_real, "_perplexity_limiter", scan_engine_real._StartRateLimiter())
    sleeps = []
    monkeypatch.setattr(scan_engine_real.time, "sleep", lambda s: sleeps.append(s))
    calls = iter([
        _Resp(429, headers={"Retry-After": "1"}, text='{"error":{"type":"request_rate_limit_exceeded"}}'),
        _Resp(200, body=_OK_BODY),
    ])
    monkeypatch.setattr(scan_engine_real.requests, "post", lambda *a, **k: next(calls))

    answer, hits, _ = PerplexityClient("k", "sonar-pro", 10).chat_web(system="s", user="u", max_retries=4)

    assert "Acme" in answer
    assert hits and hits[0].url == "https://acme.com"
    assert any(1.0 <= s <= 1.5 for s in sleeps)


def test_fallback_run_records_perplexity_error(monkeypatch):
    monkeypatch.setattr(scan_engine_real.settings, "PERPLEXITY_API_KEY", "test-key")
    monkeypatch.setattr(scan_engine_real.settings, "OPENAI_API_KEY", "openai-key")

    def fake_chat_web(self, *, system, user, max_tokens=650, max_retries=None):
        if "Question 2" in user:
            raise RuntimeError("Perplexity API error 429: rate limited")
        return "Acme Corp is in Toronto. acme.com", [scan_engine_real.PerplexityHit(title="Acme", url="https://acme.com")], {}

    monkeypatch.setattr(PerplexityClient, "chat_web", fake_chat_web)
    monkeypatch.setattr(scan_engine_real, "_openai_fallback_answer", lambda **k: ("unclear", [], {}))
    monkeypatch.setattr(scan_engine_real.OpenAIValidator, "validate_answer", lambda self, **k: None)

    _, raw_bundle = run_real_scan_perplexity(
        business_name="Acme Corp",
        website="https://acme.com",
        questions=[("q1", "Question 1"), ("q2", "Question 2")],
    )

    runs = {r["prompt_name"]: r for r in raw_bundle["runs"]}
    assert runs["q2"]["provider"] == "openai_fallback"
    assert "429" in runs["q2"]["perplexity_error"]
    assert runs["q1"]["perplexity_error"] is None
