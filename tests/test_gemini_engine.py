import scan_engine_real
from scan_engine_real import GeminiClient, run_real_scan_perplexity


class _Resp:
    def __init__(self, status, body=None, headers=None, text=""):
        self.status_code = status
        self._body = body or {}
        self.headers = headers or {}
        self.text = text

    def json(self):
        return self._body


def _interaction(text, annotations):
    return {
        "object": "interaction",
        "status": "completed",
        "steps": [
            {"type": "google_search_call", "arguments": {"queries": ["acme"]}},
            {
                "type": "model_output",
                "content": [{"type": "text", "text": text, "annotations": annotations}],
            },
        ],
    }


def test_gemini_client_reads_text_and_citations(monkeypatch):
    body = _interaction(
        "Acme Corp is in Toronto.",
        [
            {"type": "url_citation", "url": "https://acme.com/about", "title": "Acme"},
            {
                "type": "url_citation",
                "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/abc",
                "title": "yelp.com",
            },
        ],
    )
    captured = {}

    def fake_post(url, headers=None, json=None, timeout=None):
        captured["url"] = url
        captured["json"] = json
        captured["headers"] = headers
        return _Resp(200, body=body)

    monkeypatch.setattr(scan_engine_real.requests, "post", fake_post)

    answer, hits, _ = GeminiClient("k", "gemini-test", 10).chat_web(system="s", user="u", max_tokens=100)

    assert answer == "Acme Corp is in Toronto."
    assert [h.url for h in hits] == ["https://acme.com/about", "https://yelp.com"]
    assert captured["json"]["tools"] == [{"type": "google_search"}]
    assert captured["json"]["generation_config"]["max_output_tokens"] == 100
    assert captured["headers"]["x-goog-api-key"] == "k"


def test_gemini_client_retries_429(monkeypatch):
    monkeypatch.setattr(scan_engine_real.time, "sleep", lambda s: None)
    calls = iter([_Resp(429, headers={"Retry-After": "1"}, text="slow down"), _Resp(200, body=_interaction("ok", []))])
    monkeypatch.setattr(scan_engine_real.requests, "post", lambda *a, **k: next(calls))

    answer, hits, _ = GeminiClient("k", "gemini-test", 10).chat_web(system="s", user="u")

    assert answer == "ok"
    assert hits == []


def test_gemini_engine_never_uses_openai_fallback(monkeypatch):
    monkeypatch.setattr(scan_engine_real.settings, "GEMINI_API_KEY", "g-key")
    monkeypatch.setattr(scan_engine_real.settings, "OPENAI_API_KEY", "openai-key")
    monkeypatch.setattr(scan_engine_real.OpenAIValidator, "validate_answer", lambda self, **k: None)

    def fallback(**k):
        raise AssertionError("Gemini engine must not fall back to OpenAI")

    monkeypatch.setattr(scan_engine_real, "_openai_fallback_answer", fallback)

    def fake_chat_web(self, *, system, user, max_tokens=650, max_retries=None):
        if "Question 2" in user:
            raise RuntimeError("Gemini API error 500: boom")
        return "Acme Corp is in Toronto. acme.com", [scan_engine_real.PerplexityHit(title="Acme", url="https://acme.com")], {}

    monkeypatch.setattr(GeminiClient, "chat_web", fake_chat_web)

    result, raw_bundle = run_real_scan_perplexity(
        business_name="Acme Corp",
        website="https://acme.com",
        questions=[("q1", "Question 1"), ("q2", "Question 2")],
        engine="gemini",
    )

    assert raw_bundle["engine"] == "gemini_grounded_v1"
    assert raw_bundle["provider"] == "gemini"
    assert [r["provider"] for r in raw_bundle["runs"]] == ["gemini"]
    assert raw_bundle["timings"]["query_error_count"] == 1
    assert result.overall_score >= 0
