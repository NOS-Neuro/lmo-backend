import sys
import uuid
from datetime import datetime, timezone
from types import SimpleNamespace

sys.modules.setdefault(
    "resend",
    SimpleNamespace(api_key=None, Emails=SimpleNamespace(send=lambda params: {"id": "stub"})),
)

import scan_service
from schemas import ScanRequest


def _result(overall):
    return SimpleNamespace(
        ai_visibility_score=overall,
        discovery_score=overall,
        accuracy_score=overall,
        authority_score=overall,
        overall_score=overall,
        visibility_status="partially_seen",
        confidence_level="medium",
        evidence_summary="Summary",
        verified_facts=[],
        unclear_facts=[],
        missing_signals=[],
        limitations=[],
        proof_signals=[],
        package_recommendation="Standard LMO",
        package_explanation="Explanation",
        strategy_summary="Strategy",
        findings=[],
        entity_status="CONFIRMED",
        entity_confidence=90,
        warnings=None,
    )


def _bundle(model, statuses):
    return {
        "model": model,
        "runs": [],
        "timings": {
            "queries": [
                {"prompt_name": f"q{i}", "status": s, "citation_count": 2 if s == "ok" else 0}
                for i, s in enumerate(statuses)
            ]
        },
    }


def _payload():
    return ScanRequest(
        businessName="Acme Corp",
        industry="Software",
        website="https://acme.com",
        contactEmail="owner@acme.com",
        requestContact=False,
        captchaToken="valid-captcha-token",
        models=[],
        competitors=[],
        questions=[],
    )


def _run(monkeypatch, fake_scan):
    monkeypatch.setitem(sys.modules, "scan_engine_real", SimpleNamespace(run_real_scan_perplexity=fake_scan))
    return scan_service._perform_scan(
        scan_id=uuid.uuid4(),
        created_at=datetime.now(timezone.utc),
        payload=_payload(),
        request_id="req",
        scan_id_str="scan",
    )


def test_no_gemini_key_returns_perplexity_only(monkeypatch):
    monkeypatch.setattr(scan_service.settings, "GEMINI_API_KEY", None)
    engines = []

    def fake_scan(**kwargs):
        engines.append(kwargs.get("engine", "perplexity"))
        return _result(60), _bundle("sonar-pro", ["ok", "fallback"])

    result, raw_llm = _run(monkeypatch, fake_scan)

    assert engines == ["perplexity"]
    assert [e.engine for e in result.engine_scores] == ["perplexity"]
    assert result.engine_scores[0].questions_without_web_search == 1
    assert result.engine_scores[0].citation_count == 2
    assert "engines" not in raw_llm


def test_gemini_scores_sit_beside_perplexity_and_leave_main_score_alone(monkeypatch):
    monkeypatch.setattr(scan_service.settings, "GEMINI_API_KEY", "g-key")
    monkeypatch.setattr(scan_service.settings, "GEMINI_ENGINE_ENABLED", True)

    def fake_scan(**kwargs):
        if kwargs.get("engine") == "gemini":
            return _result(40), _bundle("gemini-test", ["ok", "ok"])
        return _result(70), _bundle("sonar-pro", ["ok", "ok"])

    result, raw_llm = _run(monkeypatch, fake_scan)

    assert result.overall_score == 70
    scores = {e.engine: e for e in result.engine_scores}
    assert scores["perplexity"].overall_score == 70
    assert scores["gemini"].overall_score == 40
    assert scores["gemini"].status == "completed"
    assert raw_llm["engines"]["gemini"]["model"] == "gemini-test"
    assert [e["engine"] for e in raw_llm["engine_scores"]] == ["perplexity", "gemini"]


def test_gemini_failure_does_not_fail_the_scan(monkeypatch):
    monkeypatch.setattr(scan_service.settings, "GEMINI_API_KEY", "g-key")
    monkeypatch.setattr(scan_service.settings, "GEMINI_ENGINE_ENABLED", True)

    def fake_scan(**kwargs):
        if kwargs.get("engine") == "gemini":
            raise RuntimeError("Gemini API error 500: boom")
        return _result(70), _bundle("sonar-pro", ["ok"])

    result, raw_llm = _run(monkeypatch, fake_scan)

    assert result.overall_score == 70
    scores = {e.engine: e for e in result.engine_scores}
    assert scores["gemini"].status == "failed"
    assert scores["gemini"].overall_score is None
    assert raw_llm["engines"]["gemini"]["status"] == "failed"


def test_gemini_can_be_switched_off(monkeypatch):
    monkeypatch.setattr(scan_service.settings, "GEMINI_API_KEY", "g-key")
    monkeypatch.setattr(scan_service.settings, "GEMINI_ENGINE_ENABLED", False)
    engines = []

    def fake_scan(**kwargs):
        engines.append(kwargs.get("engine", "perplexity"))
        return _result(70), _bundle("sonar-pro", ["ok"])

    result, _ = _run(monkeypatch, fake_scan)

    assert engines == ["perplexity"]
    assert [e.engine for e in result.engine_scores] == ["perplexity"]
