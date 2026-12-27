import asyncio
import json
import sys
from datetime import datetime, timezone
from types import SimpleNamespace
from urllib.parse import urlsplit
from uuid import uuid4

sys.modules.setdefault(
    "resend",
    SimpleNamespace(api_key=None, Emails=SimpleNamespace(send=lambda params: {"id": "stub"})),
)

import main
import routes
import scan_service
import email_service


class ASGIResponse:
    def __init__(self, status_code, headers, body):
        self.status_code = status_code
        self.headers = headers
        self.body = body

    def json(self):
        return json.loads(self.body.decode("utf-8"))


def request_json(app, method, path, payload=None, headers=None):
    async def _run():
        parsed = urlsplit(path)
        clean_path = parsed.path or path
        body = b""
        raw_headers = []
        if payload is not None:
            body = json.dumps(payload).encode("utf-8")
            raw_headers.append((b"content-type", b"application/json"))

        for key, value in (headers or {}).items():
            raw_headers.append((key.lower().encode("utf-8"), value.encode("utf-8")))

        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": method,
            "scheme": "http",
            "path": clean_path,
            "raw_path": clean_path.encode("utf-8"),
            "query_string": parsed.query.encode("utf-8"),
            "headers": raw_headers,
            "client": ("testclient", 123),
            "server": ("testserver", 80),
        }

        messages = []
        sent = False

        async def receive():
            nonlocal sent
            if sent:
                return {"type": "http.disconnect"}
            sent = True
            return {"type": "http.request", "body": body, "more_body": False}

        async def send(message):
            messages.append(message)

        await app(scope, receive, send)

        status_code = None
        response_headers = {}
        response_body = b""
        for message in messages:
            if message["type"] == "http.response.start":
                status_code = message["status"]
                response_headers = {
                    key.decode("utf-8"): value.decode("utf-8")
                    for key, value in message.get("headers", [])
                }
            elif message["type"] == "http.response.body":
                response_body += message.get("body", b"")

        return ASGIResponse(status_code, response_headers, response_body)

    return asyncio.run(_run())


class FakeCursor:
    def __init__(self, rows=None, fetchone_value=None):
        self.rows = rows or []
        self.fetchone_value = fetchone_value
        self.executed = []

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def execute(self, query, params=None):
        self.executed.append((query, params))

    def fetchall(self):
        return list(self.rows)

    def fetchone(self):
        return self.fetchone_value


class FakeConnection:
    def __init__(self, rows=None, fetchone_value=None):
        self.cursor_obj = FakeCursor(rows=rows, fetchone_value=fetchone_value)

    def cursor(self):
        return self.cursor_obj


def make_scan_result():
    return SimpleNamespace(
        ai_visibility_score=79,
        discovery_score=81,
        accuracy_score=79,
        authority_score=77,
        overall_score=79,
        visibility_status="partially_seen",
        confidence_level="medium",
        evidence_summary="VizAI found partially seen visibility with medium confidence.",
        verified_facts=["AI identified the business name in returned answers."],
        unclear_facts=["Recent activity and updates"],
        missing_signals=["Official domain citations"],
        limitations=["Evidence was thin or inconsistent, so confidence is limited."],
        proof_signals=["certifications"],
        package_recommendation="Standard LMO",
        package_explanation="Explanation",
        strategy_summary="Strategy",
        findings=["Finding 1"],
        entity_status="CONFIRMED",
        entity_confidence=92,
        warnings=None,
    )


def make_payload(**overrides):
    payload = {
        "businessName": "Acme Corp",
        "industry": "Software",
        "website": "https://acme.com",
        "contactEmail": "owner@acme.com",
        "requestContact": False,
        "captchaToken": "valid-captcha-token",
        "models": [],
        "competitors": [],
        "questions": [],
    }
    payload.update(overrides)
    return payload


def reset_limiter():
    storage = getattr(routes.limiter, "_storage", None)
    if storage and hasattr(storage, "reset"):
        storage.reset()


def configure_scan_success(monkeypatch, result=None, raw_bundle=None):
    scan_result = result or make_scan_result()
    bundle = raw_bundle or {"runs": []}
    fake_module = SimpleNamespace(
        run_real_scan_perplexity=lambda **kwargs: (scan_result, bundle)
    )
    monkeypatch.setitem(sys.modules, "scan_engine_real", fake_module)


def test_run_scan_persists_before_sending_email(monkeypatch):
    reset_limiter()
    configure_scan_success(monkeypatch)

    events = []

    monkeypatch.setattr(routes, "verify_turnstile", lambda token, remote_ip=None: True)
    monkeypatch.setattr(main.settings, "DATABASE_URL", "postgres://db")
    monkeypatch.setattr(main.settings, "RESEND_API_KEY", "resend-key")
    monkeypatch.setattr(main.settings, "NOTIFY_EMAIL_FROM", "from@example.com")
    monkeypatch.setattr(main.settings, "NOTIFY_EMAIL_TO", "to@example.com")
    monkeypatch.setattr(scan_service, "insert_main_scan", lambda **kwargs: events.append("insert"))
    monkeypatch.setattr(scan_service, "send_scan_results_email", lambda **kwargs: events.append("email") or True)
    monkeypatch.setattr(scan_service, "send_contact_request_notification", lambda **kwargs: events.append("contact") or True)

    response = request_json(main.app, "POST", "/run_scan", payload=make_payload())

    assert response.status_code == 200
    assert events == ["insert", "email"]
    body = response.json()
    assert body["email_sent"] is False
    assert body["ai_visibility_score"] == 79
    assert body["visibility_status"] == "partially_seen"
    assert body["confidence_level"] == "medium"


def test_run_scan_async_mode_returns_processing(monkeypatch):
    reset_limiter()
    configure_scan_success(monkeypatch)

    events = []

    monkeypatch.setattr(routes, "verify_turnstile", lambda token, remote_ip=None: True)
    monkeypatch.setattr(main.settings, "DATABASE_URL", "postgres://db")
    monkeypatch.setattr(main.settings, "SCAN_ASYNC_ENABLED", True)
    monkeypatch.setattr(scan_service, "create_pending_scan", lambda **kwargs: events.append("pending"))
    monkeypatch.setattr(scan_service, "run_scan_job_in_background", lambda **kwargs: events.append("background"))

    response = request_json(main.app, "POST", "/run_scan?async_mode=true", payload=make_payload())

    assert response.status_code == 202
    body = response.json()
    assert body["status"] == "processing"
    assert "scan_id" in body
    assert events == ["pending", "background"]


def test_run_scan_db_failure_returns_generic_error_and_skips_email(monkeypatch):
    reset_limiter()
    configure_scan_success(monkeypatch)

    email_calls = []

    monkeypatch.setattr(routes, "verify_turnstile", lambda token, remote_ip=None: True)
    monkeypatch.setattr(main.settings, "DATABASE_URL", "postgres://db")
    monkeypatch.setattr(main.settings, "RESEND_API_KEY", "resend-key")
    monkeypatch.setattr(main.settings, "NOTIFY_EMAIL_FROM", "from@example.com")
    monkeypatch.setattr(main.settings, "NOTIFY_EMAIL_TO", "to@example.com")
    monkeypatch.setattr(scan_service, "insert_main_scan", lambda **kwargs: (_ for _ in ()).throw(RuntimeError("secret db failure")))
    monkeypatch.setattr(scan_service, "send_scan_results_email", lambda **kwargs: email_calls.append("email") or True)

    response = request_json(main.app, "POST", "/run_scan", payload=make_payload())

    assert response.status_code == 500
    assert response.json() == {
        "error": "Unable to store scan results. Please try again.",
        "detail": "Unable to store scan results. Please try again.",
    }
    assert email_calls == []


def test_run_scan_scan_failure_returns_generic_error(monkeypatch):
    reset_limiter()
    fake_module = SimpleNamespace(
        run_real_scan_perplexity=lambda **kwargs: (_ for _ in ()).throw(RuntimeError("provider secret"))
    )
    monkeypatch.setitem(sys.modules, "scan_engine_real", fake_module)
    monkeypatch.setattr(routes, "verify_turnstile", lambda token, remote_ip=None: True)
    monkeypatch.setattr(main.settings, "DATABASE_URL", None)
    monkeypatch.setattr(main.settings, "RESEND_API_KEY", None)
    monkeypatch.setattr(main.settings, "NOTIFY_EMAIL_FROM", None)
    monkeypatch.setattr(main.settings, "NOTIFY_EMAIL_TO", None)

    response = request_json(main.app, "POST", "/run_scan", payload=make_payload())

    assert response.status_code == 500
    assert response.json() == {
        "error": "Scan processing failed. Please try again.",
        "detail": "Scan processing failed. Please try again.",
    }


def test_run_scan_rate_limit_ignores_spoofed_forwarded_for_by_default(monkeypatch):
    reset_limiter()
    configure_scan_success(monkeypatch)

    monkeypatch.setattr(routes, "verify_turnstile", lambda token, remote_ip=None: True)
    monkeypatch.setattr(main.settings, "DATABASE_URL", None)
    monkeypatch.setattr(main.settings, "RESEND_API_KEY", None)
    monkeypatch.setattr(main.settings, "NOTIFY_EMAIL_FROM", None)
    monkeypatch.setattr(main.settings, "NOTIFY_EMAIL_TO", None)
    monkeypatch.setattr(main.settings, "TRUST_PROXY_HEADERS", False)

    headers_one = {"x-forwarded-for": "1.1.1.1"}
    headers_two = {"x-forwarded-for": "2.2.2.2"}

    for _ in range(10):
        response = request_json(main.app, "POST", "/run_scan", payload=make_payload(), headers=headers_one)
        assert response.status_code == 200

    limited = request_json(main.app, "POST", "/run_scan", payload=make_payload(), headers=headers_one)
    separate_ip = request_json(main.app, "POST", "/run_scan", payload=make_payload(), headers=headers_two)

    assert limited.status_code == 429
    assert separate_ip.status_code == 429


def test_run_scan_rate_limit_can_use_forwarded_for_when_proxy_headers_are_trusted(monkeypatch):
    reset_limiter()
    configure_scan_success(monkeypatch)

    monkeypatch.setattr(routes, "verify_turnstile", lambda token, remote_ip=None: True)
    monkeypatch.setattr(main.settings, "DATABASE_URL", None)
    monkeypatch.setattr(main.settings, "RESEND_API_KEY", None)
    monkeypatch.setattr(main.settings, "NOTIFY_EMAIL_FROM", None)
    monkeypatch.setattr(main.settings, "NOTIFY_EMAIL_TO", None)
    monkeypatch.setattr(main.settings, "TRUST_PROXY_HEADERS", True)

    headers_one = {"x-forwarded-for": "1.1.1.1"}
    headers_two = {"x-forwarded-for": "2.2.2.2"}

    for _ in range(10):
        response = request_json(main.app, "POST", "/run_scan", payload=make_payload(), headers=headers_one)
        assert response.status_code == 200

    limited = request_json(main.app, "POST", "/run_scan", payload=make_payload(), headers=headers_one)
    separate_ip = request_json(main.app, "POST", "/run_scan", payload=make_payload(), headers=headers_two)

    assert limited.status_code == 429
    assert separate_ip.status_code == 200


def test_send_scan_emails_persists_email_status(monkeypatch):
    persisted = []

    monkeypatch.setattr(main.settings, "DATABASE_URL", "postgres://db")
    monkeypatch.setattr(main.settings, "RESEND_API_KEY", "resend-key")
    monkeypatch.setattr(main.settings, "NOTIFY_EMAIL_FROM", "from@example.com")
    monkeypatch.setattr(main.settings, "NOTIFY_EMAIL_TO", "to@example.com")
    monkeypatch.setattr(scan_service, "send_scan_results_email", lambda **kwargs: True)
    monkeypatch.setattr(scan_service, "update_scan_email_status", lambda **kwargs: persisted.append(kwargs))

    scan_service.send_scan_emails_in_background(
        payload=SimpleNamespace(
            contactEmail="owner@acme.com",
            businessName="Acme Corp",
            requestContact=False,
            website="https://acme.com",
            industry="Software",
        ),
        result=SimpleNamespace(
            discovery_score=81,
            accuracy_score=79,
            authority_score=77,
            overall_score=79,
            findings=["Finding 1"],
            package_recommendation="Standard LMO",
            strategy_summary="Strategy",
        ),
        scan_id=uuid4(),
        request_id="req123",
    )

    assert persisted and persisted[0]["email_sent"] is True


def test_health_hides_db_identity(monkeypatch):
    monkeypatch.setattr(main.settings, "DATABASE_URL", "postgres://db")
    monkeypatch.setattr(routes, "get_db_conn", lambda: FakeConnection(fetchone_value=("vizai", "app_user")))
    monkeypatch.setattr(routes, "return_db_conn", lambda conn: None)

    response = request_json(main.app, "GET", "/health")

    assert response.status_code == 200
    body = response.json()
    assert body["services"]["database"] == "operational"
    assert "db_identity" not in body


def test_get_scan_competitors_returns_rows(monkeypatch):
    created_at = datetime.now(timezone.utc)
    rows = [
        ("Competitor A", "https://comp-a.com", 75, 70, 65, 72, created_at),
        ("Competitor B", "https://comp-b.com", 60, 61, 62, 63, created_at),
    ]

    monkeypatch.setattr(main.settings, "DATABASE_URL", "postgres://db")
    monkeypatch.setattr(routes, "get_db_conn", lambda: FakeConnection(rows=rows))
    monkeypatch.setattr(routes, "return_db_conn", lambda conn: None)

    scan_id = str(uuid4())
    response = request_json(main.app, "GET", f"/scan/{scan_id}/competitors")

    assert response.status_code == 200
    body = response.json()
    assert body["scan_id"] == scan_id
    assert body["count"] == 2
    assert body["competitors"][0]["name"] == "Competitor A"
    assert body["competitors"][0]["scores"]["overall"] == 72


def test_get_scan_status_processing(monkeypatch):
    created_at = datetime.now(timezone.utc)
    scan_id = str(uuid4())

    monkeypatch.setattr(main.settings, "DATABASE_URL", "postgres://db")
    monkeypatch.setattr(
        routes,
        "get_scan_record",
        lambda scan_uuid: {
            "scan_id": scan_id,
            "created_at": created_at,
            "completed_at": None,
            "failure_message": None,
            "scan_status": "processing",
            "discovery_score": 0,
            "accuracy_score": 0,
            "authority_score": 0,
            "overall_score": 0,
            "package_recommendation": "Pending",
            "package_explanation": "Pending",
            "strategy_summary": "Pending",
            "findings": [],
            "email_sent": False,
        },
    )

    response = request_json(main.app, "GET", f"/scan/{scan_id}")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "processing"
    assert body["result"] is None


def test_get_scan_status_completed_returns_result(monkeypatch):
    created_at = datetime.now(timezone.utc)
    completed_at = datetime.now(timezone.utc)
    scan_id = str(uuid4())

    monkeypatch.setattr(main.settings, "DATABASE_URL", "postgres://db")
    monkeypatch.setattr(
        routes,
        "get_scan_record",
        lambda scan_uuid: {
            "scan_id": scan_id,
            "created_at": created_at,
            "completed_at": completed_at,
            "failure_message": None,
            "scan_status": "completed",
            "discovery_score": 81,
            "accuracy_score": 79,
            "authority_score": 77,
            "overall_score": 79,
            "package_recommendation": "Standard LMO",
            "package_explanation": "Explanation",
            "strategy_summary": "Strategy",
            "findings": ["Finding 1"],
            "raw_llm": {
                "public_summary": {
                    "visibility_status": "partially_seen",
                    "confidence_level": "medium",
                    "evidence_summary": "VizAI found partially seen visibility with medium confidence.",
                    "verified_facts": ["AI identified the business name in returned answers."],
                    "unclear_facts": ["Recent activity and updates"],
                    "missing_signals": ["Official domain citations"],
                    "limitations": ["Evidence was thin or inconsistent, so confidence is limited."],
                    "proof_signals": ["certifications"],
                }
            },
            "email_sent": False,
        },
    )

    response = request_json(main.app, "GET", f"/scan/{scan_id}")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "completed"
    assert body["result"]["overall_score"] == 79
    assert body["result"]["visibility_status"] == "partially_seen"
    assert body["result"]["confidence_level"] == "medium"


def test_cors_origins_follow_settings(monkeypatch):
    monkeypatch.setattr(main.settings, "FRONTEND_ORIGIN", "https://vizai.io, https://www.vizai.io")

    assert main.settings.cors_allowed_origins == [
        "http://localhost:3000",
        "https://vizai.io",
        "https://www.vizai.io",
        "https://vizai.app",
        "https://lmo-frontend-git-codex-vizai-redesig-41034e-nos-neuros-projects.vercel.app",
    ]


def test_cors_origins_keep_repo_defaults_when_env_is_narrow(monkeypatch):
    monkeypatch.setattr(main.settings, "FRONTEND_ORIGIN", "http://localhost:3000")

    assert "https://vizai.app" in main.settings.cors_allowed_origins
    assert "https://vizai.io" in main.settings.cors_allowed_origins


def test_run_scan_preflight_allows_known_frontend_origin():
    response = request_json(
        main.app,
        "OPTIONS",
        "/run_scan",
        headers={
            "origin": "https://vizai.app",
            "access-control-request-method": "POST",
        },
    )

    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == "https://vizai.app"


def test_run_scan_preflight_allows_redesign_preview_origin():
    preview_origin = (
        "https://lmo-frontend-git-codex-vizai-redesig-41034e-"
        "nos-neuros-projects.vercel.app"
    )
    response = request_json(
        main.app,
        "OPTIONS",
        "/run_scan",
        headers={
            "origin": preview_origin,
            "access-control-request-method": "POST",
        },
    )

    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == preview_origin


def test_contact_request_email_copy_is_clean(monkeypatch):
    sent = {}

    monkeypatch.setattr(main.settings, "RESEND_API_KEY", "resend-key")
    monkeypatch.setattr(main.settings, "NOTIFY_EMAIL_FROM", "from@example.com")
    monkeypatch.setattr(main.settings, "NOTIFY_EMAIL_TO", "to@example.com")
    monkeypatch.setattr(email_service.resend.Emails, "send", lambda params: sent.setdefault("params", params) or {"id": "msg_123"})

    ok = email_service.send_contact_request_notification(
        business_name="Acme Corp",
        contact_email="owner@acme.com",
        website="https://acme.com",
        industry="Software",
        scan_id="scan123",
        overall_score=81,
    )

    assert ok is True
    params = sent["params"]
    assert params["subject"] == "Contact Request: Acme Corp (Score: 81/100)"
    assert "New Contact Request from Scan" in params["html"]
    assert "<strong>Next step:</strong>" in params["html"]


def test_run_scan_rejects_placeholder_business_name_before_captcha(monkeypatch):
    reset_limiter()
    calls = []
    monkeypatch.setattr(routes, "verify_turnstile", lambda token, remote_ip=None: calls.append("captcha") or True)
    monkeypatch.setattr(routes, "execute_run_scan", lambda **kwargs: calls.append("scan"))

    response = request_json(main.app, "POST", "/run_scan", payload=make_payload(businessName="No Company"))

    assert response.status_code == 400
    body = response.json()
    assert "real name" in body["error"]
    assert body["detail"] == body["error"]
    assert calls == []


def test_run_scan_rejects_platform_website_before_captcha(monkeypatch):
    reset_limiter()
    calls = []
    monkeypatch.setattr(routes, "verify_turnstile", lambda token, remote_ip=None: calls.append("captcha") or True)
    monkeypatch.setattr(routes, "execute_run_scan", lambda **kwargs: calls.append("scan"))

    response = request_json(
        main.app,
        "POST",
        "/run_scan",
        payload=make_payload(website="https://albertcancode.itch.io/paper-minecraft-121-update"),
    )

    assert response.status_code == 400
    assert "own website" in response.json()["error"]
    assert calls == []


def test_contact_request_email_tags_social_only_leads(monkeypatch):
    sent = {}

    monkeypatch.setattr(main.settings, "RESEND_API_KEY", "resend-key")
    monkeypatch.setattr(main.settings, "NOTIFY_EMAIL_FROM", "from@example.com")
    monkeypatch.setattr(main.settings, "NOTIFY_EMAIL_TO", "to@example.com")
    monkeypatch.setattr(email_service.resend.Emails, "send", lambda params: sent.setdefault("params", params) or {"id": "msg_123"})

    ok = email_service.send_contact_request_notification(
        business_name="Thader Moveis",
        contact_email="owner@example.com",
        website="https://www.instagram.com/thadermoveis/",
        industry=None,
        scan_id="scan123",
        overall_score=5,
    )

    assert ok is True
    params = sent["params"]
    assert params["subject"] == "[Social-only] Contact Request: Thader Moveis (Score: 5/100)"
    assert "Social-only" in params["html"]
    assert "Instagram profile, no website" in params["html"]


def test_run_scan_accepts_social_profile_link(monkeypatch):
    reset_limiter()
    configure_scan_success(monkeypatch)
    monkeypatch.setattr(routes, "verify_turnstile", lambda token, remote_ip=None: True)
    monkeypatch.setattr(main.settings, "DATABASE_URL", "postgres://db")
    monkeypatch.setattr(main.settings, "RESEND_API_KEY", "")
    monkeypatch.setattr(scan_service, "insert_main_scan", lambda **kwargs: None)

    response = request_json(
        main.app,
        "POST",
        "/run_scan",
        payload=make_payload(website="https://www.instagram.com/thadermoveis/"),
    )

    assert response.status_code == 200
