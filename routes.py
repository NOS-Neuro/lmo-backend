import logging
import uuid
from datetime import datetime, timezone

from fastapi import APIRouter, BackgroundTasks, HTTPException, Query, Request
from fastapi.responses import JSONResponse
from slowapi import Limiter

from config import settings
from db import get_db_conn, get_scan_record, return_db_conn
from schemas import ScanRequest, ScanResponse, ScanStatusResponse
from scan_input_rules import check_scan_request
from scan_service import (
    execute_run_scan,
    get_client_ip_from_request,
    get_rate_limit_key,
    verify_turnstile,
)


logger = logging.getLogger("vizai")
router = APIRouter()
limiter = Limiter(key_func=get_rate_limit_key)


@router.get("/")
def root():
    return {"status": "ok", "service": "VizAI"}


@router.get("/health")
def health():
    services = {
        "api": "operational",
        "database": "not_configured" if not settings.DATABASE_URL else "unknown",
        "email": "operational" if settings.email_notifications_enabled else "not_configured",
        "perplexity": "operational" if settings.PERPLEXITY_API_KEY else "not_configured",
        "openai_fallback": "operational" if settings.OPENAI_API_KEY else "not_configured",
    }

    if settings.DATABASE_URL:
        conn = None
        try:
            conn = get_db_conn()
            if conn:
                with conn.cursor() as cur:
                    cur.execute("SELECT 1")
                    cur.execute("SELECT current_database(), current_user")
                    cur.fetchone()
                services["database"] = "operational"
            else:
                services["database"] = "unavailable"
        except Exception:
            services["database"] = "error"
        finally:
            return_db_conn(conn)

    return {
        "status": "healthy",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "services": services,
        "db_url_present": bool(settings.DATABASE_URL),
    }


@router.post("/run_scan", response_model=ScanResponse)
@limiter.limit("10/minute")
def run_scan(
    payload: ScanRequest,
    request: Request,
    background_tasks: BackgroundTasks,
    async_mode: bool = Query(default=False),
):
    request_id = getattr(request.state, "request_id", "-")

    try:
        client_ip = get_client_ip_from_request(request)
    except Exception:
        client_ip = None

    user_agent = request.headers.get("user-agent")

    # Turn away placeholder names and non-business links before spending the
    # CAPTCHA token, so the visitor can fix the field and resubmit.
    input_problem = check_scan_request(payload.businessName, str(payload.website))
    if input_problem:
        logger.info(
            "Scan rejected due to invalid business input: biz=%s website=%s ip=%s",
            payload.businessName,
            payload.website,
            client_ip,
            extra={"request_id": request_id, "scan_id": "-"},
        )
        raise HTTPException(status_code=400, detail=input_problem)

    captcha_valid = verify_turnstile(payload.captchaToken, client_ip)
    if not captcha_valid:
        logger.warning(
            "Scan rejected due to failed captcha: biz=%s ip=%s",
            payload.businessName,
            client_ip,
            extra={"request_id": request_id, "scan_id": "-"},
        )
        raise HTTPException(
            status_code=400,
            detail="CAPTCHA verification failed. Please refresh the page and try again.",
        )

    response = execute_run_scan(
        payload=payload,
        background_tasks=background_tasks,
        request_id=request_id,
        client_ip=client_ip,
        user_agent=user_agent,
        async_mode=async_mode,
    )
    if async_mode:
        return JSONResponse(status_code=202, content=response, background=background_tasks)
    return response


@router.get("/scan/{scan_id}", response_model=ScanStatusResponse)
def get_scan_status(scan_id: str):
    if not settings.DATABASE_URL:
        raise HTTPException(status_code=501, detail="Database not configured")

    try:
        scan_uuid = uuid.UUID(scan_id)
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid scan ID")

    record = get_scan_record(scan_uuid)
    if not record:
        raise HTTPException(status_code=404, detail="Scan not found")

    status = str(record["scan_status"] or "completed")
    response = {
        "scan_id": scan_id,
        "status": status,
        "created_at": record["created_at"].isoformat() if record["created_at"] else None,
        "completed_at": record["completed_at"].isoformat() if record["completed_at"] else None,
        "failure_message": record["failure_message"],
        "result": None,
    }

    if status == "completed":
        public_summary = ((record.get("raw_llm") or {}).get("public_summary") or {})
        response["result"] = {
            "scan_id": scan_id,
            "created_at": response["created_at"],
            "ai_visibility_score": int(record["overall_score"] or 0),
            "discovery_score": int(record["discovery_score"] or 0),
            "accuracy_score": int(record["accuracy_score"] or 0),
            "authority_score": int(record["authority_score"] or 0),
            "overall_score": int(record["overall_score"] or 0),
            "visibility_status": public_summary.get("visibility_status"),
            "confidence_level": public_summary.get("confidence_level"),
            "evidence_summary": public_summary.get("evidence_summary"),
            "verified_facts": list(public_summary.get("verified_facts") or []),
            "unclear_facts": list(public_summary.get("unclear_facts") or []),
            "missing_signals": list(public_summary.get("missing_signals") or []),
            "limitations": list(public_summary.get("limitations") or []),
            "proof_signals": list(public_summary.get("proof_signals") or []),
            "package_recommendation": str(record["package_recommendation"] or ""),
            "package_explanation": str(record["package_explanation"] or ""),
            "strategy_summary": str(record["strategy_summary"] or ""),
            "findings": list(record["findings"] or []),
            "email_sent": bool(record["email_sent"]),
        }

    return response


@router.get("/scan/{scan_id}/competitors")
def get_scan_competitors(scan_id: str):
    if not settings.DATABASE_URL:
        raise HTTPException(status_code=501, detail="Database not configured")

    try:
        scan_uuid = uuid.UUID(scan_id)
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid scan ID")

    conn = None
    try:
        conn = get_db_conn()
        if not conn:
            raise HTTPException(status_code=503, detail="Database unavailable")

        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT
                  competitor_name,
                  competitor_website,
                  discovery_score,
                  accuracy_score,
                  authority_score,
                  overall_score,
                  created_at
                FROM vizai_competitor_scans
                WHERE parent_scan_id = %s
                ORDER BY overall_score DESC
                """,
                (str(scan_uuid),),
            )
            rows = cur.fetchall()

        competitors = [
            {
                "name": r[0],
                "website": r[1],
                "scores": {
                    "discovery": r[2],
                    "accuracy": r[3],
                    "authority": r[4],
                    "overall": r[5],
                },
                "created_at": r[6].isoformat() if r[6] else None,
            }
            for r in rows
        ]

        return {"scan_id": scan_id, "count": len(rows), "competitors": competitors}
    finally:
        return_db_conn(conn)
