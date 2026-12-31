"""
Configuration management using Pydantic Settings.
Validates all environment variables at startup for fail-fast behavior.
"""

import os
from typing import Optional
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field, field_validator

DEFAULT_CORS_ORIGINS = (
    "http://localhost:3000",
    "https://vizai.io",
    "https://www.vizai.io",
    "https://vizai.app",
    "https://lmo-frontend-git-codex-vizai-redesig-41034e-nos-neuros-projects.vercel.app",
)


class Settings(BaseSettings):
    """Application settings with validation."""

    # API Keys (at least one required for scanning)
    PERPLEXITY_API_KEY: Optional[str] = Field(
        default=None,
        description="Perplexity API key for web search (primary provider)"
    )
    
       # --------------------------------------------------
    # Security / Anti-Abuse (CAPTCHA)
    # --------------------------------------------------
    TURNSTILE_SECRET_KEY: Optional[str] = Field(
        default=None,
        description="Cloudflare Turnstile secret key for server-side verification"
    )
    TURNSTILE_TIMEOUT: int = Field(
        default=10,
        ge=1,
        le=30,
        description="Turnstile verification timeout (seconds)"
    )

    # Optional AI settings
    OPENAI_API_KEY: Optional[str] = Field(
        default=None,
        description="OpenAI API key for fallback scanning"
    )
    OPENAI_MODEL: str = Field(
        default="gpt-6-luna",
        description="OpenAI model to use for fallback (gpt-4o-mini retires 2027-01-14)"
    )
    OPENAI_VALIDATOR_MODEL: str = Field(
        default="gpt-6-luna",
        description="OpenAI model used by the answer validator"
    )

    # Perplexity settings
    PERPLEXITY_MODEL: str = Field(
        default="sonar-pro",
        description="Perplexity model to use"
    )
    PERPLEXITY_TIMEOUT: int = Field(
        default=90,
        ge=10,
        le=300,
        description="Perplexity API timeout in seconds (10-300, default: 90)"
    )
    PERPLEXITY_MAX_RETRIES: int = Field(
        default=4,
        ge=1,
        le=5,
        description="Maximum Perplexity retries per query"
    )

    # Gemini (second, side-by-side scan engine with Google Search grounding)
    GEMINI_API_KEY: Optional[str] = Field(
        default=None,
        description="Gemini API key; when set, each scan also runs on Gemini and stores its own scores"
    )
    GEMINI_MODEL: str = Field(
        default="gemini-3.5-flash-lite",
        description="Gemini model used for the side-by-side engine"
    )
    GEMINI_TIMEOUT: int = Field(
        default=90,
        ge=10,
        le=300,
        description="Gemini API timeout in seconds"
    )
    GEMINI_ENGINE_ENABLED: bool = Field(
        default=True,
        description="Turn the Gemini side-by-side engine off without removing the key"
    )

    PERPLEXITY_MAX_REQUESTS_PER_SECOND: float = Field(
        default=1.0,
        gt=0,
        le=50,
        description="Start at most this many Perplexity requests per second across all "
                    "scan threads (Tier 0 allows about 1 per second; raise after a tier change)"
    )

    # Database settings
    DATABASE_URL: Optional[str] = Field(
        default=None,
        description="PostgreSQL connection string (optional)"
    )
    DB_POOL_MIN: int = Field(
        default=1,
        ge=1,
        le=10,
        description="Minimum database pool connections"
    )
    DB_POOL_MAX: int = Field(
        default=5,
        ge=1,
        le=50,
        description="Maximum database pool connections"
    )

    # Email settings
    RESEND_API_KEY: Optional[str] = Field(
        default=None,
        description="Resend API key for email notifications"
    )
    NOTIFY_EMAIL_FROM: Optional[str] = Field(
        default=None,
        description="From email address for notifications"
    )
    NOTIFY_EMAIL_TO: Optional[str] = Field(
        default=None,
        description="To email address for notifications"
    )

    # Platform forwarding (WP-22, decision D1 — single lead store)
    # When configured, completed scans are forwarded to the Vizai-discovery
    # platform intake endpoint so Postgres there is the source of truth for leads.
    VIZAI_PLATFORM_URL: Optional[str] = Field(
        default=None,
        description="Base URL of the Vizai-discovery platform (e.g. https://app.vizai.io)"
    )
    VIZAI_PLATFORM_API_KEY: Optional[str] = Field(
        default=None,
        description="Service API key for the platform intake endpoint (matches VIZAI_SERVICE_API_KEY)"
    )
    PLATFORM_FORWARD_TIMEOUT: int = Field(
        default=10,
        ge=1,
        le=60,
        description="Timeout (seconds) for forwarding scan results to the platform"
    )

    # Frontend settings
    FRONTEND_ORIGIN: str = Field(
        default=",".join(DEFAULT_CORS_ORIGINS),
        description="Frontend origin for CORS (no wildcard allowed)"
    )
    TRUST_PROXY_HEADERS: bool = Field(
        default=False,
        description="Trust proxy-forwarded client IP headers for rate limiting/logging"
    )

    # Logging
    LOG_LEVEL: str = Field(
        default="INFO",
        description="Logging level"
    )

    # Performance settings
    MAX_COMPETITOR_SCAN_WORKERS: int = Field(
        default=3,
        ge=1,
        le=10,
        description="Maximum parallel workers for competitor scans (1-10)"
    )
    SCAN_QUERY_MAX_WORKERS: int = Field(
        default=6,
        ge=1,
        le=10,
        description="Maximum parallel workers for primary scan queries (1-10)"
    )
    SCAN_ASYNC_ENABLED: bool = Field(
        default=True,
        description="Allow opt-in async scan execution with polling"
    )
    
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore"
    )

    @field_validator("LOG_LEVEL")
    @classmethod
    def validate_log_level(cls, v: str) -> str:
        """Validate log level is valid."""
        valid_levels = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        v_upper = v.upper()
        if v_upper not in valid_levels:
            raise ValueError(f"LOG_LEVEL must be one of {valid_levels}")
        return v_upper

    @field_validator("DB_POOL_MAX")
    @classmethod
    def validate_pool_max_gte_min(cls, v: int, info) -> int:
        """Ensure max pool size >= min pool size."""
        if "DB_POOL_MIN" in info.data and v < info.data["DB_POOL_MIN"]:
            raise ValueError("DB_POOL_MAX must be >= DB_POOL_MIN")
        return v

    @field_validator("FRONTEND_ORIGIN")
    @classmethod
    def validate_no_wildcard_origin(cls, v: str) -> str:
        """Prevent wildcard CORS origin."""
        origins = [origin.strip() for origin in v.split(",") if origin.strip()]
        if "*" in origins:
            raise ValueError(
                "FRONTEND_ORIGIN cannot be '*' (wildcard). "
                "Set explicit origin or leave unset for localhost:3000 default."
            )
        return v

    @property
    def cors_allowed_origins(self) -> list[str]:
        """Return normalized CORS origins from FRONTEND_ORIGIN plus repo-known safe defaults."""
        merged: list[str] = []
        for origin in list(DEFAULT_CORS_ORIGINS) + self.FRONTEND_ORIGIN.split(","):
            normalized = origin.strip()
            if normalized and normalized not in merged:
                merged.append(normalized)
        return merged

    @property
    def email_notifications_enabled(self) -> bool:
        """Check if email notifications are fully configured."""
        return bool(
            self.RESEND_API_KEY
            and self.NOTIFY_EMAIL_FROM
            and self.NOTIFY_EMAIL_TO
        )

    @property
    def platform_forward_enabled(self) -> bool:
        """Check if scan forwarding to the Vizai-discovery platform is configured."""
        return bool(self.VIZAI_PLATFORM_URL and self.VIZAI_PLATFORM_API_KEY)

    @property
    def database_enabled(self) -> bool:
        """Check if database is configured."""
        return bool(self.DATABASE_URL)


# Global settings instance
settings = Settings()
