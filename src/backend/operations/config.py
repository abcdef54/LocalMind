"""Validate local server origins and operational deadlines before workers start."""

from dataclasses import dataclass
import math
import os
from urllib.parse import urlsplit


@dataclass(frozen=True)
class OperationSettings:
    """Configure browser access and bounded startup/readiness probes.

    Args:
        cors_origins: Exact frontend origins, without paths or wildcard entries.
        database_startup_seconds: Maximum wait for startup migrations.
        health_timeout_seconds: Maximum wait for each dependency probe.
    """

    cors_origins: tuple[str, ...] = (
        "http://localhost:5500",
        "http://127.0.0.1:5500",
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    )
    database_startup_seconds: float = 30.0
    health_timeout_seconds: float = 2.0

    def __post_init__(self) -> None:
        """Reject wildcard/malformed origins and deadlines that cannot bound an operation."""
        for origin in self.cors_origins:
            parsed = urlsplit(origin)
            if (
                parsed.scheme not in {"http", "https"}
                or not parsed.hostname
                or parsed.username is not None
                or parsed.password is not None
                or parsed.path
                or parsed.query
                or parsed.fragment
                or "*" in origin
            ):
                raise ValueError("CORS_ORIGINS must contain exact HTTP origins without paths")
            parsed.port  # Validate malformed port syntax before startup.
        for timeout in (self.database_startup_seconds, self.health_timeout_seconds):
            if not math.isfinite(timeout) or timeout <= 0:
                raise ValueError("Operational timeouts must be finite and positive")

    @classmethod
    def from_environment(cls) -> "OperationSettings":
        """Read comma-separated CORS_ORIGINS and optional startup/probe deadlines."""
        defaults = cls()
        origins = os.getenv("CORS_ORIGINS")
        return cls(
            cors_origins=(
                tuple(origin.strip() for origin in origins.split(",") if origin.strip())
                if origins is not None
                else defaults.cors_origins
            ),
            database_startup_seconds=float(
                os.getenv("DATABASE_STARTUP_TIMEOUT_SECONDS", defaults.database_startup_seconds)
            ),
            health_timeout_seconds=float(
                os.getenv("HEALTH_TIMEOUT_SECONDS", defaults.health_timeout_seconds)
            ),
        )
