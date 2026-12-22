"""Simulated RBAC Bearer tokens (HMAC-SHA256, stdlib only) for Step 4C."""

import base64
import hashlib
import hmac
import json
import time
from dataclasses import dataclass

from support_agent.config import Settings
from support_agent.db.queue import UserRole

SEEDED_MANAGERS: dict[str, dict[str, str]] = {
    "mgr_01": {
        "id": "mgr_01",
        "name": "Jordan Lee (Store Manager)",
        "email": "manager@voltcraft.example",
    }
}

_VALID_TOKEN_ROLES = frozenset({"customer", "manager"})


@dataclass(frozen=True)
class AuthSession:
    role: UserRole
    actor_id: str
    display_name: str
    issued_at: int
    expires_at: int


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(raw: str) -> bytes:
    padding = "=" * (-len(raw) % 4)
    return base64.urlsafe_b64decode(raw + padding)


def _sign(secret: str, payload_b64: str) -> str:
    digest = hmac.new(
        secret.encode("utf-8"),
        payload_b64.encode("ascii"),
        hashlib.sha256,
    ).digest()
    return _b64url_encode(digest)


def extract_bearer_token(authorization: str | None) -> str | None:
    """Parse 'Bearer <token>' header case-insensitively, returning None if malformed."""
    if not authorization:
        return None
    parts = authorization.strip().split(" ", 1)
    if len(parts) != 2 or parts[0].lower() != "bearer":
        return None
    token = parts[1].strip()
    return token or None


def issue_access_token(
    settings: Settings,
    *,
    role: UserRole,
    actor_id: str,
    display_name: str,
    now_ts: int | None = None,
) -> str:
    """Sign a compact HMAC-SHA256 Bearer token bound to role and actor_id."""
    if role not in _VALID_TOKEN_ROLES:
        raise ValueError(f"Cannot issue access token for role '{role}'.")
    issued = int(time.time()) if now_ts is None else int(now_ts)
    expires = issued + int(settings.auth_token_ttl_seconds)
    payload = {
        "role": role,
        "sub": actor_id,
        "name": display_name,
        "iat": issued,
        "exp": expires,
    }
    payload_b64 = _b64url_encode(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    )
    signature = _sign(settings.auth_token_secret.get_secret_value(), payload_b64)
    return f"{payload_b64}.{signature}"


def verify_access_token(
    settings: Settings,
    token: str,
    *,
    now_ts: int | None = None,
) -> AuthSession | None:
    """Verify signature, schema, and expiry; return AuthSession or None."""
    parts = token.split(".")
    if len(parts) != 2:
        return None
    payload_b64, sig_b64 = parts
    expected_sig = _sign(settings.auth_token_secret.get_secret_value(), payload_b64)
    if not hmac.compare_digest(sig_b64, expected_sig):
        return None

    try:
        payload = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
    except (ValueError, UnicodeDecodeError, json.JSONDecodeError):
        return None

    role = payload.get("role")
    actor_id = payload.get("sub")
    display_name = payload.get("name")
    issued_at = payload.get("iat")
    expires_at = payload.get("exp")

    if (
        role not in _VALID_TOKEN_ROLES
        or not isinstance(actor_id, str)
        or not actor_id.strip()
        or not isinstance(display_name, str)
        or not isinstance(issued_at, int)
        or not isinstance(expires_at, int)
    ):
        return None

    current = int(time.time()) if now_ts is None else int(now_ts)
    if expires_at <= current:
        return None

    return AuthSession(
        role=role,
        actor_id=actor_id.strip(),
        display_name=display_name,
        issued_at=issued_at,
        expires_at=expires_at,
    )