"""
Shared-password authentication.

A single password (APP_PASSWORD in .env) unlocks the app. The session cookie
holds a stateless HMAC token derived from SECRET_KEY + the password, so no
server-side session store is needed and sessions survive restarts. Changing
APP_PASSWORD or SECRET_KEY invalidates all sessions.
"""
import hashlib
import hmac

from core.config import settings

SESSION_COOKIE = "vf_session"
SESSION_MAX_AGE = 30 * 86400  # 30 days


def session_token() -> str:
    key = settings.secret_key.encode()
    msg = b"vf-session-v1:" + hashlib.sha256(settings.app_password.encode()).digest()
    return hmac.new(key, msg, hashlib.sha256).hexdigest()


def is_authenticated(cookie_value: str | None) -> bool:
    if not settings.app_password:
        return True  # auth disabled
    return bool(cookie_value) and hmac.compare_digest(cookie_value, session_token())


def verify_password(candidate: str) -> bool:
    return hmac.compare_digest(
        hashlib.sha256(candidate.encode()).digest(),
        hashlib.sha256(settings.app_password.encode()).digest(),
    )
