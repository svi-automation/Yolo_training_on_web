"""
Authentication — users, password hashing, signed session cookies.

Deliberately stdlib-only (hashlib + hmac): this is a LAN tool, and adding passlib/jose/
itsdangerous just to hash a password and sign a cookie is not worth the dependency.

  password  → PBKDF2-HMAC-SHA256, 200k iterations, per-user random salt
  session   → "<user_id>.<expiry>.<hmac>" signed with settings.secret_key, in an
              httpOnly cookie, compared with hmac.compare_digest

Roles: "admin" sees and manages every project; "user" only sees their own.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import os
import secrets
import time
from typing import Optional

from fastapi import Depends, HTTPException, Request
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from core.config import settings
from core.database import User, get_session

COOKIE_NAME = "vf_session"
SESSION_MAX_AGE = 14 * 24 * 3600      # 14 days

_PBKDF2_ROUNDS = 200_000


# ── Passwords ────────────────────────────────────────────────────────────────

def hash_password(password: str) -> str:
    salt = os.urandom(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, _PBKDF2_ROUNDS)
    return f"pbkdf2${_PBKDF2_ROUNDS}${base64.b64encode(salt).decode()}${base64.b64encode(dk).decode()}"


def is_valid_hash(stored: str) -> bool:
    parts = (stored or "").split("$")
    return len(parts) == 4 and parts[0] == "pbkdf2"


def verify_password(password: str, stored: str) -> bool:
    # A malformed hash (e.g. someone typed a plaintext password straight into the DB
    # column) is indistinguishable from a wrong password here — it just returns False,
    # and the account silently stops working. Say so, or the next person loses an hour.
    if not is_valid_hash(stored):
        from loguru import logger
        logger.error("Stored password is not a valid pbkdf2 hash — the account cannot be "
                     "used. Reset it: python scripts/vf_user.py reset <user> <password>")
        return False
    try:
        scheme, rounds, salt_b64, dk_b64 = stored.split("$")
        salt = base64.b64decode(salt_b64)
        expect = base64.b64decode(dk_b64)
        dk = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, int(rounds))
        # Constant-time: a plain == would leak the hash a byte at a time via timing.
        return hmac.compare_digest(dk, expect)
    except Exception:
        return False


# ── Session cookie ───────────────────────────────────────────────────────────

def _sign(payload: str) -> str:
    return hmac.new(settings.secret_key.encode(), payload.encode(), hashlib.sha256).hexdigest()


def make_session(user_id: int) -> str:
    expiry = int(time.time()) + SESSION_MAX_AGE
    payload = f"{user_id}.{expiry}"
    return f"{payload}.{_sign(payload)}"


def read_session(token: str) -> Optional[int]:
    """Return the user id if the cookie is intact and unexpired, else None."""
    try:
        user_id, expiry, sig = token.rsplit(".", 2)
        payload = f"{user_id}.{expiry}"
        if not hmac.compare_digest(sig, _sign(payload)):
            return None
        if int(expiry) < time.time():
            return None
        return int(user_id)
    except Exception:
        return None


# ── Dependencies ─────────────────────────────────────────────────────────────

async def current_user(request: Request,
                       session: AsyncSession = Depends(get_session)) -> User:
    """The signed-in user, or 401. Attach to any route that must be protected."""
    token = request.cookies.get(COOKIE_NAME)
    uid = read_session(token) if token else None
    if uid is None:
        raise HTTPException(status_code=401, detail="Not signed in")
    user = await session.get(User, uid)
    if not user or not user.active:
        raise HTTPException(status_code=401, detail="Not signed in")
    return user


async def admin_user(user: User = Depends(current_user)) -> User:
    if user.role != "admin":
        raise HTTPException(status_code=403, detail="Admin only")
    return user


def can_access_project(user: User, owner_id: Optional[int]) -> bool:
    """Admins see everything. Everyone else sees only what they own.

    An ownerless project (owner_id NULL) is admin-only. It used to be visible to all —
    that was meant to stop pre-accounts data disappearing, but it meant every new sign-up
    could read every legacy project. Startup now hands those to the admin, so NULL should
    not occur; treating it as admin-only is the safe reading if one ever does.
    """
    if user.role == "admin":
        return True
    return owner_id is not None and owner_id == user.id


async def ensure_default_admin(session: AsyncSession) -> Optional[str]:
    """Create the first admin if there are no users. Returns the generated password once."""
    existing = (await session.execute(select(User))).scalars().first()
    if existing:
        return None
    password = secrets.token_urlsafe(9)
    session.add(User(username="admin", password_hash=hash_password(password), role="admin"))
    await session.commit()
    return password


async def claim_ownerless_projects(session: AsyncSession) -> int:
    """Give any project with no owner to the first admin.

    Projects created before accounts existed have owner_id NULL. Left that way they are
    owned by nobody — and anyone who signs up would see them all. Hand them to the admin,
    who can reassign or share as they choose.
    """
    from core.database import Project

    admin = (await session.execute(
        select(User).where(User.role == "admin").order_by(User.id)
    )).scalars().first()
    if not admin:
        return 0

    orphans = (await session.execute(
        select(Project).where(Project.owner_id.is_(None))
    )).scalars().all()
    for p in orphans:
        p.owner_id = admin.id
        session.add(p)
    if orphans:
        await session.commit()
    return len(orphans)
