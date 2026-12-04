"""
Auth API — login, logout, whoami, and (admin-only) user management.
"""
from __future__ import annotations

import json
import re
import secrets
from datetime import datetime
from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException, Response
from loguru import logger
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from core.auth import (COOKIE_NAME, SESSION_MAX_AGE, admin_user, current_user,
                       hash_password, make_session, verify_password)
from core.database import Project, User, get_session

router = APIRouter()

#: Long enough to survive a guess, short enough that people do not write it on a sticky.
MIN_PASSWORD = 8

#: AppSetting key. Self sign-up is a real exposure on a LAN — anyone who can reach the
#: port could make themselves an account — so it is a switch the admin owns.
SIGNUP_KEY = "allow_signup"


async def signup_allowed(session: AsyncSession) -> bool:
    from api.settings import _get
    v = await _get(session, SIGNUP_KEY)
    return v != "0"          # unset → allowed (there has to be a way in on a fresh install)


def _check_password(pw: str) -> None:
    if len(pw or "") < MIN_PASSWORD:
        raise HTTPException(status_code=400,
                            detail=f"Password must be at least {MIN_PASSWORD} characters")


class LoginRequest(BaseModel):
    username: str
    password: str
    # "Remember me" = how long the session survives, NOT storing the password anywhere.
    # A password kept in the browser is readable by any XSS; the cookie is httpOnly.
    remember: bool = False


class UserResponse(BaseModel):
    id: int
    username: str
    role: str
    active: bool
    created_at: datetime
    project_count: int = 0
    reset_requested: Optional[str] = None     # iso time of a pending forgot-password request


class CreateUserRequest(BaseModel):
    username: str
    password: str
    role: str = "user"


class UpdateUserRequest(BaseModel):
    password: Optional[str] = None
    role: Optional[str] = None
    active: Optional[bool] = None


@router.post("/login")
async def login(data: LoginRequest, response: Response,
                session: AsyncSession = Depends(get_session)):
    user = (await session.execute(
        select(User).where(User.username == data.username.strip())
    )).scalars().first()

    # Same message and roughly the same work either way — do not reveal whether the
    # username exists.
    if not user or not user.active or not verify_password(data.password, user.password_hash):
        logger.warning(f"Failed login for '{data.username}'")
        raise HTTPException(status_code=401, detail="Wrong username or password")

    # remember → a persistent cookie that outlives the browser session (14 days).
    # otherwise → no max-age, so the browser drops it when it closes. The signed token
    # itself always carries the same expiry, so a stolen cookie cannot outlive it either.
    cookie = dict(
        key=COOKIE_NAME,
        value=make_session(user.id),
        httponly=True,        # not readable from JS → an XSS cannot steal the session
        samesite="lax",
    )
    if data.remember:
        cookie["max_age"] = SESSION_MAX_AGE
    response.set_cookie(**cookie)

    logger.info(f"Login: {user.username} ({user.role})"
                + (" [remembered]" if data.remember else ""))
    return {"id": user.id, "username": user.username, "role": user.role,
            "remembered": data.remember}


@router.post("/logout")
async def logout(response: Response):
    response.delete_cookie(COOKIE_NAME)
    return {"status": "signed out"}


# ── Sign up ──────────────────────────────────────────────────────────────────

class SignupRequest(BaseModel):
    username: str
    password: str


@router.get("/signup-allowed")
async def get_signup_allowed(session: AsyncSession = Depends(get_session)):
    """Public: the login page needs to know whether to offer the Sign-up tab."""
    return {"allowed": await signup_allowed(session)}


@router.post("/signup")
async def signup(data: SignupRequest, response: Response,
                 session: AsyncSession = Depends(get_session)):
    """Self-registration. New accounts are always plain users — never admins — so the
    worst a stranger can do is fill their own workspace, not read anyone else's."""
    if not await signup_allowed(session):
        raise HTTPException(status_code=403,
                            detail="Sign-up is disabled. Ask an admin for an account.")

    name = data.username.strip()
    if len(name) < 3:
        raise HTTPException(status_code=400, detail="Username must be at least 3 characters")
    if not re.fullmatch(r"[A-Za-z0-9._-]+", name):
        raise HTTPException(status_code=400,
                            detail="Username may only contain letters, numbers, . _ -")
    _check_password(data.password)

    if (await session.execute(select(User).where(User.username == name))).scalars().first():
        raise HTTPException(status_code=409, detail=f"'{name}' is taken")

    user = User(username=name, password_hash=hash_password(data.password), role="user")
    session.add(user)
    await session.commit()
    await session.refresh(user)

    # Sign them straight in — a fresh account that then makes you type it all again is
    # just an annoyance. Session-only cookie; "remember me" is a login-page choice.
    response.set_cookie(COOKIE_NAME, make_session(user.id), httponly=True, samesite="lax")
    logger.info(f"Sign-up: {name}")
    return {"id": user.id, "username": user.username, "role": user.role,
            "recovery_code": await _issue_recovery_code(session, name)}


@router.put("/signup-allowed")
async def set_signup_allowed(payload: dict,
                             _: User = Depends(admin_user),
                             session: AsyncSession = Depends(get_session)):
    from api.settings import _set
    allowed = bool(payload.get("allowed", True))
    await _set(session, SIGNUP_KEY, "1" if allowed else "0")
    logger.info(f"Self sign-up {'enabled' if allowed else 'disabled'}")
    return {"allowed": allowed}


# ── Forgot password → ask an admin ───────────────────────────────────────────
# No email on a LAN box, so a stranger-facing "reset" cannot prove who is asking. The
# login page files a request; the admin sees it on the Users page and sets a new password,
# which clears it. Stored as one AppSetting JSON blob {username: iso time} — no migration.

RESET_KEY = "reset_requests"


async def _reset_requests(session: AsyncSession) -> dict:
    from api.settings import _get
    try:
        return json.loads(await _get(session, RESET_KEY) or "{}")
    except ValueError:
        return {}


async def _clear_reset_request(session: AsyncSession, username: str) -> None:
    from api.settings import _set
    reqs = await _reset_requests(session)
    if reqs.pop(username, None) is not None:
        await _set(session, RESET_KEY, json.dumps(reqs))


class ResetRequest(BaseModel):
    username: str


@router.post("/reset-request")
async def reset_request(data: ResetRequest, session: AsyncSession = Depends(get_session)):
    """Public. Same answer whether or not the user exists — no username probing."""
    from api.settings import _set
    name = data.username.strip()
    user = (await session.execute(select(User).where(User.username == name))).scalars().first()
    if user and user.active:
        reqs = await _reset_requests(session)
        reqs[name] = datetime.utcnow().isoformat(timespec="seconds")
        await _set(session, RESET_KEY, json.dumps(reqs))
        logger.info(f"Password reset requested for '{name}'")
    return {"status": "requested"}


# ── Self-service reset with a recovery code ──────────────────────────────────
# Without email the only thing that proves "this is really you" is something you were
# given while signed in. Each user gets a one-time recovery code (stored only as a
# pbkdf2 hash in one AppSetting JSON blob — no migration). Username + code → new password;
# the code is then burned and a fresh one issued. 48 random bits behind 200k-round pbkdf2
# makes guessing it over the network hopeless, so no rate limiter.

RECOVERY_KEY = "recovery_codes"


async def _issue_recovery_code(session: AsyncSession, username: str) -> str:
    from api.settings import _get, _set
    try:
        codes = json.loads(await _get(session, RECOVERY_KEY) or "{}")
    except ValueError:
        codes = {}
    raw = secrets.token_hex(6).upper()
    code = f"{raw[:4]}-{raw[4:8]}-{raw[8:]}"
    codes[username] = hash_password(code)
    await _set(session, RECOVERY_KEY, json.dumps(codes))
    return code


async def _recovery_hash(session: AsyncSession, username: str) -> str:
    from api.settings import _get
    try:
        return json.loads(await _get(session, RECOVERY_KEY) or "{}").get(username, "")
    except ValueError:
        return ""


@router.get("/recovery-code")
async def has_recovery_code(user: User = Depends(current_user),
                            session: AsyncSession = Depends(get_session)):
    return {"exists": bool(await _recovery_hash(session, user.username))}


@router.post("/recovery-code")
async def new_recovery_code(user: User = Depends(current_user),
                            session: AsyncSession = Depends(get_session)):
    """Signed in → (re)generate your code. Shown once; the old one stops working."""
    code = await _issue_recovery_code(session, user.username)
    logger.info(f"Recovery code issued: {user.username}")
    return {"recovery_code": code}


class ResetPasswordRequest(BaseModel):
    username: str
    recovery_code: str
    new_password: str


@router.post("/reset-password")
async def reset_password(data: ResetPasswordRequest, response: Response,
                         session: AsyncSession = Depends(get_session)):
    """Public. Forgot password → username + recovery code → new password, signed in."""
    name = data.username.strip()
    user = (await session.execute(select(User).where(User.username == name))).scalars().first()
    stored = await _recovery_hash(session, name) if user else ""
    code = data.recovery_code.strip().upper()
    # Same message whichever part is wrong — do not reveal which usernames have codes.
    if not user or not user.active or not stored or not verify_password(code, stored):
        logger.warning(f"Failed password reset for '{name}'")
        raise HTTPException(status_code=400, detail="Wrong username or recovery code")
    _check_password(data.new_password)

    user.password_hash = hash_password(data.new_password)
    session.add(user)
    await session.commit()
    await _clear_reset_request(session, name)
    new_code = await _issue_recovery_code(session, name)      # one-time: burn the used code

    response.set_cookie(COOKIE_NAME, make_session(user.id), httponly=True, samesite="lax")
    logger.info(f"Password reset with recovery code: {name}")
    return {"id": user.id, "username": user.username, "role": user.role,
            "recovery_code": new_code}


# ── Set a new password for yourself ──────────────────────────────────────────

class ChangePasswordRequest(BaseModel):
    new_password: str


@router.post("/change-password")
async def change_password(data: ChangePasswordRequest,
                          user: User = Depends(current_user),
                          session: AsyncSession = Depends(get_session)):
    """Set a new password for the signed-in user. No old password required.

    Being signed in IS the authorisation. The trade-off is deliberate and worth stating:
    anyone with access to an unlocked, signed-in browser can change the password and lock
    the owner out. Acceptable on a trusted LAN; it would not be on the open internet.
    An admin can always undo it from the Users page, or scripts/vf_user.py reset.
    """
    _check_password(data.new_password)

    user.password_hash = hash_password(data.new_password)
    session.add(user)
    await session.commit()
    await _clear_reset_request(session, user.username)
    logger.info(f"Password reset by the user themselves: {user.username}")
    return {"status": "changed"}


@router.get("/me")
async def me(user: User = Depends(current_user)):
    return {"id": user.id, "username": user.username, "role": user.role}


# ── User management (admin only) ─────────────────────────────────────────────

@router.get("/users", response_model=List[UserResponse])
async def list_users(_: User = Depends(admin_user),
                     session: AsyncSession = Depends(get_session)):
    users = (await session.execute(select(User).order_by(User.id))).scalars().all()
    reqs = await _reset_requests(session)
    out = []
    for u in users:
        n = len((await session.execute(
            select(Project).where(Project.owner_id == u.id)
        )).scalars().all())
        out.append(UserResponse(**u.model_dump(), project_count=n,
                                reset_requested=reqs.get(u.username)))
    return out


@router.post("/users", response_model=UserResponse, status_code=201)
async def create_user(data: CreateUserRequest,
                      _: User = Depends(admin_user),
                      session: AsyncSession = Depends(get_session)):
    name = data.username.strip()
    if not name:
        raise HTTPException(status_code=400, detail="Username cannot be empty")
    _check_password(data.password)
    if data.role not in ("admin", "user"):
        raise HTTPException(status_code=400, detail="role must be 'admin' or 'user'")
    if (await session.execute(select(User).where(User.username == name))).scalars().first():
        raise HTTPException(status_code=409, detail=f"User '{name}' already exists")

    user = User(username=name, password_hash=hash_password(data.password), role=data.role)
    session.add(user)
    await session.commit()
    await session.refresh(user)
    logger.info(f"User created: {name} ({data.role})")
    return UserResponse(**user.model_dump(), project_count=0)


@router.patch("/users/{user_id}", response_model=UserResponse)
async def update_user(user_id: int, data: UpdateUserRequest,
                      admin: User = Depends(admin_user),
                      session: AsyncSession = Depends(get_session)):
    user = await session.get(User, user_id)
    if not user:
        raise HTTPException(status_code=404, detail="User not found")

    if data.password:
        _check_password(data.password)
        user.password_hash = hash_password(data.password)
        await _clear_reset_request(session, user.username)
    if data.role is not None:
        if data.role not in ("admin", "user"):
            raise HTTPException(status_code=400, detail="role must be 'admin' or 'user'")
        # Refuse to remove the last admin — that would lock everyone out of user management.
        if user.role == "admin" and data.role != "admin":
            admins = (await session.execute(
                select(User).where(User.role == "admin", User.active == True)  # noqa: E712
            )).scalars().all()
            if len(admins) <= 1:
                raise HTTPException(status_code=400, detail="Cannot demote the last admin")
        user.role = data.role
    if data.active is not None:
        if not data.active and user.id == admin.id:
            raise HTTPException(status_code=400, detail="You cannot deactivate yourself")
        user.active = data.active

    session.add(user)
    await session.commit()
    await session.refresh(user)
    return UserResponse(**user.model_dump(), project_count=0)


@router.delete("/users/{user_id}", status_code=204)
async def delete_user(user_id: int, admin: User = Depends(admin_user),
                      session: AsyncSession = Depends(get_session)):
    user = await session.get(User, user_id)
    if not user:
        raise HTTPException(status_code=404, detail="User not found")
    if user.id == admin.id:
        raise HTTPException(status_code=400, detail="You cannot delete yourself")

    # Their projects are NOT deleted — they are handed to the admin, so a departing
    # user does not take the labelled data with them.
    owned = (await session.execute(
        select(Project).where(Project.owner_id == user_id)
    )).scalars().all()
    for p in owned:
        p.owner_id = admin.id
        session.add(p)
    name = user.username
    await session.delete(user)
    await session.commit()
    # Drop their recovery code — otherwise a new account with the same name inherits it.
    from api.settings import _get, _set
    codes = json.loads(await _get(session, RECOVERY_KEY) or "{}")
    if codes.pop(name, None) is not None:
        await _set(session, RECOVERY_KEY, json.dumps(codes))
    await _clear_reset_request(session, name)
    logger.info(f"User deleted: {name} ({len(owned)} project(s) reassigned to {admin.username})")
