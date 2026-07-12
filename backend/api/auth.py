"""
Auth API — login/logout with the shared app password.
"""
import asyncio

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from core.config import settings
from core.auth import SESSION_COOKIE, SESSION_MAX_AGE, is_authenticated, session_token, verify_password

router = APIRouter()


class LoginRequest(BaseModel):
    password: str


@router.post("/login")
async def login(req: LoginRequest):
    if not settings.app_password:
        return JSONResponse({"ok": True, "auth_required": False})
    if not verify_password(req.password):
        await asyncio.sleep(0.5)  # damp brute-force attempts
        raise HTTPException(status_code=401, detail="Wrong password")
    response = JSONResponse({"ok": True})
    response.set_cookie(
        SESSION_COOKIE,
        session_token(),
        max_age=SESSION_MAX_AGE,
        httponly=True,
        samesite="lax",
    )
    return response


@router.post("/logout")
async def logout():
    response = JSONResponse({"ok": True})
    response.delete_cookie(SESSION_COOKIE)
    return response


@router.get("/status")
async def auth_status(request: Request):
    return {
        "auth_required": bool(settings.app_password),
        "authenticated": is_authenticated(request.cookies.get(SESSION_COOKIE)),
    }
