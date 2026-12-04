"""SFTP to a project's camera: stored settings, password at rest, and a connection test.

The password has to be stored — the picker connects on its own later, with nobody at the
keyboard — so it is encrypted rather than written in the clear. The key is derived from
settings.secret_key, which means rotating that key makes stored passwords unreadable; the
decrypt path reports that plainly instead of failing as a wrong password.
"""
from __future__ import annotations

import base64
import hashlib
import itertools
import json
import posixpath
import stat
import threading
from contextlib import contextmanager
from typing import Any, Dict, Optional

from loguru import logger

from core.config import settings

DEFAULT_PORT = 22
CONNECT_TIMEOUT = 8
IO_TIMEOUT = 30  # seconds with no data from the camera before a read gives up
IMAGE_EXTS = (".bmp", ".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp")


def _fernet():
    from cryptography.fernet import Fernet
    key = base64.urlsafe_b64encode(hashlib.sha256(settings.secret_key.encode()).digest())
    return Fernet(key)


def encrypt(plain: str) -> str:
    return _fernet().encrypt(plain.encode()).decode()


def decrypt(token: str) -> Optional[str]:
    """None when the stored value cannot be read with the current secret_key."""
    try:
        return _fernet().decrypt(token.encode()).decode()
    except Exception:
        logger.warning("Stored SFTP password could not be decrypted — "
                       "SECRET_KEY has probably changed since it was saved")
        return None


def load(raw: Optional[str]) -> Dict[str, Any]:
    try:
        d = json.loads(raw) if raw else {}
    except ValueError:
        d = {}
    return {
        "host": d.get("host", ""),
        "port": int(d.get("port") or DEFAULT_PORT),
        "user": d.get("user", ""),
        "password_enc": d.get("password_enc", ""),
        # Bookmarked folders on the camera, shown as shortcuts in the image picker.
        "folders": [f for f in (d.get("folders") or []) if isinstance(f, str)],
    }


def public(raw: Optional[str]) -> Dict[str, Any]:
    """What may leave the server: everything except the password itself."""
    c = load(raw)
    c.pop("password_enc")
    c["has_password"] = bool(load(raw)["password_enc"])
    return c


def merge(raw: Optional[str], incoming: Dict[str, Any]) -> str:
    """Apply an update. A password key that is absent or empty keeps the stored one, so the
    UI never has to round-trip the secret just to change the port."""
    cur = load(raw)
    for k in ("host", "user"):
        if incoming.get(k) is not None:
            cur[k] = str(incoming[k]).strip()
    if incoming.get("port"):
        cur["port"] = int(incoming["port"])
    if isinstance(incoming.get("folders"), list):
        cleaned = (str(f).strip().rstrip("/") or "/" for f in incoming["folders"])
        cur["folders"] = list(dict.fromkeys(f for f in cleaned if f.startswith("/")))
    pw = incoming.get("password")
    if pw:
        cur["password_enc"] = encrypt(str(pw))
    elif incoming.get("clear_password"):
        cur["password_enc"] = ""
    return json.dumps(cur)


def connect(cfg: Dict[str, Any], password: Optional[str] = None):
    """Open an SFTP client. Caller closes it. Raises with a readable message."""
    import paramiko

    if not cfg.get("host"):
        raise ValueError("No host configured")
    pw = password if password else (decrypt(cfg["password_enc"]) if cfg.get("password_enc") else None)
    if cfg.get("password_enc") and not password and pw is None:
        raise ValueError("Stored password cannot be decrypted — re-enter it")

    client = paramiko.SSHClient()
    # These are cameras on a local line that get reimaged and change host keys; refusing to
    # connect on a changed key would be a support call, not a security win here.
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect(
        hostname=cfg["host"], port=int(cfg.get("port") or DEFAULT_PORT),
        username=cfg.get("user") or None, password=pw,
        timeout=CONNECT_TIMEOUT, banner_timeout=CONNECT_TIMEOUT,
        auth_timeout=CONNECT_TIMEOUT, look_for_keys=False, allow_agent=False,
    )
    # Without these a stalled Wi-Fi link leaves a read waiting forever, holding its pool slot.
    client.get_transport().set_keepalive(15)
    sftp = client.open_sftp()
    sftp.get_channel().settimeout(IO_TIMEOUT)
    return client, sftp


def explain(exc: Exception, cfg: Dict[str, Any]) -> str:
    """Turn a connect/read failure into something a person can act on."""
    import socket
    if isinstance(exc, ModuleNotFoundError):
        return f"SFTP support not installed on server ({exc.name}) — pip install paramiko"
    import paramiko
    if isinstance(exc, paramiko.AuthenticationException):
        return "Authentication failed — wrong user or password"
    if isinstance(exc, (socket.timeout, TimeoutError)):
        if str(exc) and str(exc) != "timed out":
            return str(exc)
        return "Timed out — camera not responding (host/port unreachable or Wi-Fi stalled)"
    if isinstance(exc, socket.gaierror):
        return (f"Host name '{cfg.get('host')}' could not be resolved — "
                "inside Docker use the camera's IP address")
    if isinstance(exc, ValueError):
        return str(exc)
    if isinstance(exc, FileNotFoundError):
        return f"Not found on camera: {exc.filename or exc}"
    if isinstance(exc, PermissionError):
        return f"Permission denied on camera: {exc.filename or exc}"
    return f"{type(exc).__name__}: {exc}"


# A few connections per project, reused by the picker. A grid of thumbnails would otherwise
# open dozens of SSH sessions at once, and sshd's MaxStartups starts refusing them.
# ponytail: when all POOL_SIZE slots are busy, waiters queue round-robin, not on whichever
# frees first; a Condition would fix that if big imports and browsing overlap a lot.
POOL_SIZE = 4
_pool: Dict[Any, Dict[str, Any]] = {}
_pool_lock = threading.Lock()
_rr = itertools.count()


def _drop(ent: Dict[str, Any]) -> None:
    for h in (ent.get("sftp"), ent.get("client")):
        try:
            if h:
                h.close()
        except Exception:
            pass
    ent["sftp"] = ent["client"] = None


def _acquire(key: Any) -> Dict[str, Any]:
    """A free slot if there is one; otherwise wait a bounded time on the next in turn."""
    with _pool_lock:
        slots = [_pool.setdefault((key, i), {"lock": threading.Lock(), "client": None, "sig": None})
                 for i in range(POOL_SIZE)]
    for ent in slots:
        if ent["lock"].acquire(blocking=False):
            return ent
    ent = slots[next(_rr) % POOL_SIZE]
    if not ent["lock"].acquire(timeout=IO_TIMEOUT * 2):
        raise TimeoutError("Camera connection busy — try again")
    return ent


@contextmanager
def pooled(key: Any, cfg: Dict[str, Any]):
    """Yield a live SFTP client for `key`, reconnecting if the settings changed or it died."""
    ent = _acquire(key)
    try:
        sig = (cfg.get("host"), cfg.get("port"), cfg.get("user"), cfg.get("password_enc"))
        tr = ent["client"].get_transport() if ent["client"] else None
        if ent["sig"] != sig or not (tr and tr.is_active()):
            _drop(ent)
            ent["client"], ent["sftp"] = connect(cfg)
            ent["sig"] = sig
        try:
            yield ent["sftp"]
        except (FileNotFoundError, PermissionError, ValueError):
            raise  # the connection is fine; the request was not
        except Exception:
            _drop(ent)  # timeouts included: a stalled session is not worth reusing
            raise
    finally:
        ent["lock"].release()


def listdir(sftp, path: str) -> Dict[str, Any]:
    """Folders and images in `path` (the login home when empty)."""
    cur = sftp.normalize(path or ".")
    dirs, files = [], []
    for a in sftp.listdir_attr(cur):
        if a.filename.startswith("."):
            continue
        full = posixpath.join(cur, a.filename)
        if stat.S_ISDIR(a.st_mode or 0):
            dirs.append({"name": a.filename, "path": full})
        elif a.filename.lower().endswith(IMAGE_EXTS):
            files.append({"name": a.filename, "path": full, "size": a.st_size, "mtime": a.st_mtime})
    dirs.sort(key=lambda d: d["name"].lower())
    files.sort(key=lambda f: f["name"].lower())
    parent = posixpath.dirname(cur.rstrip("/")) or "/"
    return {"current": cur, "parent": parent if cur != "/" else None, "dirs": dirs, "files": files}


# Runs on the camera with its own python3 + Pillow, so a thumbnail costs a few KB on the
# wire instead of the whole multi-MB capture. draft() lets JPEG decode at reduced size.
_THUMB_SCRIPT = b"""
import sys
from PIL import Image
p, w, q = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
im = Image.open(p)
im.draft("RGB", (w, w))
im = im.convert("RGB")
im.thumbnail((w, w))
im.save(sys.stdout.buffer, "JPEG", quality=q)
"""


def remote_thumb(sftp, path: str, w: int, quality: int) -> Optional[bytes]:
    """JPEG thumbnail made on the camera; None when it cannot (no python3/Pillow there)."""
    import shlex
    chan = sftp.get_channel().get_transport().open_session(timeout=CONNECT_TIMEOUT)
    try:
        chan.settimeout(IO_TIMEOUT)
        chan.exec_command(f"python3 - {shlex.quote(path)} {int(w)} {int(quality)}")
        chan.sendall(_THUMB_SCRIPT)
        chan.shutdown_write()
        out = chan.makefile("rb").read()
        err = chan.makefile_stderr("rb").read()
        if not chan.status_event.wait(IO_TIMEOUT):
            raise TimeoutError("Camera did not finish the thumbnail")
        if chan.recv_exit_status() != 0 or not out:
            logger.warning(f"Camera-side thumbnail failed for {path}: {err[-300:]!r}")
            if b"No such file" in err:
                raise FileNotFoundError(2, "No such file", path)
            return None
        return out
    finally:
        chan.close()


def test(cfg: Dict[str, Any], password: Optional[str] = None) -> Dict[str, Any]:
    """Connect and report the login's home folder."""
    import time

    t0 = time.time()
    client = sftp = None
    try:
        client, sftp = connect(cfg, password)
        info: Dict[str, Any] = {"ok": True, "ms": int((time.time() - t0) * 1000)}
        tr = client.get_transport()
        if tr is not None:
            info["server"] = (tr.remote_version or "")[:80]
        info["cwd"] = sftp.normalize(".")
        return info
    except Exception as exc:
        return {"ok": False, "error": explain(exc, cfg), "ms": int((time.time() - t0) * 1000)}
    finally:
        for h in (sftp, client):
            try:
                if h:
                    h.close()
            except Exception:
                pass
