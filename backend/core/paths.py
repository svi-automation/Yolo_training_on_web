"""
Per-project directory resolution.

Folders under data/ are named ``{project_id}_{sanitized_name}`` (e.g.
``10_CMU``) instead of the bare numeric id. This module is the single source of
truth for mapping a project id to its on-disk folder name.

The folder name is derived from the project's DB name (not by scanning the
filesystem) so it is unambiguous even when sibling variant folders exist
(``10_tiled``, ``20_backup_polygon``, …). ``resolve_dir`` still honours a legacy
bare-id folder if the canonical one has not been created/migrated yet.
"""
import os
import re
import sqlite3
import threading

from core.config import settings

_INVALID = re.compile(r'[\\/:*?"<>|\x00-\x1f]+')
_WS = re.compile(r"\s+")

_name_cache: dict[int, str | None] = {}
_cache_lock = threading.Lock()


def sanitize(name: str | None) -> str:
    """Make a project name safe for a Windows/POSIX folder component."""
    name = _INVALID.sub("_", (name or "").strip())
    name = _WS.sub("_", name)
    name = name.strip("._")
    return name or "project"


def folder_name(project_id: int, name: str | None = None) -> str:
    """Canonical ``{id}_{name}`` folder component for a project."""
    return f"{project_id}_{sanitize(name)}"


def _db_path() -> str:
    url = settings.database_url
    return url.split(":///", 1)[1] if ":///" in url else url


def _lookup_name(project_id: int) -> str | None:
    with _cache_lock:
        if project_id in _name_cache:
            return _name_cache[project_id]
    name = None
    try:
        con = sqlite3.connect(_db_path(), timeout=2)
        try:
            row = con.execute("SELECT name FROM project WHERE id=?", (project_id,)).fetchone()
            if row:
                name = row[0]
        finally:
            con.close()
    except sqlite3.Error:
        name = None
    with _cache_lock:
        _name_cache[project_id] = name
    return name


def invalidate(project_id: int | None = None) -> None:
    """Drop cached id→name mapping (call after a project create/rename/delete)."""
    with _cache_lock:
        if project_id is None:
            _name_cache.clear()
        else:
            _name_cache.pop(project_id, None)


def folder_for(project_id: int, name: str | None = None) -> str:
    """Canonical folder component for a project id (DB-derived when no name)."""
    if name is None:
        name = _lookup_name(project_id)
    if name is not None:
        return folder_name(project_id, name)
    return str(project_id)


def resolve_dir(base: str, project_id: int, name: str | None = None,
                create: bool = False) -> str:
    """Absolute path to ``base/{project folder}`` for the given project.

    Prefers the canonical ``{id}_{name}`` folder; falls back to a legacy bare-id
    folder in this base if the canonical one does not yet exist.
    """
    p = os.path.join(base, folder_for(project_id, name))
    if not os.path.isdir(p):
        legacy = os.path.join(base, str(project_id))
        if os.path.isdir(legacy):
            p = legacy
    if create:
        os.makedirs(p, exist_ok=True)
    return p
