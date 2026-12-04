"""
VisionForge user management from the command line.

Use it when you are locked out, or to seed accounts without clicking through the UI.

    python scripts/vf_user.py list
    python scripts/vf_user.py add   alice secret123 --role user
    python scripts/vf_user.py reset admin  newpassword
    python scripts/vf_user.py role  alice  admin
"""
from __future__ import annotations

import argparse
import sqlite3
import sys
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "backend"))
sys.stdout.reconfigure(encoding="utf-8")

from core.auth import hash_password  # noqa: E402
from core.config import settings  # noqa: E402

# Same DB the server uses — DATABASE_URL may point elsewhere (Docker: /app/data/visionforge.db).
DB = settings.database_url.split(":///", 1)[1]


def conn():
    c = sqlite3.connect(DB)
    c.row_factory = sqlite3.Row
    return c


def cmd_list(_):
    with conn() as c:
        rows = c.execute("SELECT id, username, role, active FROM user ORDER BY id").fetchall()
        if not rows:
            print("no users — start the server once to create the default admin")
            return
        print(f"{'id':>3}  {'username':<18} {'role':<6} active  projects")
        for r in rows:
            n = c.execute("SELECT COUNT(*) FROM project WHERE owner_id=?", (r["id"],)).fetchone()[0]
            print(f"{r['id']:>3}  {r['username']:<18} {r['role']:<6} {bool(r['active'])!s:<6}  {n}")
        orphan = c.execute("SELECT COUNT(*) FROM project WHERE owner_id IS NULL").fetchone()[0]
        if orphan:
            print(f"\n{orphan} project(s) have no owner (created before accounts) — everyone can see them.")


def cmd_add(a):
    with conn() as c:
        if c.execute("SELECT 1 FROM user WHERE username=?", (a.username,)).fetchone():
            sys.exit(f"user '{a.username}' already exists")
        c.execute(
            "INSERT INTO user (username, password_hash, role, active, created_at) VALUES (?,?,?,1,?)",
            (a.username, hash_password(a.password), a.role, datetime.utcnow().isoformat()),
        )
    print(f"created {a.username} ({a.role})")


def cmd_reset(a):
    with conn() as c:
        cur = c.execute("UPDATE user SET password_hash=? WHERE username=?",
                        (hash_password(a.password), a.username))
        if not cur.rowcount:
            sys.exit(f"no such user: {a.username}")
    print(f"password reset for {a.username}")


def cmd_role(a):
    if a.role not in ("admin", "user"):
        sys.exit("role must be 'admin' or 'user'")
    with conn() as c:
        cur = c.execute("UPDATE user SET role=? WHERE username=?", (a.role, a.username))
        if not cur.rowcount:
            sys.exit(f"no such user: {a.username}")
    print(f"{a.username} is now {a.role}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("list").set_defaults(fn=cmd_list)

    p = sub.add_parser("add"); p.add_argument("username"); p.add_argument("password")
    p.add_argument("--role", default="user", choices=["admin", "user"])
    p.set_defaults(fn=cmd_add)

    p = sub.add_parser("reset"); p.add_argument("username"); p.add_argument("password")
    p.set_defaults(fn=cmd_reset)

    p = sub.add_parser("role"); p.add_argument("username"); p.add_argument("role")
    p.set_defaults(fn=cmd_role)

    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
