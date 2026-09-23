#!/usr/bin/env python3
"""Rewrite absolute paths in a VisionForge DB so a Windows-built DB works in the Linux
container (or after moving the install anywhere).

The .exe stores every image/annotation/run path as an ABSOLUTE path rooted at the exe
directory, e.g. ``D:\\VisionForge\\data\\images\\proj_1\\a.jpg``. Those strings do not
resolve under ``/app/data`` in the container. This script rewrites each stored path by
anchoring on the ``data`` folder segment: everything up to and including ``data`` is
replaced with ``--new-base`` (default ``/app/data``) and backslashes become slashes. It
is location-independent — it does not matter where the old exe lived.

The SQLite *file* itself is cross-platform; only the path strings inside need fixing.

Usage (run it AFTER copying the old data/ folder + visionforge.db onto the host):

    # inside the container (recommended — /app/data is guaranteed correct):
    docker compose run --rm visionforge \\
        /opt/venv/bin/python migrate_db_paths.py /app/data/visionforge.db

    # or on any host with python3 (sqlite3 is stdlib), targeting the eventual container path:
    python3 migrate_db_paths.py ./data/visionforge.db --new-base /app/data

    # preview without writing:
    python3 migrate_db_paths.py ./data/visionforge.db --dry-run

A timestamped backup (``<db>.bak-YYYYmmddHHMMSS``) is written before any change.
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import sqlite3
import sys
from datetime import datetime

# (table, column) pairs that hold filesystem paths. Missing tables/columns are skipped,
# so this stays safe across schema versions.
PATH_COLUMNS = [
    ("project", "ai_model_path"),
    ("imagerecord", "filepath"),
    ("imagerecord", "annotation_path"),
    ("trainingrun", "dataset_path"),
    ("trainingrun", "output_dir"),
    ("anomalyrun", "output_dir"),
    ("anomalyrun", "onnx_path"),
    ("ocrrun", "dataset_dir"),
    ("ocrrun", "config_path"),
    ("ocrrun", "output_dir"),
    ("ocrrun", "onnx_path"),
    ("ocrrun", "pretrained_model"),
]

# Match everything up to and including a `data` path segment (either slash style).
_ANCHOR = re.compile(r"^.*[\\/]data[\\/]", re.IGNORECASE)


def rewrite(value: str | None, new_base: str) -> str | None:
    """Return the path rebased under new_base/, or None if it needs no change.

    Only rewrites strings that contain a `data` segment (the known project root). A path
    already under new_base with forward slashes is left as-is.
    """
    if not value:
        return None
    if not _ANCHOR.search(value):
        return None                                   # no `data` segment → not ours to touch
    tail = _ANCHOR.sub("", value).replace("\\", "/")  # part after `.../data/`, slashes fixed
    new = new_base.rstrip("/") + "/" + tail
    return new if new != value else None


def table_columns(cur: sqlite3.Cursor, table: str) -> set[str]:
    try:
        cur.execute(f"PRAGMA table_info({table})")
    except sqlite3.Error:
        return set()
    return {row[1] for row in cur.fetchall()}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("db", help="path to visionforge.db")
    ap.add_argument("--new-base", default="/app/data",
                    help="new root for the data folder (default: /app/data — the container path)")
    ap.add_argument("--dry-run", action="store_true", help="show changes without writing")
    args = ap.parse_args()

    if not os.path.isfile(args.db):
        print(f"ERROR: no such DB: {args.db}", file=sys.stderr)
        return 2

    # Pass 1 — read-only: work out every change without touching the file. This makes the
    # tool safe to run on EVERY container start (it is idempotent: already-migrated
    # /app/data/... paths anchor to themselves and produce no change). A backup and a write
    # happen only when there is actually something to rewrite, so repeated boots do not pile
    # up .bak files or rewrite an already-correct DB.
    con = sqlite3.connect(args.db)
    cur = con.cursor()
    existing = {t for (t,) in cur.execute("SELECT name FROM sqlite_master WHERE type='table'")}

    updates = []                                       # (table, col, id, old, new)
    per_col = {}
    for table, col in PATH_COLUMNS:
        if table not in existing or col not in table_columns(cur, table):
            continue
        rows = cur.execute(f"SELECT id, {col} FROM {table} WHERE {col} IS NOT NULL AND {col} != ''").fetchall()
        for rid, val in rows:
            new = rewrite(val, args.new_base)
            if new is None:
                continue
            per_col.setdefault((table, col), 0)
            if per_col[(table, col)] < 2:              # sample the first couple per column
                print(f"  {table}.{col}#{rid}: {val}  ->  {new}")
            per_col[(table, col)] += 1
            updates.append((table, col, rid, val, new))
    for (table, col), n in per_col.items():
        print(f"{table}.{col}: {n} row(s){' (dry-run)' if args.dry_run else ''}")
    con.close()

    total = len(updates)
    if total == 0:
        print(f"nothing to migrate — all paths already under {args.new_base}")
        return 0
    if args.dry_run:
        print(f"\nwould rewrite {total} path(s). new base = {args.new_base}\n"
              "re-run without --dry-run to apply.")
        return 0

    # Pass 2 — the file is untouched, so this backup is a clean copy of the original.
    backup = f"{args.db}.bak-{datetime.now():%Y%m%d%H%M%S}"
    shutil.copy2(args.db, backup)
    print(f"backup -> {backup}")
    con = sqlite3.connect(args.db)
    cur = con.cursor()
    for table, col, rid, _old, new in updates:
        cur.execute(f"UPDATE {table} SET {col} = ? WHERE id = ?", (new, rid))
    con.commit()
    con.close()
    print(f"\nrewrote {total} path(s). new base = {args.new_base}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
