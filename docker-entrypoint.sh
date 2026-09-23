#!/bin/bash
# Container entrypoint: rewrite any stale DB paths, then start the app.
#
# The DB may carry Windows absolute paths (D:\...\data\...) from an .exe install, which do
# not resolve under /app/data on Linux — and list_images DELETES ImageRecords whose file is
# "missing", so an unmigrated DB would silently wipe itself on first browse. migrate_db_paths
# is idempotent (already-/app/data paths are left untouched, no backup, no write), so running
# it on every start is safe and removes the manual step.
set -e
DB="${VF_DB:-/app/data/visionforge.db}"
if [ -f "$DB" ]; then
    echo "[entrypoint] checking DB paths: $DB"
    /opt/venv/bin/python /app/migrate_db_paths.py "$DB" || \
        echo "[entrypoint] WARNING: migrate reported an error — continuing to start anyway"
else
    echo "[entrypoint] no DB yet ($DB) — fresh start"
fi
exec "$@"
