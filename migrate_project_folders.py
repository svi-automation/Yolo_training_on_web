"""
One-time migration: rename per-project data folders from bare ``{id}`` to
``{id}_{sanitized_name}`` and fix all stored paths.

- Renames folders under data/{images,annotations,datasets,models} and
  data/models/anomaly.  Only the EXACT bare-id folder is renamed; sibling
  variant folders (e.g. ``10_tiled``, ``20_backup_polygon``) are left untouched.
- Updates ImageRecord.filepath in the DB.
- Rewrites the imagePath inside every annotation JSON.

Backs up the DB to visionforge.db.bak-<timestamp> first. Idempotent: re-running
skips projects already migrated.

Run:  python migrate_project_folders.py          (dry run, shows plan)
       python migrate_project_folders.py --apply  (perform changes)
"""
import json
import os
import shutil
import sqlite3
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "backend"))
from core.config import settings          # noqa: E402
from core.paths import sanitize, folder_name  # noqa: E402

DB = settings.database_url.split(":///", 1)[1]
BASES = [settings.images_dir, settings.annotations_dir,
         settings.datasets_dir, settings.models_dir,
         os.path.join(settings.models_dir, "anomaly")]
APPLY = "--apply" in sys.argv


def log(msg):
    print(msg, flush=True)


def main():
    con = sqlite3.connect(DB)
    projects = con.execute("SELECT id, name FROM project ORDER BY id").fetchall()

    if APPLY:
        bak = f"{DB}.bak-{int(time.time())}"
        shutil.copy2(DB, bak)
        log(f"DB backed up -> {bak}")

    for pid, name in projects:
        new_folder = folder_name(pid, name)
        pid_s = str(pid)

        # 1. Rename the bare-id folder in each base (skip if already migrated).
        for base in BASES:
            old = os.path.join(base, pid_s)
            new = os.path.join(base, new_folder)
            if not os.path.isdir(old):
                continue
            if os.path.abspath(old) == os.path.abspath(new):
                continue
            log(f"[{pid}] {base}: {pid_s} -> {new_folder}")
            if APPLY:
                if os.path.isdir(new):
                    for item in os.listdir(old):
                        shutil.move(os.path.join(old, item), os.path.join(new, item))
                    os.rmdir(old)
                else:
                    os.rename(old, new)

        # 2. Fix ImageRecord.filepath.
        new_img_dir = os.path.join(settings.images_dir, new_folder)
        rows = con.execute(
            "SELECT id, filepath FROM imagerecord WHERE project_id=?", (pid,)
        ).fetchall()
        for iid, fp in rows:
            newfp = os.path.join(new_img_dir, os.path.basename(fp))
            if newfp != fp:
                if APPLY:
                    con.execute("UPDATE imagerecord SET filepath=? WHERE id=?", (newfp, iid))
        if rows:
            log(f"[{pid}] updated {len(rows)} image filepaths -> {new_folder}")

        # 3. Rewrite imagePath in annotation JSONs.
        new_ann_dir = os.path.join(settings.annotations_dir, new_folder)
        if os.path.isdir(new_ann_dir):
            patched = 0
            for fn in os.listdir(new_ann_dir):
                if not fn.endswith(".json"):
                    continue
                p = os.path.join(new_ann_dir, fn)
                try:
                    with open(p, encoding="utf-8") as f:
                        j = json.load(f)
                except (OSError, json.JSONDecodeError, UnicodeDecodeError):
                    continue
                ip = j.get("imagePath")
                if not ip:
                    continue
                want = f"..\\..\\images\\{new_folder}\\{os.path.basename(ip)}"
                if ip != want:
                    j["imagePath"] = want
                    patched += 1
                    if APPLY:
                        with open(p, "w", encoding="utf-8") as f:
                            json.dump(j, f, ensure_ascii=False, indent=2)
            if patched:
                log(f"[{pid}] patched {patched} annotation imagePaths")

        # 4. Rewrite stored absolute paths in run tables (bare-id -> folder).
        def _swap(val):
            if not val:
                return val
            return (val.replace(f"\\{pid_s}\\", f"\\{new_folder}\\")
                       .replace(f"/{pid_s}/", f"/{new_folder}/"))

        for table, col in (("trainingrun", "output_dir"),
                           ("trainingrun", "dataset_path"),
                           ("trainingrun", "config_json"),
                           ("anomalyrun", "output_dir"),
                           ("anomalyrun", "config_json")):
            rows = con.execute(
                f"SELECT id, {col} FROM {table} WHERE project_id=? AND {col} IS NOT NULL",
                (pid,),
            ).fetchall()
            changed = 0
            for rid, val in rows:
                newval = _swap(val)
                if newval != val:
                    changed += 1
                    if APPLY:
                        con.execute(f"UPDATE {table} SET {col}=? WHERE id=?", (newval, rid))
            if changed:
                log(f"[{pid}] rewrote {changed} {table}.{col} paths")

    if APPLY:
        con.commit()
    con.close()
    log("\n" + ("DONE (applied)" if APPLY else "DRY RUN — re-run with --apply to perform changes"))


if __name__ == "__main__":
    main()
