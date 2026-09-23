import os, glob, sqlite3

# Check a few star label files
base = "d:/visionforge/data/datasets/14"
val_labels = os.path.join(base, "labels", "val")
for fname in ["front_bot_103150.txt", "front_bot_134800.txt"]:
    fpath = os.path.join(val_labels, fname)
    if os.path.exists(fpath):
        print(f"\n=== {fname} ===")
        with open(fpath) as f:
            print(f.read())

# Check imagerecord for project 14 — how are star annotations stored?
conn = sqlite3.connect("d:/visionforge/visionforge.db")
rows = conn.execute(
    "SELECT filename, labels_json FROM imagerecord WHERE project_id=14 AND labels_json LIKE '%star%' LIMIT 3"
).fetchall()
for r in rows:
    import json
    print(f"\nImage: {r[0]}")
    labels = json.loads(r[1]) if r[1] else []
    star = [l for l in labels if l.get('label') == 'star']
    print(f"  star annotations: {star[:2]}")
conn.close()
