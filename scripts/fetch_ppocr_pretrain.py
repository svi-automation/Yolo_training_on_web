"""
Download the warm-start recognition checkpoints for VisionForge OCR.

    python scripts/fetch_ppocr_pretrain.py            # every language in the registry
    python scripts/fetch_ppocr_pretrain.py en th      # only these
    python scripts/fetch_ppocr_pretrain.py --force    # re-download even if present

These are TRAINABLE checkpoints (.pdparams holding optimizer-compatible weights),
not inference models. Fine-tuning a few hundred crops from scratch does not
converge — the warm start is what makes a 40-epoch run on a small dataset work at
all, so training is blocked until the checkpoint for the project's language exists.

Files land in data/models/ocr/pretrain/ (gitignored) at the exact
`pretrained.prefix` the registry promises, because that prefix goes verbatim into
`Global.pretrained_model` and paddle appends '.pdparams' itself.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
REGISTRY = REPO / "config" / "ocr" / "languages.json"
PRETRAIN_DIR = REPO / "data" / "models" / "ocr" / "pretrain"

# Language labels are non-ASCII ("ไทย"); the default Windows console is cp1252 and
# would raise UnicodeEncodeError on the first print.
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def _load_registry() -> dict:
    with open(REGISTRY, "r", encoding="utf-8") as f:
        raw = json.load(f)
    # Languages are the top-level keys; the shared detection model lives under "_det".
    # Keep _det (it is fetchable), drop the "_comment"/"_note" doc keys.
    reg = {k: v for k, v in raw.items() if not k.startswith("_")}
    if "_det" in raw:
        reg["det"] = raw["_det"]
    return reg


def _download(url: str, dest: Path) -> None:
    """Stream to disk with a progress line. Writes to .part, then renames, so an
    interrupted download can never masquerade as a complete checkpoint."""
    tmp = dest.with_suffix(dest.suffix + ".part")
    tmp.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url) as resp, open(tmp, "wb") as out:
        total = int(resp.headers.get("Content-Length") or 0)
        done = 0
        while chunk := resp.read(1 << 20):
            out.write(chunk)
            done += len(chunk)
            if total:
                pct = 100 * done / total
                print(f"\r    {done/1e6:7.1f} / {total/1e6:.1f} MB  ({pct:5.1f}%)",
                      end="", flush=True)
            else:
                print(f"\r    {done/1e6:7.1f} MB", end="", flush=True)
    print()
    tmp.replace(dest)


def fetch(code: str, meta: dict, force: bool) -> bool:
    pre = meta.get("pretrained") or {}
    url, kind, prefix = pre.get("url"), pre.get("kind"), pre.get("prefix")
    if not (url and kind and prefix):
        print(f"[{code}] no pretrained entry in the registry — skipped")
        return False

    target = PRETRAIN_DIR / f"{prefix}.pdparams"
    if target.is_file() and not force:
        print(f"[{code}] already present: {target}  ({target.stat().st_size/1e6:.0f} MB)")
        return True

    print(f"[{code}] {meta.get('label', code)}")
    print(f"    {url}")
    PRETRAIN_DIR.mkdir(parents=True, exist_ok=True)

    if kind == "pdparams":
        _download(url, target)

    elif kind == "tar":
        # The tar carries its own top-level dir (e.g. en_PP-OCRv4_rec_train/), and the
        # registry prefix already includes it — so extract at PRETRAIN_DIR, not below it.
        with tempfile.TemporaryDirectory() as td:
            tarball = Path(td) / "model.tar"
            _download(url, tarball)
            with tarfile.open(tarball) as tf:
                members = [m for m in tf.getmembers()
                           if not (m.name.startswith("/") or ".." in Path(m.name).parts)]
                tf.extractall(PRETRAIN_DIR, members=members)
    else:
        print(f"[{code}] unknown pretrained.kind '{kind}' — skipped")
        return False

    if not target.is_file():
        print(f"[{code}] FAILED — expected {target} after unpacking", file=sys.stderr)
        return False
    print(f"    ✅ {target}  ({target.stat().st_size/1e6:.0f} MB)")
    return True


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("langs", nargs="*", help="language codes (default: all)")
    ap.add_argument("--force", action="store_true", help="re-download if already present")
    args = ap.parse_args()

    registry = _load_registry()
    codes = args.langs or sorted(registry)
    unknown = [c for c in codes if c not in registry]
    if unknown:
        print(f"unknown language(s): {unknown}. known: {sorted(registry)}", file=sys.stderr)
        return 2

    ok = all(fetch(c, registry[c], args.force) for c in codes)
    print("\nDone." if ok else "\nSome checkpoints failed.", f"→ {PRETRAIN_DIR}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
