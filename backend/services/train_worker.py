"""
VisionForge training worker — runs ONE YOLO training run in its own process.

Spawned by TrainingManager._run_subprocess (the server/Docker path). Isolation is the whole
point: each run gets its own CUDA context and its own CUDA_VISIBLE_DEVICES, so several runs
can proceed at once without the process-wide env race that Ultralytics' device selection
triggers when many trainings share one process.

Protocol: read a JSON config file (--config), run the training, and emit progress as JSON
lines on stdout — {"t":"metrics"|"status"|"log", ...} — which the parent mirrors into the
in-memory dicts the training WebSocket already serves. A SIGTERM (from the parent's stop()) is
turned into a graceful, epoch-boundary stop.
"""
import argparse
import json
import os
import signal
import sys
import threading

# Make the backend package importable whether launched with cwd=backend or elsewhere.
_HERE = os.path.dirname(os.path.abspath(__file__))
_BACKEND = os.path.dirname(_HERE)
if _BACKEND not in sys.path:
    sys.path.insert(0, _BACKEND)

from services.trainer import TrainingManager  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="path to the JSON job file")
    args = ap.parse_args()

    with open(args.config, encoding="utf-8") as fh:
        job = json.load(fh)
    run_id = int(job["run_id"])
    config = job["config"]
    dataset_yaml = job["dataset_yaml"]
    output_dir = job["output_dir"]

    tm = TrainingManager()

    def sink(ev: dict):
        try:
            sys.stdout.write(json.dumps(ev, ensure_ascii=False) + "\n")
            sys.stdout.flush()
        except Exception:
            pass

    tm._sink = sink
    tm._status[run_id] = "running"
    tm._metrics[run_id] = {}
    tm._stop_flags[run_id] = threading.Event()

    # Parent stop() sends SIGTERM (SIGINT on Windows via CTRL_BREAK not used) → graceful stop:
    # flip the same flag the batch/epoch callbacks watch, so weights up to the last epoch keep.
    def _on_term(signum, frame):
        tm._stop_flags[run_id].set()

    for _sig in (signal.SIGTERM, signal.SIGINT):
        try:
            signal.signal(_sig, _on_term)
        except (ValueError, OSError):
            pass  # not on the main thread / unsupported platform

    tm._train_blocking(run_id, config, dataset_yaml, output_dir)
    # _train_blocking always emits a terminal status via _set_status before returning.
    return 0


if __name__ == "__main__":
    sys.exit(main())
