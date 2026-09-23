"""
PaddleOCR recognition trainer — drives `tools/train.py` in the sidecar interpreter.

Mirrors AnomalyTrainingManager's shape (in-memory _status/_metrics/_logs/_stop_flags
keyed by run_id, polled by both the REST status endpoint and the WebSocket), with one
structural difference: the work happens in a *separate process*, so stopping means
terminating a Popen rather than tripping a flag a callback will notice.

The reference GUI streams paddle's stdout to a text widget and parses nothing — which
is why it has no progress bar. Everything paddle prints is regex-able; _parse() turns
those lines into live epoch/accuracy/loss.
"""
from __future__ import annotations

import asyncio
import os
import re
import subprocess
import sys
import threading
import time
from collections import defaultdict, deque
from datetime import datetime
from typing import Any, Deque, Dict, Optional

from loguru import logger

from core import paddle_env

# ── Log parsing ──────────────────────────────────────────────────────────────
# Sample lines:
#   [2026/06/14 21:18:05] ppocr INFO: epoch: [1/40], global_step: 10, lr: 0.000000,
#       acc: 0.999998, norm_edit_dis: 1.000000, CTCLoss: 0.049496, NRTRLoss: 0.787277,
#       loss: 0.837120, avg_reader_cost: ...
#   [2026/06/14 21:19:44] ppocr INFO: cur metric, acc: 0.92765, norm_edit_dis: 0.99103, fps: 51.8
#   [2026/06/14 21:19:44] ppocr INFO: best metric, acc: 0.93, ...
#
# The [,\s] before each key is load-bearing, not style: a bare `loss:` also matches
# inside "CTCLoss:" and "NRTRLoss:", and a bare `acc:` matches inside "best_acc:".
# Without the boundary the progress bar silently reports the wrong number.
_TRAIN = re.compile(
    r"epoch:\s*\[(\d+)/(\d+)\]"
    r".*?global_step:\s*(\d+)"
    r"(?:.*?[,\s]lr:\s*([\d.eE+-]+))?"
    r"(?:.*?[,\s]acc:\s*([\d.eE+-]+))?"
    r"(?:.*?[,\s]norm_edit_dis:\s*([\d.eE+-]+))?"
    r"(?:.*?[,\s]loss:\s*([\d.eE+-]+))?"
)
_EVAL = re.compile(r"cur metric.*?[,\s]acc:\s*([\d.eE+-]+).*?[,\s]norm_edit_dis:\s*([\d.eE+-]+)")
_BEST = re.compile(r"best metric.*?[,\s]acc:\s*([\d.eE+-]+)")
# Detection reports precision / recall / hmean instead of acc / norm_edit_dis. hmean is
# the headline number (the F-measure), so it plays the role best_acc does for rec.
_EVAL_DET = re.compile(r"cur metric.*?[,\s]precision:\s*([\d.eE+-]+)"
                       r".*?[,\s]recall:\s*([\d.eE+-]+).*?[,\s]hmean:\s*([\d.eE+-]+)")
_BEST_DET = re.compile(r"best metric.*?[,\s]hmean:\s*([\d.eE+-]+)")
_ERROR = re.compile(r"(Error|Traceback|CUDA out of memory|RuntimeError)", re.I)


def _f(v: Optional[str]) -> Optional[float]:
    try:
        return float(v) if v is not None else None
    except (TypeError, ValueError):
        return None


class OCRTrainingManager:
    def __init__(self) -> None:
        self._status: Dict[int, str] = {}
        self._metrics: Dict[int, Dict[str, Any]] = defaultdict(dict)
        self._logs: Dict[int, Deque[str]] = defaultdict(lambda: deque(maxlen=400))
        # Metric history for the live loss curve. _metrics only ever holds the LATEST
        # values, which is enough for a number but not for a trend — and a rising or
        # flat-lining loss is the thing you actually want to catch mid-run.
        self._history: Dict[int, Deque[Dict[str, Any]]] = defaultdict(lambda: deque(maxlen=5000))
        self._stop_flags: Dict[int, threading.Event] = defaultdict(threading.Event)
        # Popen handles: an external process cannot be interrupted from a callback.
        self._procs: Dict[int, subprocess.Popen] = {}
        self._started: Dict[int, float] = {}

    # ── State (read by the REST poll and the WebSocket) ──────────────────────
    def get_status(self, run_id: int) -> str:
        return self._status.get(run_id, "pending")

    def get_metrics(self, run_id: int) -> Dict[str, Any]:
        return dict(self._metrics.get(run_id, {}))

    def get_logs(self, run_id: int) -> list[str]:
        return list(self._logs.get(run_id, []))

    def log(self, run_id: int, line: str) -> None:
        self._logs[run_id].append(line)

    def stop(self, run_id: int) -> bool:
        """Ask the run to stop. Idempotent."""
        self._stop_flags[run_id].set()
        proc = self._procs.get(run_id)
        if proc and proc.poll() is None:
            try:
                proc.terminate()
                logger.info(f"OCR run {run_id}: terminate() sent to pid {proc.pid}")
            except Exception as exc:
                logger.warning(f"OCR run {run_id}: terminate failed: {exc}")
            return True
        return False

    # ── Parsing ──────────────────────────────────────────────────────────────
    def get_history(self, run_id: int) -> list[Dict[str, Any]]:
        return list(self._history.get(run_id, []))

    def _parse(self, run_id: int, line: str) -> None:
        m = _TRAIN.search(line)
        if m:
            epoch, epochs, step, lr, acc, ned, loss = m.groups()
            cur = self._metrics[run_id]
            cur.update({
                "epoch": int(epoch),
                "epochs": int(epochs),
                "global_step": int(step),
                "lr": _f(lr),
                "loss": _f(loss),
            })
            if acc is not None:
                cur["train_acc"] = _f(acc)
            if ned is not None:
                cur["train_norm_edit_dis"] = _f(ned)
            self._history[run_id].append({
                "t": "train",
                "step": int(step),
                "epoch": int(epoch),
                "loss": _f(loss),
                "lr": _f(lr),
                "acc": _f(acc),
            })

            started = self._started.get(run_id)
            if started:
                elapsed = time.time() - started
                cur["elapsed"] = int(elapsed)
                done = int(epoch)
                if done > 0:
                    per_epoch = elapsed / done
                    cur["eta"] = int(per_epoch * (int(epochs) - done))
            return

        m = _EVAL.search(line)
        if m:
            acc, ned = _f(m.group(1)), _f(m.group(2))
            cur = self._metrics[run_id]
            self._history[run_id].append({
                "t": "eval",
                "step": int(cur.get("global_step") or 0),
                "epoch": int(cur.get("epoch") or 0),
                "acc": acc,
                "ned": ned,
            })
            cur["acc"] = acc
            cur["norm_edit_dis"] = ned
            if acc is not None and acc > (cur.get("best_acc") or 0):
                cur["best_acc"] = acc
                cur["best_norm_edit_dis"] = ned
            return

        # Detection eval: precision / recall / hmean. hmean stands in for best_acc so the
        # DB row, the loss curve and the UI need no det-specific plumbing.
        m = _EVAL_DET.search(line)
        if m:
            prec, rec, hmean = _f(m.group(1)), _f(m.group(2)), _f(m.group(3))
            cur = self._metrics[run_id]
            self._history[run_id].append({
                "t": "eval",
                "step": int(cur.get("global_step") or 0),
                "epoch": int(cur.get("epoch") or 0),
                "acc": hmean,          # the curve plots this as "accuracy"
                "precision": prec, "recall": rec, "hmean": hmean,
            })
            cur["acc"] = hmean
            cur["precision"] = prec
            cur["recall"] = rec
            cur["hmean"] = hmean
            if hmean is not None and hmean > (cur.get("best_acc") or 0):
                cur["best_acc"] = hmean
            return

        m = _BEST.search(line) or _BEST_DET.search(line)
        if m:
            best = _f(m.group(1))
            if best is not None:
                self._metrics[run_id]["best_acc"] = best

    # ── Run ──────────────────────────────────────────────────────────────────
    async def run_training(self, run_id: int, config_path: str, use_gpu: bool = True) -> None:
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(None, self._train_blocking, run_id, config_path, use_gpu)

    def _train_blocking(self, run_id: int, config_path: str, use_gpu: bool) -> None:
        self._status[run_id] = "running"
        self._stop_flags[run_id].clear()
        self._started[run_id] = time.time()

        py = paddle_env.resolve_paddle_python()
        paddle_dir = paddle_env.paddleocr_dir()
        if not py:
            self._fail(run_id, "PaddleOCR runtime not found. Create .venv-paddle "
                               "(pip install -r requirements-paddle.txt) or set "
                               "paddle_python_exe in Settings.")
            return
        if not os.path.isfile(os.path.join(paddle_dir, "tools", "train.py")):
            self._fail(run_id, f"tools/train.py not found under {paddle_dir}")
            return

        cmd = [py, "tools/train.py", "-c", config_path,
               "-o", f"Global.use_gpu={'true' if use_gpu else 'false'}"]
        self.log(run_id, f"$ {' '.join(cmd)}")
        self.log(run_id, f"  cwd: {paddle_dir}")

        try:
            proc = subprocess.Popen(
                cmd,
                cwd=paddle_dir,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,   # paddle writes progress to both
                text=True,
                bufsize=1,
                env=paddle_env.paddle_env(py),
                encoding="utf-8",
                errors="replace",           # a decode error must not kill the run
                creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0),
            )
        except Exception as exc:
            self._fail(run_id, f"Could not launch trainer: {exc}")
            return

        self._procs[run_id] = proc
        saw_error: Optional[str] = None
        try:
            for line in proc.stdout:                     # type: ignore[union-attr]
                line = line.rstrip()
                if not line:
                    continue
                self.log(run_id, line)
                self._parse(run_id, line)
                if _ERROR.search(line) and saw_error is None:
                    saw_error = line
            rc = proc.wait()
        except Exception as exc:
            self._fail(run_id, f"Trainer stream failed: {exc}")
            return
        finally:
            self._procs.pop(run_id, None)

        if self._stop_flags[run_id].is_set():
            self._status[run_id] = "stopped"
            self.log(run_id, "--- stopped by user ---")
        elif rc == 0:
            self._status[run_id] = "done"
            self.log(run_id, "--- training finished ---")
        else:
            self._status[run_id] = "failed"
            self._metrics[run_id]["error"] = saw_error or f"exit code {rc}"
            self.log(run_id, f"--- FAILED (exit {rc}) ---")

    def _fail(self, run_id: int, msg: str) -> None:
        logger.error(f"OCR run {run_id}: {msg}")
        self._status[run_id] = "failed"
        self._metrics[run_id]["error"] = msg
        self.log(run_id, f"ERROR: {msg}")

    # ── Export (same log stream, so the UI shows it for free) ────────────────
    def run_subprocess(self, run_id: int, cmd: list[str], cwd: str) -> int:
        """Run a sidecar command, streaming into this run's log. Returns the exit code."""
        # Build the loader env for the interpreter ACTUALLY being run (cmd[0]) — export runs a
        # different venv (paddle 2.6.1) than training (paddle 3.x), and each needs its own
        # site-packages/nvidia on the path. Fall back to the training interpreter otherwise.
        py = cmd[0] if (cmd and os.path.isfile(cmd[0])) else paddle_env.resolve_paddle_python()
        self.log(run_id, f"$ {' '.join(cmd)}")
        proc = subprocess.Popen(
            cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1, env=paddle_env.paddle_env(py or sys.executable),
            encoding="utf-8", errors="replace",
        )
        self._procs[run_id] = proc
        try:
            for line in proc.stdout:                     # type: ignore[union-attr]
                line = line.rstrip()
                if line:
                    self.log(run_id, line)
            return proc.wait()
        finally:
            self._procs.pop(run_id, None)


def parse_log_file(path: str) -> list[Dict[str, Any]]:
    """Rebuild the metric history from paddle's own train.log.

    The in-memory history dies with the process, but paddle writes train.log into the
    run's output dir — so a finished run (or one from before a restart) can still be
    charted. Same regexes as the live parser, so the curves are identical.
    """
    points: list[Dict[str, Any]] = []
    if not os.path.isfile(path):
        return points
    last_step = last_epoch = 0
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                m = _TRAIN.search(line)
                if m:
                    epoch, _epochs, step, lr, acc, _ned, loss = m.groups()
                    last_step, last_epoch = int(step), int(epoch)
                    points.append({"t": "train", "step": last_step, "epoch": last_epoch,
                                   "loss": _f(loss), "lr": _f(lr), "acc": _f(acc)})
                    continue
                m = _EVAL.search(line)
                if m:
                    points.append({"t": "eval", "step": last_step, "epoch": last_epoch,
                                   "acc": _f(m.group(1)), "ned": _f(m.group(2))})
    except OSError as exc:
        logger.warning(f"Could not read {path}: {exc}")
    return points


ocr_training_manager = OCRTrainingManager()
