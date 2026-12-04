"""
Trainer Service — Orchestrates YOLOv8/v11 training using Ultralytics

Runs training in a thread pool to avoid blocking the event loop.
Streams metrics back via in-memory state that WebSocket endpoint reads.
"""
import asyncio
import os
import threading
import time as _time
from collections import defaultdict, deque
from datetime import datetime
from typing import Dict, Optional
from loguru import logger

#: Minutes without any worker output before a run is declared stuck and killed.
STALL_MIN = 15


class _UserStop(Exception):
    """Raised inside a YOLO callback to abort training immediately at a batch boundary."""
    pass


class _VFBlur:
    """Randomly blur the training image with probability ``p`` — motion or gaussian.

    Ultralytics only ships a blur augmentation through Albumentations (hardcoded at
    p=0.01), and Albumentations is an optional dep we don't install, so there is no
    blur knob at all. This is a plain transform in the YOLO ``labels`` protocol
    (takes/returns the labels dict) that we splice into the dataset pipeline instead.

    Blur is pixel-level, so bounding boxes and masks are left untouched. Module-level
    (not a closure) so it stays picklable when workers>0. Motion blur is included
    because that is the real-world failure mode here — parts photographed in motion.
    """

    def __init__(self, p: float, kmax: int = 7):
        self.p = float(p)
        self.kmax = max(3, int(kmax))

    def __call__(self, labels):
        import random
        import cv2
        import numpy as np

        if random.random() >= self.p:
            return labels
        img = labels.get("img")
        if img is None:
            return labels
        ksizes = list(range(3, self.kmax + 1, 2))   # odd kernels 3..kmax
        k = random.choice(ksizes)
        if random.random() < 0.5:
            labels["img"] = cv2.GaussianBlur(img, (k, k), 0)
        else:
            kern = np.zeros((k, k), np.float32)
            if random.random() < 0.5:
                kern[k // 2, :] = 1.0    # horizontal streak
            else:
                kern[:, k // 2] = 1.0    # vertical streak
            kern /= k
            labels["img"] = cv2.filter2D(img, -1, kern)
        return labels


def _safe_device_count() -> int:
    try:
        import torch
        return torch.cuda.device_count()
    except Exception:
        return 0


def _is_frozen() -> bool:
    """True inside a PyInstaller .exe, where sys.executable is the app itself (no separate
    interpreter to spawn a worker), so training must run in-process instead of a subprocess."""
    import sys
    return bool(getattr(sys, "frozen", False))


class TrainingManager:
    """
    Manages one or more concurrent YOLO training jobs.
    Each job runs in a background thread; metrics are stored in-memory.
    """

    def __init__(self):
        self._metrics: Dict[int, dict]              = {}
        self._logs:    Dict[int, deque]              = defaultdict(lambda: deque(maxlen=200))
        self._status:  Dict[int, str]               = {}
        self._stop_flags: Dict[int, threading.Event] = {}
        # Subprocess handles for the isolated-training path (Docker/server): one Popen per run.
        self._procs: Dict[int, "subprocess.Popen"] = {}
        # When set (only inside a worker subprocess), every metrics/status/log update is also
        # emitted as a JSON line on stdout so the parent can mirror it into its own dicts.
        self._sink = None

    # ── State setters (single choke-point so the worker can emit + parent can mirror) ──

    def _set_metrics(self, run_id: int, data: dict):
        self._metrics[run_id] = data
        if self._sink:
            self._sink({"t": "metrics", "run_id": run_id, "data": data})

    def _set_status(self, run_id: int, status: str):
        self._status[run_id] = status
        if self._sink:
            self._sink({"t": "status", "run_id": run_id, "status": status})

    # ── Public interface ──────────────────────────────────────────────────────

    async def run_training(self, run_id: int, config: dict, dataset_yaml: str, output_dir: str):
        """Start training asynchronously (runs in thread pool).

        On the server/Docker build each run is isolated in its OWN subprocess (its own CUDA
        context + CUDA_VISIBLE_DEVICES), so several can run at once without the process-wide
        env race that Ultralytics' device select otherwise triggers. In a frozen .exe there is
        no separate interpreter to spawn, so we fall back to the in-process thread path.
        """
        self._status[run_id]     = "running"
        self._metrics[run_id]    = {}
        self._stop_flags[run_id] = threading.Event()

        loop = asyncio.get_event_loop()
        target = self._train_blocking if _is_frozen() else self._run_subprocess
        await loop.run_in_executor(
            None,
            target,
            run_id, config, dataset_yaml, output_dir,
        )

    def stop(self, run_id: int):
        # In-process path: flip the flag the callbacks watch. Subprocess path: SIGTERM the
        # worker, whose signal handler flips the same flag for a graceful (epoch-boundary) stop.
        proc = self._procs.get(run_id)
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
            except Exception as exc:
                logger.warning(f"stop: terminate run {run_id} failed: {exc}")
        if run_id in self._stop_flags:
            self._stop_flags[run_id].set()

    # ── Isolated subprocess path (parent side) ─────────────────────────────────

    def _run_subprocess(self, run_id: int, config: dict, dataset_yaml: str, output_dir: str):
        """Spawn train_worker.py, tail its JSON-lines, mirror them into our own dicts."""
        import json as _json
        import subprocess
        import sys
        import tempfile

        here = os.path.dirname(os.path.abspath(__file__))
        worker = os.path.join(here, "train_worker.py")
        backend_dir = os.path.dirname(here)

        cfg_fd, cfg_path = tempfile.mkstemp(prefix=f"vf_train_{run_id}_", suffix=".json")
        with os.fdopen(cfg_fd, "w", encoding="utf-8") as fh:
            _json.dump({"config": config, "dataset_yaml": dataset_yaml,
                        "output_dir": output_dir, "run_id": run_id}, fh)

        env = dict(os.environ, PYTHONUNBUFFERED="1")
        env["PYTHONPATH"] = backend_dir + os.pathsep + env.get("PYTHONPATH", "")
        # Ultralytics downloads base weights (yolo11n-seg.pt, the AMP-check yolo26n.pt, fonts)
        # into the cwd and its config dir. Keep them in the data dir: in Docker that is the
        # bind mount, so they survive container recreation and don't fill the container disk
        # (a full Docker disk fails training with "Insufficient free disk space").
        from core.config import settings
        yolo_home = os.path.join(settings.data_dir, ".ultralytics")
        os.makedirs(os.path.join(yolo_home, "config"), exist_ok=True)   # must exist or Ultralytics falls back to /tmp
        env.setdefault("YOLO_CONFIG_DIR", os.path.join(yolo_home, "config"))
        env.setdefault("TORCH_HOME", os.path.join(yolo_home, "torch"))
        cmd = [sys.executable, worker, "--config", cfg_path]
        self._log(run_id, f"Spawning training worker (pid via {os.path.basename(sys.executable)})")
        try:
            proc = subprocess.Popen(
                cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, bufsize=1, env=env, cwd=yolo_home,
            )
            self._procs[run_id] = proc
            saw_status = False

            # Watchdog: a torch DataLoader can deadlock (all workers idle, main waiting on
            # a batch that never arrives — seen at 24 worker processes) and it has no
            # timeout, so the run would sit at "epoch 3/200" forever holding the GPU.
            # No output for STALL_MIN or 5 epochs (whichever is longer) → kill it.
            last = [_time.time()]

            def _watch():
                while proc.poll() is None:
                    _time.sleep(30)
                    spe = (self._metrics.get(run_id) or {}).get("sec_per_epoch") or 0
                    limit = max(STALL_MIN * 60, 5 * float(spe))
                    if _time.time() - last[0] > limit and proc.poll() is None:
                        self._log(run_id, f"❌ No progress for {int(limit // 60)} min — training "
                                          f"looks stuck (DataLoader deadlock?). Killing the worker. "
                                          f"Retry with fewer workers (e.g. 4).")
                        proc.kill()
                        return
            threading.Thread(target=_watch, daemon=True).start()

            for line in proc.stdout:                       # blocks until EOF
                last[0] = _time.time()
                line = line.rstrip("\n")
                if not line:
                    continue
                try:
                    ev = _json.loads(line)
                except ValueError:
                    self._log(run_id, line)                # not JSON → treat as a raw log line
                    continue
                t = ev.get("t")
                if t == "metrics":
                    self._metrics[run_id] = ev.get("data", {})
                elif t == "status":
                    self._status[run_id] = ev.get("status", "running")
                    saw_status = True
                elif t == "log":
                    self._logs[run_id].append(ev.get("line", ""))
            proc.wait()
            if not saw_status:
                # Worker died before reporting a terminal state (crash / OOM-kill).
                self._set_status(run_id, "failed")
                self._log(run_id, f"❌ Training worker exited early (code {proc.returncode})")
        except Exception as exc:
            self._set_status(run_id, "failed")
            self._log(run_id, f"❌ Could not run training worker: {exc}")
            logger.exception(f"Training run {run_id} worker error: {exc}")
        finally:
            self._procs.pop(run_id, None)
            try:
                os.remove(cfg_path)
            except OSError:
                pass

    def get_metrics(self, run_id: int) -> dict:
        return self._metrics.get(run_id, {})

    def get_status(self, run_id: int) -> str:
        return self._status.get(run_id, "unknown")

    def get_recent_logs(self, run_id: int, n: int = 20) -> list:
        return list(self._logs[run_id])[-n:]

    # ── Blocking training thread ──────────────────────────────────────────────

    def _train_blocking(self, run_id: int, config: dict, dataset_yaml: str, output_dir: str):
        import torch
        from core.config import settings as _settings
        from services.mlflow_tracking import TrainingTracker
        # Inert unless a tracking URI is configured; see services/mlflow_tracking.py.
        tracker = TrainingTracker(_settings.mlflow_tracking_uri, lambda m: self._log(run_id, m))
        model = None
        try:
            from ultralytics import YOLO

            model_variant = config.get("model_variant", "yolov8s")
            # Simple-mode / "auto" → the project default (yolo26n, seg variant for segmentation).
            if model_variant in ("", "auto", None):
                model_variant = "yolo26n-seg" if config.get("task") == "segment" else "yolo26n"
            # Prefer explicit custom model path if provided
            custom_path = config.get("custom_model_path") or ""
            if custom_path and os.path.isfile(custom_path):
                model_name = custom_path
                self._log(run_id, f"Using custom model: {model_name}")
            else:
                pt_name = model_variant if model_variant.endswith(".pt") else f"{model_variant}.pt"
                # Check pretrained models dir first (for models not in Ultralytics hub)
                from core.config import settings
                pretrained_path = os.path.join(settings.models_dir, "pretrained", pt_name)
                if os.path.isfile(pretrained_path):
                    model_name = pretrained_path
                    self._log(run_id, f"Found pretrained model: {model_name}")
                else:
                    model_name = pt_name

            self._log(run_id, f"Loading model: {model_name}")
            model = YOLO(model_name)

            # Ultralytics ships its own MLflow logger, ON by default and dormant only
            # while mlflow is not installed. It is unguarded — a tracking server that
            # is down crashes the run — so it comes off every trainer, tracking or not.
            from services.mlflow_tracking import strip_builtin
            model.add_callback("on_pretrain_routine_start", strip_builtin)

            # ── Single per-epoch callback: metrics + ETA ──────────────────────
            _epoch_times: list = []
            _best_map = [0.0]
            _train_start = _time.time()

            def on_train_epoch_end(trainer):
                _epoch_times.append(_time.time())
                epoch   = trainer.epoch + 1
                total   = config.get("epochs", 100)
                metrics = trainer.metrics or {}

                # ETA calculation (needs ≥2 completed epochs)
                avg_s = 0.0
                if len(_epoch_times) >= 2:
                    avg_s    = (_epoch_times[-1] - _epoch_times[0]) / (len(_epoch_times) - 1)
                    eta_secs = int(avg_s * max(total - epoch, 0))
                    h, rem   = divmod(eta_secs, 3600)
                    m2, s    = divmod(rem, 60)
                    eta_str  = (f"{h}h {m2:02d}m {s:02d}s" if h else f"{m2}m {s:02d}s")
                else:
                    eta_str  = "calculating..."

                elapsed     = int(_time.time() - _train_start)
                eh, erem    = divmod(elapsed, 3600)
                em, es      = divmod(erem, 60)
                elapsed_str = (f"{eh}h {em:02d}m {es:02d}s" if eh else f"{em}m {es:02d}s")

                _best_map[0] = max(_best_map[0], metrics.get("metrics/mAP50(B)", 0))
                self._set_metrics(run_id, {
                    "epoch":     epoch,
                    "epochs":    total,
                    "map50":     round(metrics.get("metrics/mAP50(B)", 0), 4),
                    "best_map50": round(_best_map[0], 4),
                    "map50_95":  round(metrics.get("metrics/mAP50-95(B)", 0), 4),
                    "precision": round(metrics.get("metrics/precision(B)", 0), 4),
                    "recall":    round(metrics.get("metrics/recall(B)", 0), 4),
                    "box_loss":  round(float(trainer.loss_items[0]) if trainer.loss_items is not None else 0, 4),
                    "cls_loss":  round(float(trainer.loss_items[1]) if trainer.loss_items is not None and len(trainer.loss_items) > 1 else 0, 4),
                    "dfl_loss":  round(float(trainer.loss_items[2]) if trainer.loss_items is not None and len(trainer.loss_items) > 2 else 0, 4),
                    "eta":       eta_str,
                    "elapsed":   elapsed_str,
                    # Persisted after the run to calibrate future pre-run time estimates.
                    "sec_per_epoch": round(avg_s, 2),
                })

                self._log(run_id,
                    f"Epoch {epoch}/{total} — "
                    f"mAP50={self._metrics[run_id]['map50']} "
                    f"box={self._metrics[run_id]['box_loss']} "
                    f"ETA={eta_str}"
                )

                if self._stop_flags[run_id].is_set():
                    self._log(run_id, "Stop requested — halting training...")
                    # Set YOLO's internal stop flag to gracefully stop training
                    trainer.stop = True

            model.add_callback("on_train_epoch_end", on_train_epoch_end)

            # ── Check stop flag on every batch for faster response ────────────
            def on_train_batch_end(trainer):
                if self._stop_flags[run_id].is_set():
                    # Raise immediately — stops at this batch boundary, not end of epoch
                    raise _UserStop()

            model.add_callback("on_train_batch_end", on_train_batch_end)

            # Capture the ACTUAL batch (AutoBatch/-1 resolves at runtime) and reset the CUDA
            # peak-memory counter, so after training we can record real peak VRAM for the
            # estimate calibration.
            _cap = {"batch": None}
            def on_train_start_vram(trainer):
                _cap["batch"] = getattr(trainer, "batch_size", None) or getattr(
                    getattr(trainer, "args", None), "batch", None)
                try:
                    import torch as _t
                    if _t.cuda.is_available():
                        _t.cuda.reset_peak_memory_stats()
                except Exception:
                    pass
            model.add_callback("on_train_start", on_train_start_vram)

            # ── Resolve device ────────────────────────────────────────────────
            # is_available() can be True while device_count()==0 (hidden/broken
            # CUDA: Optimus laptops, bad CUDA_VISIBLE_DEVICES, frozen re-exec).
            # Require a real device, else fall back to CPU instead of crashing.
            try:
                cuda_ok = torch.cuda.is_available() and torch.cuda.device_count() > 0
            except Exception:
                cuda_ok = False

            raw_device = config.get("device", "auto")
            if raw_device == "auto":
                raw_device = "0" if cuda_ok else "cpu"
            elif raw_device not in ("cpu", "mps") and not cuda_ok:
                self._log(run_id,
                          f"Requested device '{raw_device}' but no usable CUDA GPU "
                          f"(is_available={torch.cuda.is_available()}, "
                          f"device_count={_safe_device_count()}). Falling back to CPU.")
                raw_device = "cpu"
            self._log(run_id, f"Using device: {raw_device}")

            # NOTE: do NOT touch torch.cuda (empty_cache / mem_get_info) here.
            # Initializing the CUDA context before Ultralytics sets
            # CUDA_VISIBLE_DEVICES for the chosen device breaks device
            # enumeration (device_count() drops to 0 → "Invalid CUDA device=0").
            # Let Ultralytics select and report the device itself.

            task = config.get("task", "detect")
            self._log(run_id, f"Task: {task} | Model: {model_name} | Device: {raw_device}")

            train_args = dict(
                data          = dataset_yaml,
                epochs        = config.get("epochs", 100),
                batch         = config.get("batch_size", 16),
                imgsz         = config.get("imgsz", 640),
                device        = raw_device,
                lr0           = config.get("lr0", 0.01),
                patience      = config.get("patience", 50),
                augment       = config.get("augment", True),
                cache         = config.get("cache", False),
                project       = output_dir,
                name          = config.get("run_name", "weights") or "weights",
                exist_ok      = True,
                plots         = True,
                verbose       = True,
                task          = task,
                # Advanced parameters
                optimizer     = config.get("optimizer", "auto"),
                momentum      = config.get("momentum", 0.937),
                weight_decay  = config.get("weight_decay", 0.0005),
                lrf           = config.get("lrf", 0.01),
                warmup_epochs = config.get("warmup_epochs", 3.0),
                close_mosaic  = config.get("close_mosaic", 10),
                iou           = config.get("iou", 0.7),
                label_smoothing = config.get("label_smoothing", 0.0),
                dropout       = config.get("dropout", 0.0),
                box           = config.get("box", 7.5),
                cls           = config.get("cls", 0.5),
                dfl           = config.get("dfl", 1.5),
                mosaic        = config.get("mosaic", 1.0),
                mixup         = config.get("mixup", 0.0),
                copy_paste    = config.get("copy_paste", 0.0),
                copy_paste_mode = config.get("copy_paste_mode", "flip"),
                # A frozen .exe cannot fork dataloader workers (each would re-launch the
                # app), so force single-process there whatever the user asked for.
                workers       = 0 if _is_frozen() else int(config.get("workers", 8)),
                fliplr        = config.get("fliplr", 0.5),
                flipud        = config.get("flipud", 0.0),
                degrees       = config.get("degrees", 0.0),
                translate     = config.get("translate", 0.0),
                scale         = config.get("scale", 0.5),
                shear         = config.get("shear", 0.0),
                perspective   = config.get("perspective", 0.0),
                multi_scale   = config.get("multi_scale", False),
                cos_lr        = config.get("cos_lr", False),
                hsv_h         = config.get("hsv_h", 0.015),
                hsv_s         = config.get("hsv_s", 0.7),
                hsv_v         = config.get("hsv_v", 0.4),
                erasing       = config.get("erasing", 0.4),
                max_det       = config.get("max_det", 300),
            )

            # "none" → None: ultralytics re-injects colour jitter through auto_augment,
            # which undoes a deliberately lowered hsv_* setting.
            aa = config.get("auto_augment", "randaugment")
            train_args["auto_augment"] = None if aa in ("none", "", None) else aa

            # conf=None means "use the ultralytics default" — only override when set.
            if config.get("conf") is not None:
                train_args["conf"] = float(config["conf"])

            if task == "segment":
                train_args["overlap_mask"] = config.get("overlap_mask", True)
                train_args["mask_ratio"] = int(config.get("mask_ratio", 4))
            if task == "segment" and config.get("retina_masks", False):
                train_args["retina_masks"] = True

            # ── Per-class weights via callback ─────────────────────────────
            raw_cw = config.get("class_weights", "") or ""
            if raw_cw.strip():
                try:
                    cw_list = [float(x.strip()) for x in raw_cw.split(",") if x.strip()]
                    import torch as _torch
                    def on_train_start(trainer):
                        try:
                            cw_tensor = _torch.tensor(cw_list, dtype=_torch.float32)
                            if hasattr(trainer, 'model') and hasattr(trainer.model, 'criterion'):
                                crit = trainer.model.criterion
                                if hasattr(crit, 'cls_pw') or hasattr(crit, 'BCEcls'):
                                    pass  # scalar-only; skip if shape mismatch
                                # Set on loss object if it accepts pos_weight
                                for attr in ('BCEcls', 'bce_cls', 'cls_loss'):
                                    loss_fn = getattr(crit, attr, None)
                                    if loss_fn is not None and hasattr(loss_fn, 'pos_weight'):
                                        loss_fn.pos_weight = cw_tensor.to(loss_fn.pos_weight.device if loss_fn.pos_weight is not None else 'cpu')
                                        self._log(run_id, f"Applied class weights to {attr}: {cw_list}")
                                        break
                        except Exception as _e:
                            self._log(run_id, f"Warning: could not apply class weights — {_e}")
                    model.add_callback("on_train_start", on_train_start)
                    self._log(run_id, f"Class weights registered: {cw_list}")
                except ValueError:
                    self._log(run_id, f"Warning: invalid class_weights value '{raw_cw}', ignoring")

            # ── Blur augmentation via callback ─────────────────────────────
            # Splice a blur transform into the train dataset pipeline (Ultralytics
            # exposes no blur arg). Re-applied on epoch start because close_mosaic
            # rebuilds the pipeline mid-run, which would otherwise drop it.
            blur_p = float(config.get("blur", 0.0) or 0.0)
            if blur_p > 0:
                def _insert_blur(trainer):
                    try:
                        comp = trainer.train_loader.dataset.transforms
                        tlist = getattr(comp, "transforms", None)
                        if not isinstance(tlist, list):
                            return
                        if any(type(t).__name__ == "_VFBlur" for t in tlist):
                            return   # already spliced into this pipeline
                        # Insert before Format (which tensorizes the image); fall back
                        # to the end if the layout ever changes.
                        idx = next((i for i, t in enumerate(tlist)
                                    if type(t).__name__ == "Format"), len(tlist))
                        comp.insert(idx, _VFBlur(blur_p))
                        self._log(run_id, f"Blur augmentation active (p={blur_p})")
                    except Exception as _e:
                        self._log(run_id, f"Warning: could not enable blur aug — {_e}")
                model.add_callback("on_train_start", _insert_blur)
                model.add_callback("on_train_epoch_start", _insert_blur)

            # ── Pre-tiling ────────────────────────────────────────────────────
            if config.get("tile_enabled", False):
                from services.tiler import tile_dataset
                t_size = int(config.get("tile_size", 640))
                t_overlap = float(config.get("tile_overlap", 0.2))
                t_min_vis = float(config.get("tile_min_visibility", 0.1))
                self._log(run_id, f"Pre-tiling: tile_size={t_size}, overlap={t_overlap:.0%}...")
                tiled_yaml = tile_dataset(
                    src_dataset_dir=os.path.dirname(dataset_yaml),
                    dst_dataset_dir=os.path.dirname(dataset_yaml) + "_tiled",
                    tile_size=t_size,
                    overlap=t_overlap,
                    min_visibility=t_min_vis,
                    log_fn=lambda msg: self._log(run_id, msg),
                )
                train_args["data"] = tiled_yaml
                self._log(run_id, f"Using tiled dataset: {tiled_yaml}")

            # ── MLflow (optional) ─────────────────────────────────────────────
            # Started last, once train_args are final (tiling may have swapped the
            # dataset), so the run records exactly what was trained.
            if tracker.uri:
                from services.mlflow_tracking import (
                    dataset_fingerprint, experiment_name, host)
                try:
                    fp = dataset_fingerprint(dataset_yaml)
                except Exception as _e:
                    fp = {"dataset.sha256": f"unavailable: {_e}"}
                tags = {
                    "visionforge.run_id": run_id,
                    "visionforge.project_id": config.get("project_id", ""),
                    "visionforge.model": model_name,
                    "visionforge.task": task,
                    "host": host(),
                    **fp,
                }
                if train_args.get("data") != dataset_yaml:
                    tags["dataset.tiled"] = "true"
                if tracker.start(experiment_name(output_dir, config.get("project_id")),
                                 train_args.get("name", "weights"),
                                 params={**train_args, "model": model_name},
                                 tags=tags):
                    tracker.log_dataset(fp)
                    _last_step = [None]

                    def _mlflow_epoch(trainer):
                        m = dict(trainer.metrics or {})
                        if _last_step[0] == trainer.epoch:
                            # Ultralytics fires this once more after final_eval()
                            # re-validates best.pt, at the same epoch. Those are the
                            # scores of the weights that ship: kept as their own
                            # best/... series, not a second point on the last epoch.
                            tracker.log_metrics({f"best/{k}": v for k, v in m.items()},
                                                step=trainer.epoch)
                            return
                        _last_step[0] = trainer.epoch
                        # Validation metrics, plus the train losses and learning rates
                        # the curves are read against.
                        try:
                            m.update(trainer.label_loss_items(trainer.tloss, prefix="train"))
                        except Exception:
                            pass
                        m.update(getattr(trainer, "lr", None) or {})
                        tracker.log_metrics(m, step=trainer.epoch)
                    model.add_callback("on_fit_epoch_end", _mlflow_epoch)

            self._log(run_id, f"Starting YOLO training: {train_args}")
            model.train(**train_args)

            # Record peak VRAM + the actual batch used, to calibrate future VRAM estimates.
            peak_mb = None
            try:
                if torch.cuda.is_available():
                    peak_mb = round(torch.cuda.max_memory_allocated() / 1024**2, 1)
            except Exception:
                pass
            merged = dict(self._metrics.get(run_id, {}))
            if peak_mb:
                merged["peak_vram_mb"] = peak_mb
            if _cap.get("batch"):
                merged["actual_batch"] = int(_cap["batch"])
            self._set_metrics(run_id, merged)
            if peak_mb:
                self._log(run_id, f"Peak VRAM: {peak_mb:.0f} MB · batch {_cap.get('batch')}")

            # Normal finish
            if self._stop_flags[run_id].is_set():
                self._set_status(run_id, "stopped")
                self._log(run_id, "⏹ Training stopped by user")
            else:
                self._set_status(run_id, "done")
                self._log(run_id, "✅ Training complete!")
            logger.info(f"Training run {run_id} finished with status: {self._status[run_id]}")

        except _UserStop:
            self._set_status(run_id, "stopped")
            self._log(run_id, "⏹ Training stopped by user (batch-level interrupt)")
            logger.info(f"Training run {run_id} stopped by user")

        except Exception as e:
            self._set_status(run_id, "failed")
            self._log(run_id, f"❌ Training failed: {e}")
            logger.error(f"Training run {run_id} failed: {e}")

        finally:
            # After the status is final, so the UI already shows done/stopped/failed
            # while the weights upload. A stopped or failed run is closed too —
            # otherwise it sits as RUNNING in MLflow forever.
            if tracker.on:
                final = self._metrics.get(run_id, {}) or {}
                tracker.log_metrics(
                    {k: final[k] for k in ("peak_vram_mb", "actual_batch",
                                           "sec_per_epoch", "best_map50")
                     if final.get(k) is not None},
                    step=int(final.get("epoch") or 0))
                trainer_obj = getattr(model, "trainer", None) if model is not None else None
                tracker.log_artifacts(getattr(trainer_obj, "save_dir", None))
                tracker.end(self._status.get(run_id, "failed"))

    def _log(self, run_id: int, message: str):
        ts = datetime.utcnow().strftime("%H:%M:%S")
        line = f"[{ts}] {message}"
        self._logs[run_id].append(line)
        if self._sink:
            self._sink({"t": "log", "run_id": run_id, "line": line})
        logger.info(f"[run={run_id}] {message}")
