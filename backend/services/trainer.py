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


class _UserStop(Exception):
    """Raised inside a YOLO callback to abort training immediately at a batch boundary."""
    pass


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

    # ── Public interface ──────────────────────────────────────────────────────

    async def run_training(self, run_id: int, config: dict, dataset_yaml: str, output_dir: str):
        """Start training asynchronously (runs in thread pool)."""
        self._status[run_id]     = "running"
        self._metrics[run_id]    = {}
        self._stop_flags[run_id] = threading.Event()

        loop = asyncio.get_event_loop()
        await loop.run_in_executor(
            None,
            self._train_blocking,
            run_id, config, dataset_yaml, output_dir,
        )

    def stop(self, run_id: int):
        if run_id in self._stop_flags:
            self._stop_flags[run_id].set()

    def get_metrics(self, run_id: int) -> dict:
        return self._metrics.get(run_id, {})

    def get_status(self, run_id: int) -> str:
        return self._status.get(run_id, "unknown")

    def get_recent_logs(self, run_id: int, n: int = 20) -> list:
        return list(self._logs[run_id])[-n:]

    # ── Blocking training thread ──────────────────────────────────────────────

    def _train_blocking(self, run_id: int, config: dict, dataset_yaml: str, output_dir: str):
        import torch
        try:
            from ultralytics import YOLO

            model_variant = config.get("model_variant", "yolov8s")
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

            # ── Single per-epoch callback: metrics + ETA ──────────────────────
            _epoch_times: list = []
            _train_start = _time.time()

            def on_train_epoch_end(trainer):
                _epoch_times.append(_time.time())
                epoch   = trainer.epoch + 1
                total   = config.get("epochs", 100)
                metrics = trainer.metrics or {}

                # ETA calculation (needs ≥2 completed epochs)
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

                self._metrics[run_id] = {
                    "epoch":     epoch,
                    "epochs":    total,
                    "map50":     round(metrics.get("metrics/mAP50(B)", 0), 4),
                    "map50_95":  round(metrics.get("metrics/mAP50-95(B)", 0), 4),
                    "precision": round(metrics.get("metrics/precision(B)", 0), 4),
                    "recall":    round(metrics.get("metrics/recall(B)", 0), 4),
                    "box_loss":  round(float(trainer.loss_items[0]) if trainer.loss_items is not None else 0, 4),
                    "cls_loss":  round(float(trainer.loss_items[1]) if trainer.loss_items is not None and len(trainer.loss_items) > 1 else 0, 4),
                    "dfl_loss":  round(float(trainer.loss_items[2]) if trainer.loss_items is not None and len(trainer.loss_items) > 2 else 0, 4),
                    "eta":       eta_str,
                    "elapsed":   elapsed_str,
                }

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

            # ── Resolve device ────────────────────────────────────────────────
            raw_device = config.get("device", "auto")
            if raw_device == "auto":
                raw_device = "0" if torch.cuda.is_available() else "cpu"
            self._log(run_id, f"Using device: {raw_device}")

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
                name          = "weights",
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
                mosaic        = config.get("mosaic", 1.0),
                mixup         = config.get("mixup", 0.0),
                copy_paste    = config.get("copy_paste", 0.0),
                fliplr        = config.get("fliplr", 0.5),
                flipud        = config.get("flipud", 0.0),
                hsv_h         = config.get("hsv_h", 0.015),
                hsv_s         = config.get("hsv_s", 0.7),
                hsv_v         = config.get("hsv_v", 0.4),
            )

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

            self._log(run_id, f"Starting YOLO training: {train_args}")
            model.train(**train_args)

            # Normal finish
            if self._stop_flags[run_id].is_set():
                self._status[run_id] = "stopped"
                self._log(run_id, "⏹ Training stopped by user")
            else:
                self._status[run_id] = "done"
                self._log(run_id, "✅ Training complete!")
            logger.info(f"Training run {run_id} finished with status: {self._status[run_id]}")

        except _UserStop:
            self._status[run_id] = "stopped"
            self._log(run_id, "⏹ Training stopped by user (batch-level interrupt)")
            logger.info(f"Training run {run_id} stopped by user")

        except Exception as e:
            self._status[run_id] = "failed"
            self._log(run_id, f"❌ Training failed: {e}")
            logger.error(f"Training run {run_id} failed: {e}")

    def _log(self, run_id: int, message: str):
        ts = datetime.utcnow().strftime("%H:%M:%S")
        self._logs[run_id].append(f"[{ts}] {message}")
        logger.info(f"[run={run_id}] {message}")
