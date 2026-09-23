"""
Anomaly Detection Training Service
Patch-based autoencoder with EfficientNet/MobileNet encoder + ConvTranspose decoder.
Trains on random patches from "normal" images.
Inference uses sliding-window to produce a full-resolution anomaly heatmap.
"""
import asyncio
import json
import os
import random as _random
import threading
import time as _time
from collections import defaultdict, deque
from datetime import datetime
from typing import Dict

import numpy as np
from loguru import logger


_BACKBONE_OUT_CHANNELS = {
    "mobilenet_v3_small": 576,
    "mobilenet_v3_large": 960,
    "efficientnet_b0":    1280,
    "efficientnet_b2":    1408,
}


def _build_encoder(backbone: str, freeze: bool):
    from torchvision import models

    if backbone == "mobilenet_v3_small":
        m = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)
        enc = m.features
    elif backbone == "mobilenet_v3_large":
        m = models.mobilenet_v3_large(weights=models.MobileNet_V3_Large_Weights.DEFAULT)
        enc = m.features
    elif backbone == "efficientnet_b0":
        m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
        enc = m.features
    elif backbone == "efficientnet_b2":
        m = models.efficientnet_b2(weights=models.EfficientNet_B2_Weights.DEFAULT)
        enc = m.features
    else:
        raise ValueError(f"Unsupported backbone: {backbone}")

    if freeze:
        for p in enc.parameters():
            p.requires_grad = False

    return enc, _BACKBONE_OUT_CHANNELS[backbone]


def _build_decoder(in_ch: int):
    import torch.nn as nn
    return nn.Sequential(
        nn.ConvTranspose2d(in_ch, 256, 4, 2, 1), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
        nn.ConvTranspose2d(256,   128, 4, 2, 1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
        nn.ConvTranspose2d(128,    64, 4, 2, 1), nn.BatchNorm2d(64),  nn.ReLU(inplace=True),
        nn.ConvTranspose2d(64,     32, 4, 2, 1), nn.BatchNorm2d(32),  nn.ReLU(inplace=True),
        nn.ConvTranspose2d(32,      3, 4, 2, 1),
        nn.Sigmoid(),
    )


def build_model(backbone: str, patch_size: int, freeze_encoder: bool = True):
    """Build anomaly autoencoder. patch_size is the spatial input resolution."""
    import torch.nn as nn
    import torch.nn.functional as F
    import cv2

    encoder, out_ch = _build_encoder(backbone, freeze_encoder)
    decoder = _build_decoder(out_ch)

    class AnomalyAutoEncoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = encoder
            self.decoder = decoder

        def forward(self, x):
            feat = self.encoder(x)
            recon = self.decoder(feat)
            if recon.shape[-2:] != x.shape[-2:]:
                recon = F.interpolate(recon, size=x.shape[-2:], mode="bilinear", align_corners=False)
            return recon

        def anomaly_map(self, x):
            """Single patch tensor → (heatmap_ndarray, mean_score)."""
            import torch
            self.eval()
            with torch.no_grad():
                recon = self.forward(x)
            err = ((x - recon) ** 2).mean(dim=1).squeeze(0).cpu().numpy()
            blurred = cv2.GaussianBlur(err.astype(np.float32), (15, 15), 0)
            return blurred, float(blurred.mean())

        def anomaly_map_sliding(self, pil_img, patch_size: int, stride: int, tf, device):
            """Sliding-window inference → full-resolution anomaly heatmap (numpy H×W)."""
            import torch
            W, H = pil_img.size
            score_map = np.zeros((H, W), dtype=np.float32)
            count_map = np.zeros((H, W), dtype=np.float32)

            # Build grid of top-left corners, always cover full image
            ys = list(range(0, max(1, H - patch_size + 1), stride))
            xs = list(range(0, max(1, W - patch_size + 1), stride))
            if not ys or ys[-1] + patch_size < H:
                ys.append(max(0, H - patch_size))
            if not xs or xs[-1] + patch_size < W:
                xs.append(max(0, W - patch_size))

            self.eval()
            with torch.no_grad():
                for y in ys:
                    for x in xs:
                        patch = pil_img.crop((x, y, x + patch_size, y + patch_size))
                        if patch.size != (patch_size, patch_size):
                            patch = patch.resize((patch_size, patch_size))
                        t = tf(patch).unsqueeze(0).to(device)
                        recon = self.forward(t)
                        err = ((t - recon) ** 2).mean(dim=1).squeeze(0).cpu().numpy()
                        ey = min(patch_size, H - y)
                        ex = min(patch_size, W - x)
                        score_map[y:y + ey, x:x + ex] += err[:ey, :ex]
                        count_map[y:y + ey, x:x + ex] += 1

            result = score_map / np.maximum(count_map, 1)
            return cv2.GaussianBlur(result, (15, 15), 0)

    return AnomalyAutoEncoder()


class AnomalyTrainingManager:
    def __init__(self):
        self._metrics:    Dict[int, dict]           = {}
        self._logs:       Dict[int, deque]           = defaultdict(lambda: deque(maxlen=200))
        self._status:     Dict[int, str]             = {}
        self._stop_flags: Dict[int, threading.Event] = {}

    async def run_training(self, run_id: int, config: dict, image_dir: str, output_dir: str):
        self._status[run_id]     = "running"
        self._metrics[run_id]    = {}
        self._stop_flags[run_id] = threading.Event()

        loop = asyncio.get_event_loop()
        await loop.run_in_executor(
            None,
            self._train_blocking,
            run_id, config, image_dir, output_dir,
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

    def _train_blocking(self, run_id: int, config: dict, image_dir: str, output_dir: str):
        try:
            import torch
            import torch.nn as nn
            from torch.utils.data import Dataset, DataLoader
            from torchvision import transforms
            from PIL import Image

            backbone         = config.get("backbone", "mobilenet_v3_small")
            patch_size       = int(config.get("imgsz", 256))          # patch spatial size
            patches_per_img  = int(config.get("patches_per_image", 6))
            stride_ratio     = float(config.get("patch_stride_ratio", 0.5))
            epochs           = int(config.get("epochs", 100))
            batch_size       = int(config.get("batch_size", 16))
            lr               = float(config.get("lr", 0.001))
            freeze_enc       = bool(config.get("freeze_encoder", True))
            percentile       = float(config.get("threshold_percentile", 95.0))

            # Device
            raw_device = config.get("device", "auto")
            if raw_device == "auto":
                raw_device = "cuda" if torch.cuda.is_available() else "cpu"
            device = torch.device(raw_device)

            use_amp = bool(config.get("use_amp", True)) and device.type == "cuda"
            scaler  = torch.cuda.amp.GradScaler(enabled=use_amp)

            self._log(run_id, (
                f"Device: {device} | Backbone: {backbone} | "
                f"patch_size: {patch_size} | patches/img: {patches_per_img} | "
                f"AMP: {use_amp} | Epochs: {epochs}"
            ))
            if device.type == "cpu":
                self._log(run_id, "⚠ Running on CPU — training will be slow. Use a GPU for best speed.")

            # Use all CPU threads
            torch.set_num_threads(os.cpu_count() or 4)

            # Build model
            self._log(run_id, f"Building AnomalyAutoEncoder (freeze_encoder={freeze_enc})...")
            model = build_model(backbone, patch_size, freeze_enc).to(device)
            trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
            self._log(run_id, f"Trainable parameters: {trainable:,}")

            # Collect and cache PIL images
            IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}
            img_paths = sorted(
                os.path.join(image_dir, f) for f in os.listdir(image_dir)
                if os.path.splitext(f)[1].lower() in IMG_EXTS
            )
            if not img_paths:
                raise RuntimeError(f"No images found in {image_dir}")

            self._log(run_id, f"Caching {len(img_paths)} images in RAM...")
            pil_images = []
            for p in img_paths:
                try:
                    img = Image.open(p).convert("RGB")
                    img.load()
                    pil_images.append(img)
                except Exception as e:
                    logger.warning(f"Skipping {p}: {e}")
            self._log(run_id, f"Cached {len(pil_images)} images. Patch size: {patch_size}×{patch_size}")

            # Transforms (patches already at patch_size — no Resize needed)
            aug_enabled    = bool(config.get("aug_enabled",    True))
            aug_hflip      = float(config.get("aug_hflip",      0.5))
            aug_vflip      = float(config.get("aug_vflip",      0.0))
            aug_rotation   = float(config.get("aug_rotation",   10.0))
            aug_brightness = float(config.get("aug_brightness", 0.2))
            aug_contrast   = float(config.get("aug_contrast",   0.2))
            aug_saturation = float(config.get("aug_saturation", 0.2))

            tf_eval = transforms.ToTensor()

            if aug_enabled:
                aug_ops = []
                if aug_hflip > 0:
                    aug_ops.append(transforms.RandomHorizontalFlip(p=aug_hflip))
                if aug_vflip > 0:
                    aug_ops.append(transforms.RandomVerticalFlip(p=aug_vflip))
                if aug_rotation > 0:
                    aug_ops.append(transforms.RandomRotation(degrees=aug_rotation))
                if aug_brightness > 0 or aug_contrast > 0 or aug_saturation > 0:
                    aug_ops.append(transforms.ColorJitter(
                        brightness=aug_brightness,
                        contrast=aug_contrast,
                        saturation=aug_saturation,
                    ))
                aug_ops.append(transforms.ToTensor())
                tf_train = transforms.Compose(aug_ops) if aug_ops else tf_eval
                self._log(run_id, f"Augmentation ON (hflip={aug_hflip} rot={aug_rotation}°)")
            else:
                tf_train = tf_eval
                self._log(run_id, "Augmentation OFF")

            # ── Patch dataset: random crops from cached PIL images ────────────
            class _PatchDataset(Dataset):
                def __init__(self, images, ps, ppi, tf):
                    self._images = images
                    self._ps     = ps
                    self._ppi    = ppi
                    self._tf     = tf
                    # virtual len = images × patches_per_image
                    self._len    = len(images) * ppi

                def __len__(self):
                    return self._len

                def __getitem__(self, idx):
                    img = self._images[idx % len(self._images)]
                    W, H = img.size
                    ps = self._ps
                    x = _random.randint(0, max(0, W - ps))
                    y = _random.randint(0, max(0, H - ps))
                    patch = img.crop((x, y, x + ps, y + ps))
                    if patch.size != (ps, ps):
                        patch = patch.resize((ps, ps))
                    return self._tf(patch)

            dataset = _PatchDataset(pil_images, patch_size, patches_per_img, tf_train)
            loader  = DataLoader(
                dataset, batch_size=batch_size, shuffle=True,
                num_workers=0, pin_memory=(device.type == "cuda"),
            )
            total_patches = len(dataset)
            self._log(run_id, f"Dataset: {total_patches} patches/epoch ({len(pil_images)} imgs × {patches_per_img})")

            optimizer = torch.optim.Adam(
                [p for p in model.parameters() if p.requires_grad], lr=lr
            )
            criterion = nn.MSELoss()

            os.makedirs(output_dir, exist_ok=True)
            best_model_path = os.path.join(output_dir, "best_model.pt")
            best_loss   = float("inf")
            train_start = _time.time()
            epoch_times = []
            loss_history = []

            for epoch in range(1, epochs + 1):
                if self._stop_flags[run_id].is_set():
                    self._log(run_id, "Stop requested — halting.")
                    break

                model.train()
                total_loss = 0.0
                for batch in loader:
                    if self._stop_flags[run_id].is_set():
                        break
                    x = batch.to(device)
                    optimizer.zero_grad(set_to_none=True)
                    with torch.cuda.amp.autocast(enabled=use_amp):
                        loss = criterion(model(x), x)
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                    total_loss += loss.item()

                epoch_loss = total_loss / max(len(loader), 1)
                epoch_times.append(_time.time())
                loss_history.append(epoch_loss)

                if len(epoch_times) >= 2:
                    avg_s   = (epoch_times[-1] - epoch_times[0]) / (len(epoch_times) - 1)
                    eta_s   = int(avg_s * max(epochs - epoch, 0))
                    h, r    = divmod(eta_s, 3600)
                    m2, s   = divmod(r, 60)
                    eta_str = f"{h}h {m2:02d}m {s:02d}s" if h else f"{m2}m {s:02d}s"
                else:
                    eta_str = "calculating..."

                elapsed     = int(_time.time() - train_start)
                eh, er      = divmod(elapsed, 3600)
                em, es      = divmod(er, 60)
                elapsed_str = f"{eh}h {em:02d}m {es:02d}s" if eh else f"{em}m {es:02d}s"

                self._metrics[run_id] = {
                    "epoch":     epoch,
                    "epochs":    epochs,
                    "loss":      round(epoch_loss, 6),
                    "best_loss": round(min(best_loss, epoch_loss), 6),
                    "eta":       eta_str,
                    "elapsed":   elapsed_str,
                }
                self._log(run_id, f"Epoch {epoch}/{epochs} — loss={epoch_loss:.6f}  ETA={eta_str}")

                if epoch_loss < best_loss:
                    best_loss = epoch_loss
                    torch.save(model.state_dict(), best_model_path)
                    self._log(run_id, f"  ✅ New best loss={best_loss:.6f} — model saved")

            if self._stop_flags[run_id].is_set():
                self._status[run_id] = "stopped"
                self._log(run_id, "⏹ Training stopped by user")
            else:
                self._log(run_id, "Computing anomaly threshold (patch sampling)...")
                model.load_state_dict(torch.load(best_model_path, map_location=device))
                threshold = self._compute_threshold_patches(
                    model, pil_images, patch_size, tf_eval, device, percentile
                )
                thr_path = os.path.join(output_dir, "threshold.json")
                with open(thr_path, "w") as f:
                    json.dump({
                        "threshold":    threshold,
                        "percentile":   percentile,
                        "patch_size":   patch_size,
                        "stride_ratio": stride_ratio,
                    }, f)
                self._metrics[run_id]["threshold"] = threshold
                self._log(run_id, f"Threshold ({percentile}th pct) = {threshold:.6f}")

                self._save_loss_curve(loss_history, output_dir)
                stride = max(1, int(patch_size * stride_ratio))
                self._save_sample_heatmaps_sliding(
                    model, pil_images, patch_size, stride, tf_eval, device, output_dir, threshold
                )

                self._status[run_id] = "done"
                self._log(run_id, f"✅ Training complete! Best loss={best_loss:.6f}")

        except Exception as e:
            self._status[run_id] = "failed"
            self._log(run_id, f"❌ Training failed: {e}")
            logger.exception(f"Anomaly training run {run_id} failed")

    # ── Helpers ──────────────────────────────────────────────────────────────

    def _compute_threshold_patches(
        self, model, pil_images, patch_size, tf, device, percentile
    ) -> float:
        """Sample random patches from each training image to compute threshold."""
        import torch
        scores = []
        model.eval()
        samples_per_image = max(4, 20 // max(len(pil_images), 1))
        with torch.no_grad():
            for img in pil_images:
                W, H = img.size
                for _ in range(samples_per_image):
                    x = _random.randint(0, max(0, W - patch_size))
                    y = _random.randint(0, max(0, H - patch_size))
                    patch = img.crop((x, y, x + patch_size, y + patch_size))
                    if patch.size != (patch_size, patch_size):
                        patch = patch.resize((patch_size, patch_size))
                    t = tf(patch).unsqueeze(0).to(device)
                    _, score = model.anomaly_map(t)
                    scores.append(score)
        return float(np.percentile(scores, percentile)) if scores else 0.0

    def _save_loss_curve(self, loss_history: list, output_dir: str):
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            plt.figure(figsize=(8, 4))
            plt.plot(range(1, len(loss_history) + 1), loss_history, "b-", linewidth=1.5)
            plt.xlabel("Epoch")
            plt.ylabel("MSE Loss")
            plt.title("Anomaly Autoencoder — Training Loss")
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, "loss_curve.png"), dpi=100)
            plt.close()
        except Exception as e:
            logger.warning(f"Could not save loss curve: {e}")

    def _save_sample_heatmaps_sliding(
        self, model, pil_images, patch_size, stride, tf, device, output_dir, threshold, n=5
    ):
        import cv2
        hmap_dir = os.path.join(output_dir, "sample_heatmaps")
        os.makedirs(hmap_dir, exist_ok=True)

        for idx in range(min(n, len(pil_images))):
            try:
                img      = pil_images[idx]
                score_map = model.anomaly_map_sliding(img, patch_size, stride, tf, device)

                h_min, h_max = score_map.min(), score_map.max()
                if h_max > h_min:
                    norm = ((score_map - h_min) / (h_max - h_min) * 255).astype(np.uint8)
                else:
                    norm = np.zeros_like(score_map, dtype=np.uint8)

                hmap_color = cv2.applyColorMap(norm, cv2.COLORMAP_JET)
                img_bgr    = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
                if hmap_color.shape[:2] != img_bgr.shape[:2]:
                    hmap_color = cv2.resize(hmap_color, (img_bgr.shape[1], img_bgr.shape[0]))

                overlay     = cv2.addWeighted(img_bgr, 0.6, hmap_color, 0.4, 0)
                mean_score  = float(score_map.mean())
                verdict     = "ANOMALY" if mean_score > threshold else "NORMAL"
                color       = (0, 0, 255) if verdict == "ANOMALY" else (0, 200, 0)
                cv2.putText(overlay, f"{verdict} ({mean_score:.4f})", (10, 25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

                cv2.imwrite(os.path.join(hmap_dir, f"sample_{idx:03d}_heatmap.jpg"), overlay)
            except Exception as e:
                logger.warning(f"Could not save heatmap idx={idx}: {e}")

    def _log(self, run_id: int, message: str):
        ts = datetime.utcnow().strftime("%H:%M:%S")
        entry = f"[{ts}] {message}"
        self._logs[run_id].append(entry)
        logger.info(f"[anomaly={run_id}] {message}")
