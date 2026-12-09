"""
Pi-Sight Unsupervised Anomaly Reference (.npz) Builder & Scorer.

Produces `.npz` files that are 100% compatible with `Yolo_vision_low_cost`'s
`core/anomaly_detector.py` (Pretrained ImageNet backbone + Mahalanobis distance):
  - Saved keys: `mean`, `cov_inv`, `backbone`, `threshold` (loaded with allow_pickle=False)
  - Optional crop ROI (x, y, width, height) is recorded in a sibling `.meta.json`
    so web-side testing can automatically apply the exact same crop.
"""
import json
import os
import re
import time
from datetime import datetime, timezone
from typing import Optional

import cv2
import numpy as np
from loguru import logger

from core.config import settings
from core.torch_env import cuda_usable as _cuda_usable, preserve_cuda_env as _preserve_cuda_env

BACKBONE_SIZES: dict[str, int] = {
    "efficientnet_b0": 224,
    "efficientnet_b1": 240,
    "efficientnet_b4": 380,
    "mobilenet_v3_small": 224,
    "mobilenet_v3_large": 224,
    "resnet18": 224,
    "resnet50": 224,
}

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def sanitize_npz_name(name: str) -> str:
    stem = os.path.basename((name or "").strip())
    if stem.lower().endswith(".npz"):
        stem = stem[:-4]
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._-") or "anomaly_reference"
    return f"{stem}.npz"


def apply_crop(img: np.ndarray, crop: Optional[dict]) -> np.ndarray:
    """Apply optional {x, y, w, h} crop, clamped safely to image bounds."""
    if not crop:
        return img
    try:
        x = int(crop.get("x", 0) or 0)
        y = int(crop.get("y", 0) or 0)
        w = int(crop.get("w", 0) or 0)
        h = int(crop.get("h", 0) or 0)
    except (TypeError, ValueError):
        return img
    if w <= 0 or h <= 0:
        return img
    H, W = img.shape[:2]
    x1 = max(0, min(x, W - 1))
    y1 = max(0, min(y, H - 1))
    x2 = max(x1 + 1, min(x + w, W))
    y2 = max(y1 + 1, min(y + h, H))
    return img[y1:y2, x1:x2]


def _configure_torch_cache() -> None:
    """Persist pretrained backbone weights under /app/data/models/pretrained/torch_cache."""
    import torch
    cache_dir = os.path.join(settings.models_dir, "pretrained", "torch_cache")
    os.makedirs(cache_dir, exist_ok=True)
    torch.hub.set_dir(cache_dir)


def _build_extractor(backbone: str, device: str):
    import torch
    import torch.nn as nn
    import torchvision.models as tv_models

    if backbone not in BACKBONE_SIZES:
        raise ValueError(f"Unsupported backbone '{backbone}'. Supported: {sorted(BACKBONE_SIZES)}")

    _configure_torch_cache()

    factories = {
        "efficientnet_b0": lambda: tv_models.efficientnet_b0(weights="IMAGENET1K_V1"),
        "efficientnet_b1": lambda: tv_models.efficientnet_b1(weights="IMAGENET1K_V1"),
        "efficientnet_b4": lambda: tv_models.efficientnet_b4(weights="IMAGENET1K_V1"),
        "mobilenet_v3_small": lambda: tv_models.mobilenet_v3_small(weights="IMAGENET1K_V1"),
        "mobilenet_v3_large": lambda: tv_models.mobilenet_v3_large(weights="IMAGENET1K_V1"),
        "resnet18": lambda: tv_models.resnet18(weights="IMAGENET1K_V1"),
        "resnet50": lambda: tv_models.resnet50(weights="IMAGENET1K_V1"),
    }
    base_model = factories[backbone]()

    class _Flatten(nn.Module):
        def forward(self, x):
            return x.flatten(start_dim=1)

    if hasattr(base_model, "features") and hasattr(base_model, "avgpool"):
        extractor = nn.Sequential(base_model.features, base_model.avgpool, _Flatten())
    elif hasattr(base_model, "fc") and hasattr(base_model, "layer4"):
        extractor = nn.Sequential(
            base_model.conv1, base_model.bn1, base_model.relu, base_model.maxpool,
            base_model.layer1, base_model.layer2, base_model.layer3, base_model.layer4,
            base_model.avgpool, _Flatten(),
        )
    else:
        extractor = nn.Sequential(*list(base_model.children())[:-1], _Flatten())

    extractor.to(device).eval()
    return extractor


def _preprocess_bgr(image: np.ndarray, size: int) -> np.ndarray:
    resized = cv2.resize(image, (size, size))
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    arr = rgb.astype(np.float32) / 255.0
    arr = (arr - _IMAGENET_MEAN) / _IMAGENET_STD
    return arr.transpose(2, 0, 1)


def _extract_batch(extractor, images_bgr: list[np.ndarray], size: int, device: str, batch_size: int = 16) -> np.ndarray:
    import torch

    vecs = []
    with torch.no_grad():
        for i in range(0, len(images_bgr), batch_size):
            batch_arrs = [_preprocess_bgr(im, size) for im in images_bgr[i:i + batch_size]]
            tensor = torch.from_numpy(np.stack(batch_arrs, axis=0)).to(device)
            feats = extractor(tensor).detach().cpu().numpy()
            if feats.ndim > 2:
                feats = feats.reshape(feats.shape[0], -1)
            norms = np.linalg.norm(feats, axis=1, keepdims=True)
            vecs.append(feats / (norms + 1e-8))
    return np.concatenate(vecs, axis=0)


def _mahalanobis_batch(vecs: np.ndarray, mean_vec: np.ndarray, cov_inv: np.ndarray) -> np.ndarray:
    diff = vecs - mean_vec
    d2 = np.einsum("ij,jk,ik->i", diff, cov_inv, diff)
    return np.sqrt(np.maximum(0.0, d2))


def meta_path_for(npz_path: str) -> str:
    return npz_path[:-4] + ".meta.json" if npz_path.lower().endswith(".npz") else npz_path + ".meta.json"


def read_ref_info(npz_path: str) -> dict:
    """Read summary metadata from a .npz file and its optional .meta.json sidecar."""
    st = os.stat(npz_path)
    info = {
        "filename": os.path.basename(npz_path),
        "size_kb": round(st.st_size / 1024, 1),
        "updated_at": datetime.fromtimestamp(st.st_mtime, tz=timezone.utc).isoformat(),
        "backbone": "efficientnet_b0",
        "input_size": 224,
        "feature_dim": 0,
        "threshold": 10.0,
        "n_samples": None,
        "train_min": None,
        "train_max": None,
        "crop": None,
    }
    try:
        with np.load(npz_path, allow_pickle=False) as data:
            if "backbone" in data:
                info["backbone"] = str(data["backbone"][0])
            if "threshold" in data:
                info["threshold"] = round(float(data["threshold"][0]), 4)
            if "mean" in data:
                info["feature_dim"] = int(data["mean"].shape[0])
            info["input_size"] = BACKBONE_SIZES.get(info["backbone"], 224)
    except Exception as exc:
        logger.warning(f"Could not read npz metadata from {npz_path}: {exc}")

    mp = meta_path_for(npz_path)
    if os.path.isfile(mp):
        try:
            with open(mp, encoding="utf-8") as f:
                extra = json.load(f)
            for k in ("n_samples", "train_min", "train_max", "crop", "source"):
                if k in extra:
                    info[k] = extra[k]
        except Exception:
            pass
    return info


def build_reference_blocking(
    image_paths: list[str],
    out_npz_path: str,
    backbone: str = "efficientnet_b0",
    threshold: Optional[float] = None,
    crop: Optional[dict] = None,
    test_items: Optional[list[tuple[str, str]]] = None,
    source_label: str = "all",
) -> dict:
    """Build a Pi-Sight compatible `.npz` reference distribution from good images."""
    t0 = time.time()
    size = BACKBONE_SIZES.get(backbone)
    if not size:
        raise ValueError(f"Unsupported backbone: {backbone}")

    good_imgs: list[np.ndarray] = []
    skipped = 0
    for p in image_paths:
        im = cv2.imread(p)
        if im is None:
            skipped += 1
            continue
        good_imgs.append(apply_crop(im, crop))

    if len(good_imgs) < 2:
        raise ValueError(f"Need at least 2 readable good images (got {len(good_imgs)}).")

    device = "cuda:0" if _cuda_usable() else "cpu"
    with _preserve_cuda_env():
        extractor = _build_extractor(backbone, device)
        mat = _extract_batch(extractor, good_imgs, size, device)

        mean_vec = mat.mean(axis=0)
        cov = np.cov(mat, rowvar=False)
        cov += np.eye(cov.shape[0]) * 1e-4
        try:
            cov_inv = np.linalg.inv(cov)
        except np.linalg.LinAlgError:
            cov_inv = np.linalg.pinv(cov)

        train_scores = _mahalanobis_batch(mat, mean_vec, cov_inv)
        train_min = round(float(train_scores.min()), 4)
        train_max = round(float(train_scores.max()), 4)
        rec_threshold = round(float(threshold), 4) if threshold is not None else round(train_max * 1.3, 2)

        os.makedirs(os.path.dirname(out_npz_path), exist_ok=True)
        np.savez_compressed(
            out_npz_path,
            mean=mean_vec,
            cov_inv=cov_inv,
            backbone=np.array([backbone]),
            threshold=np.array([rec_threshold]),
        )

        # Save sidecar metadata for UI
        meta = {
            "backbone": backbone,
            "input_size": size,
            "feature_dim": int(mat.shape[1]),
            "n_samples": len(good_imgs),
            "skipped": skipped,
            "train_min": train_min,
            "train_max": train_max,
            "threshold": rec_threshold,
            "crop": crop if (crop and int(crop.get("w", 0) or 0) > 0 and int(crop.get("h", 0) or 0) > 0) else None,
            "source": source_label,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        with open(meta_path_for(out_npz_path), "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

        # Optional: score split test images immediately (like --report)
        test_report = []
        if test_items:
            t_imgs, t_meta = [], []
            for label_gt, tp in test_items:
                im = cv2.imread(tp)
                if im is None:
                    continue
                t_imgs.append(apply_crop(im, crop))
                t_meta.append((label_gt, os.path.basename(tp)))
            if t_imgs:
                t_vecs = _extract_batch(extractor, t_imgs, size, device)
                t_scores = _mahalanobis_batch(t_vecs, mean_vec, cov_inv)
                for (label_gt, fn), sc in zip(t_meta, t_scores):
                    sc_f = round(float(sc), 2)
                    test_report.append({
                        "filename": fn,
                        "group": label_gt,
                        "score": sc_f,
                        "is_anomaly": bool(sc_f > rec_threshold),
                    })

    elapsed = round(time.time() - t0, 2)
    info = read_ref_info(out_npz_path)
    info.update({
        "skipped": skipped,
        "device": device,
        "elapsed_sec": elapsed,
        "test_report": test_report,
    })
    logger.info(
        f"Built Pi-Sight .npz reference {os.path.basename(out_npz_path)} "
        f"({len(good_imgs)} imgs, {backbone}, train={train_min:.2f}..{train_max:.2f}, "
        f"thr={rec_threshold:.2f}, {elapsed}s on {device})"
    )
    return info


def update_ref_threshold(npz_path: str, new_threshold: float) -> dict:
    """Rewrite only the recorded threshold inside an existing .npz reference file."""
    with np.load(npz_path, allow_pickle=False) as data:
        mean_vec = data["mean"].copy()
        cov_inv = data["cov_inv"].copy()
        backbone = str(data["backbone"][0]) if "backbone" in data else "efficientnet_b0"

    thr = round(float(new_threshold), 4)
    np.savez_compressed(
        npz_path,
        mean=mean_vec,
        cov_inv=cov_inv,
        backbone=np.array([backbone]),
        threshold=np.array([thr]),
    )
    mp = meta_path_for(npz_path)
    if os.path.isfile(mp):
        try:
            with open(mp, encoding="utf-8") as f:
                meta = json.load(f)
            meta["threshold"] = thr
            with open(mp, "w", encoding="utf-8") as f:
                json.dump(meta, f, indent=2)
        except Exception:
            pass
    return read_ref_info(npz_path)


def score_images_blocking(
    npz_path: str,
    files: list[tuple[str, bytes]],
    threshold_override: Optional[float] = None,
    use_saved_crop: bool = True,
) -> dict:
    """Score one or more uploaded images against a saved .npz reference."""
    with np.load(npz_path, allow_pickle=False) as data:
        mean_vec = data["mean"].copy()
        cov_inv = data["cov_inv"].copy()
        backbone = str(data["backbone"][0]) if "backbone" in data else "efficientnet_b0"
        rec_thr = float(data["threshold"][0]) if "threshold" in data else 10.0

    thr = float(threshold_override) if threshold_override is not None else rec_thr
    size = BACKBONE_SIZES.get(backbone, 224)
    info = read_ref_info(npz_path)
    crop = info.get("crop") if use_saved_crop else None

    decoded, names, dims = [], [], []
    errors = []
    for fname, raw in files:
        nparr = np.frombuffer(raw, np.uint8)
        im = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if im is None:
            errors.append({"filename": fname, "error": "Could not decode image"})
            continue
        im_c = apply_crop(im, crop)
        decoded.append(im_c)
        names.append(fname)
        dims.append((im_c.shape[1], im_c.shape[0]))

    results = []
    device = "cuda:0" if _cuda_usable() else "cpu"
    if decoded:
        with _preserve_cuda_env():
            t0 = time.time()
            extractor = _build_extractor(backbone, device)
            vecs = _extract_batch(extractor, decoded, size, device)
            scores = _mahalanobis_batch(vecs, mean_vec, cov_inv)
            avg_ms = round(((time.time() - t0) / len(decoded)) * 1000, 1)
        for fname, (w, h), sc in zip(names, dims, scores):
            sc_f = round(float(sc), 2)
            results.append({
                "filename": fname,
                "width": w,
                "height": h,
                "score": sc_f,
                "threshold": round(thr, 4),
                "is_anomaly": bool(sc_f > thr),
                "ms": avg_ms,
            })

    return {
        "filename": os.path.basename(npz_path),
        "backbone": backbone,
        "input_size": size,
        "threshold": round(thr, 4),
        "crop_applied": crop,
        "results": results,
        "errors": errors,
    }
