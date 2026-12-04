"""
PaddleOCR rec config templating.

The reference workflow hand-edits a yml per product. That is the single biggest source
of silent failure in it, because three values are duplicated in places that must agree
and nothing checks that they do:

  1. max_text_length  — Global AND Architecture.Head.head_list[*].NRTRHead
  2. the rec height   — Train.sampler.scales, Eval RecResizeImg.image_shape,
                        Train RecConAug.image_shape (v5 configs only), and the
                        rec_image_shape recorded in the ONNX sidecar at export
  3. dict + charset   — Global.character_dict_path must be the dict the crops were
                        validated against, or unseen characters are dropped in silence

Get (2) wrong and the model trains happily to a good accuracy, then reads garbage
through ONNX. So every one of these is derived from ONE source here.

The upstream v5 ymls express (1) with a YAML anchor (`&max_text_length` / `*...`), but
safe_load + safe_dump expands anchors — after a round trip they are independent
literals. Patching both sites explicitly is therefore mandatory, not belt-and-braces.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml
from loguru import logger

from core import paddle_env


def _as_posix(p: str | Path) -> str:
    """Absolute, forward-slashed. Paddle's config loader is happier with these on
    Windows, and it is what the reference ymls use (D:/Pi_cam_project/...)."""
    return Path(p).resolve().as_posix()


def _find_transform(transforms: List[Any], key: str) -> Optional[Dict[str, Any]]:
    """Locate a named transform in a PaddleOCR transform list.

    The list is a sequence of single-key dicts ([{DecodeImage: {...}}, {RecAug: None}]),
    and both its order and its contents differ between the v4 and v5 families — so look
    the entry up by name rather than by index.
    """
    for t in transforms or []:
        if isinstance(t, dict) and key in t:
            return t
    return None


def _patch_nrtr_head(arch: Dict[str, Any], max_len: int) -> bool:
    """Mirror max_text_length into NRTRHead, found by key rather than by index."""
    head = (arch or {}).get("Head") or {}
    for entry in head.get("head_list") or []:
        if isinstance(entry, dict) and "NRTRHead" in entry:
            nrtr = entry["NRTRHead"] or {}
            nrtr["max_text_length"] = max_len
            entry["NRTRHead"] = nrtr
            return True
    return False


def build_config(
    *,
    lang: str,
    dataset_dir: str,
    output_dir: str,
    dict_path: str,
    epochs: int,
    batch_size: int,
    rec_height: int,
    rec_width: int,
    max_text_length: int,
    learning_rate: float,
    pretrained_model: str,
    use_gpu: bool = True,
    train_samples: int = 0,
    warmup_epoch: int = 0,          # 0 → keep the base yml's value (clamped to the run)
    augment: bool = True,           # RecAug / RecConAug
    regularizer_factor: float = 0.0,  # 0 → keep the base yml's L2 factor
    eval_interval: int = 0,         # 0 → derive from the dataset size
) -> str:
    """Render a run-specific yml. Returns the path it was written to.

    The yml is written into the run's own output dir, so a run is fully reproducible and
    export re-reads the exact config that trained it (the reference instead re-greps
    save_model_dir out of a shared file, which breaks the moment two runs differ).
    """
    base_yml = paddle_env.base_yml_path(lang)
    with open(base_yml, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    ocr_dir = Path(dataset_dir) / "ocr"
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Both of the following must scale with the dataset, and the stock values do not.
    # On a few hundred crops (bs 4 → a handful of iters per epoch):
    #   print_batch_step 10  → the "epoch: [n/m] ... loss:" line never prints, so there
    #                          is no progress and no live metric at all.
    #   eval_batch_step 200  → eval runs once at step 0 and never again, so `acc` never
    #                          improves on its initial 0 and paddle never writes
    #                          best_accuracy.pdparams — which export then cannot find.
    iters_per_epoch = max(1, -(-int(train_samples) // max(1, int(batch_size)))) \
        if train_samples else 100
    print_step = max(1, min(10, iters_per_epoch))
    eval_step = int(eval_interval) if eval_interval > 0 \
        else max(1, min(200, iters_per_epoch))          # at least once per epoch

    # ── Global ───────────────────────────────────────────────────────────────
    g = cfg.setdefault("Global", {})
    g["use_gpu"] = bool(use_gpu)
    g["epoch_num"] = int(epochs)
    g["save_model_dir"] = _as_posix(out)
    g["save_epoch_step"] = max(1, int(epochs) // 4)
    g["eval_batch_step"] = [0, int(eval_step)]
    g["print_batch_step"] = int(print_step)
    g["cal_metric_during_train"] = True
    g["character_dict_path"] = _as_posix(dict_path)
    g["max_text_length"] = int(max_text_length)
    g["use_space_char"] = True
    g["save_res_path"] = _as_posix(out / "predicts.txt")
    g["pretrained_model"] = _as_posix(pretrained_model) if pretrained_model else None
    g["checkpoints"] = None
    # Single-process, single-GPU. distributed=true makes paddle expect a launcher we
    # never invoke.
    g["distributed"] = False

    # ── Optimizer ────────────────────────────────────────────────────────────
    opt = cfg.setdefault("Optimizer", {})
    lr = opt.setdefault("lr", {})
    lr["learning_rate"] = float(learning_rate)
    # Warmup that outlasts the run means the LR never reaches its target.
    # An explicit request is honoured up to the run length; only the inherited default is
    # trimmed to a quarter of the run (the base ymls assume far longer schedules).
    if warmup_epoch > 0:
        lr["warmup_epoch"] = min(int(warmup_epoch), max(1, int(epochs) - 1))
    else:
        base = int(lr.get("warmup_epoch", 5) or 5)
        lr["warmup_epoch"] = min(base, max(1, int(epochs) // 4))

    if regularizer_factor > 0:
        opt.setdefault("regularizer", {})["factor"] = float(regularizer_factor)

    # ── max_text_length mirror (landmine 1) ──────────────────────────────────
    if not _patch_nrtr_head(cfg.get("Architecture", {}), int(max_text_length)):
        logger.warning(f"No NRTRHead in {base_yml.name} — max_text_length not mirrored")

    # ── Data ─────────────────────────────────────────────────────────────────
    for section, split in (("Train", "rec_train.txt"), ("Eval", "rec_val.txt")):
        ds = cfg.setdefault(section, {}).setdefault("dataset", {})
        ds["data_dir"] = _as_posix(ocr_dir)
        ds["label_file_list"] = [_as_posix(ocr_dir / split)]

    # ── The rec-height triple (landmine 2) ───────────────────────────────────
    h, w = int(rec_height), int(rec_width)

    sampler = cfg.setdefault("Train", {}).setdefault("sampler", {})
    # MultiScaleSampler varies WIDTH at a fixed height: the model must see one height
    # only, because that is the one ONNX will be fed at inference.
    sampler["scales"] = [[w, h], [max(64, int(w * 0.8)) // 8 * 8, h],
                         [max(64, int(w * 0.66)) // 8 * 8, h]]
    sampler["first_bs"] = int(batch_size)
    sampler["divided_factor"] = [8, 16]

    eval_tfms = cfg.setdefault("Eval", {}).setdefault("dataset", {}).get("transforms", [])
    resize = _find_transform(eval_tfms, "RecResizeImg")
    if resize is not None:
        resize["RecResizeImg"] = {**(resize["RecResizeImg"] or {}), "image_shape": [3, h, w]}
    else:
        logger.warning("No RecResizeImg in Eval transforms — eval height may not match training")

    # v5 configs add RecConAug, which carries its own copy of the shape and the text
    # length. Left stale, it concatenates samples at the wrong scale.
    train_tfms = cfg.setdefault("Train", {}).setdefault("dataset", {}).get("transforms", [])
    conaug = _find_transform(train_tfms, "RecConAug")
    if conaug is not None:
        conaug["RecConAug"] = {
            **(conaug["RecConAug"] or {}),
            "image_shape": [h, w, 3],           # note: [h, w, c] here, unlike RecResizeImg
            "max_text_length": int(max_text_length),
        }
    if "d2s_train_image_shape" in g:
        g["d2s_train_image_shape"] = [3, h, w]

    # ── Augmentation ─────────────────────────────────────────────────────────
    # RecAug distorts/warps each crop; RecConAug splices two samples together. Both help
    # on a large corpus. On a small, very uniform set (one part, one camera, one pose)
    # they can wash out the exact glyphs you are trying to memorise — so make them
    # switchable rather than always-on.
    if not augment:
        keep = [t for t in train_tfms
                if not (isinstance(t, dict) and ("RecAug" in t or "RecConAug" in t))]
        cfg["Train"]["dataset"]["transforms"] = keep

    # ── Loaders ──────────────────────────────────────────────────────────────
    for section in ("Train", "Eval"):
        loader = cfg.setdefault(section, {}).setdefault("loader", {})
        loader["batch_size_per_card"] = int(batch_size)
        # drop_last would discard the only batch of a small dataset — i.e. train on
        # nothing, and report success.
        loader["drop_last"] = False
        # num_workers 0 keeps the process tree flat, so terminate() on Stop actually
        # kills everything instead of orphaning dataloader children.
        loader["num_workers"] = 0
    cfg["Eval"]["loader"]["shuffle"] = False

    cfg_path = out / "config.yml"
    with open(cfg_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True, default_flow_style=False)
    logger.info(f"OCR config written: {cfg_path} (h={h} w={w} bs={batch_size} ep={epochs} "
                f"iters/epoch={iters_per_epoch} print_step={print_step} eval_step={eval_step})")
    return str(cfg_path)


def build_det_config(
    *,
    dataset_dir: str,
    output_dir: str,
    epochs: int,
    batch_size: int,
    image_size: int,
    learning_rate: float,
    pretrained_model: str,
    use_gpu: bool = True,
    warmup_epoch: int = 0,
    train_samples: int = 0,
    eval_interval: int = 0,
) -> str:
    """Render a run-specific TEXT DETECTION yml. Returns the path it was written to.

    Detection is far simpler to template than recognition — no charset, no NRTRHead
    mirror, no height triple. It reads det_train.txt / det_val.txt (the Label.txt split)
    and trains a DBNet. The one coupling that matters: the two MakeBorderMap /
    MakeShrinkMap transforms carry `total_epoch`, and if it disagrees with epoch_num their
    curriculum schedule is wrong — so patch all three together.
    """
    # A zero here would be written straight into the yml and the run would train for hours
    # learning nothing, with a loss curve that looks merely flat. Callers already substitute
    # a default; this is the backstop for the ones that do not.
    if not learning_rate or learning_rate <= 0:
        learning_rate = 0.0001

    base_yml = paddle_env.det_base_yml_path()
    with open(base_yml, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    ocr_dir = Path(dataset_dir) / "ocr"
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Same small-dataset reasoning as rec: the stock print/eval steps assume thousands of
    # images and would print nothing / never save a best checkpoint on a few hundred.
    iters_per_epoch = max(1, -(-int(train_samples) // max(1, int(batch_size)))) \
        if train_samples else 100
    print_step = max(1, min(10, iters_per_epoch))
    eval_step = int(eval_interval) if eval_interval > 0 else max(1, min(200, iters_per_epoch))

    g = cfg.setdefault("Global", {})
    g["use_gpu"] = bool(use_gpu)
    g["epoch_num"] = int(epochs)
    g["save_model_dir"] = _as_posix(out)
    g["save_epoch_step"] = max(1, int(epochs) // 4)
    g["eval_batch_step"] = [0, int(eval_step)]
    g["print_batch_step"] = int(print_step)
    # MUST stay false for det: the train pipeline produces DB target maps, not the box
    # polygons DBPostProcess needs, so computing the metric on a train batch crashes with
    # "too many values to unpack". hmean still comes from the periodic Eval pass.
    g["cal_metric_during_train"] = False
    g["save_res_path"] = _as_posix(out / "predicts.txt")
    g["pretrained_model"] = _as_posix(pretrained_model) if pretrained_model else None
    g["checkpoints"] = None
    g["distributed"] = False
    g["d2s_train_image_shape"] = [3, int(image_size), int(image_size)]

    lr = cfg.setdefault("Optimizer", {}).setdefault("lr", {})
    lr["learning_rate"] = float(learning_rate)
    if warmup_epoch > 0:
        lr["warmup_epoch"] = min(int(warmup_epoch), max(1, int(epochs) - 1))
    else:
        lr["warmup_epoch"] = min(int(lr.get("warmup_epoch", 2) or 2), max(1, int(epochs) // 4))

    for section, split in (("Train", "det_train.txt"), ("Eval", "det_val.txt")):
        ds = cfg.setdefault(section, {}).setdefault("dataset", {})
        ds["data_dir"] = _as_posix(ocr_dir)
        ds["label_file_list"] = [_as_posix(ocr_dir / split)]

    # The DB label-generation transforms carry the epoch count for their curriculum —
    # find them by key and keep them in step with epoch_num.
    for t in cfg["Train"]["dataset"].get("transforms", []):
        for key in ("MakeBorderMap", "MakeShrinkMap"):
            if isinstance(t, dict) and key in t and isinstance(t[key], dict):
                t[key]["total_epoch"] = int(epochs)
    # The random crop size = the training image size.
    for t in cfg["Train"]["dataset"].get("transforms", []):
        if isinstance(t, dict) and "EastRandomCropData" in t and isinstance(t["EastRandomCropData"], dict):
            t["EastRandomCropData"]["size"] = [int(image_size), int(image_size)]

    for section in ("Train", "Eval"):
        loader = cfg.setdefault(section, {}).setdefault("loader", {})
        loader["num_workers"] = 0
        loader["drop_last"] = False
    cfg["Train"]["loader"]["batch_size_per_card"] = int(batch_size)
    cfg["Eval"]["loader"]["batch_size_per_card"] = 1
    cfg["Eval"]["loader"]["shuffle"] = False

    cfg_path = out / "config.yml"
    with open(cfg_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True, default_flow_style=False)
    logger.info(f"DET config written: {cfg_path} (size={image_size} bs={batch_size} "
                f"ep={epochs} iters/epoch={iters_per_epoch})")
    return str(cfg_path)


def read_save_model_dir(config_path: str) -> Optional[str]:
    """Global.save_model_dir from a generated yml (used by export)."""
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            return (yaml.safe_load(f).get("Global") or {}).get("save_model_dir")
    except Exception:
        return None
