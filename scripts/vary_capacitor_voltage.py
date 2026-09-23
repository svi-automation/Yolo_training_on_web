"""
Generate synthetic variants of the WIMA MKP2 capacitor photo with the
printed voltage rating ("250") replaced by a random 3-digit number on
all 4 capacitors.

Standalone script — no dependency on the VisionForge FastAPI app or DB.
Run directly:

    python scripts/vary_capacitor_voltage.py

Output: 20 JPGs written to data/images/42_BIP_test/synth_voltage/
"""
import random
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

SRC = Path("data/images/42_BIP_test/Job15_Reject_20260629T111404846.jpg")
OUT_DIR = Path("data/images/42_BIP_test/synth_voltage")
N_VARIANTS = 20
NUM_RANGE = (100, 300)  # inclusive, always renders as 3 digits

# Padded (x0, y0, x1, y1) boxes used for the inpaint/cleanup pass — wide
# enough to erase the old ink plus a small margin.
BOXES = {
    "cap1": (350, 634, 448, 712),
    "cap2": (528, 626, 624, 705),
    "cap3": (688, 651, 781, 729),
    "cap4": (856, 616, 956, 700),
}

# Exact ink footprint of the original "250" digits (dash excluded), located
# by thresholding on (R-G) to separate black ink from the dark red plastic
# body (plain brightness threshold fails — body is nearly as dark as the
# ink under this lighting). The printed font is unusually condensed
# (~68px tall, ~23px per digit wide) — nothing like a normal font's
# aspect ratio — so new digits get non-uniformly scaled to this exact
# footprint rather than fit-to-box, or they render far too small/wide.
TIGHT_BOXES = {
    "cap1": (356, 640, 428, 708),
    "cap2": (533, 632, 602, 701),
    "cap3": (693, 657, 761, 725),
    "cap4": (865, 625, 941, 695),
}

# The trailing mark after the digits (bold "-" suffix on the voltage
# rating) — fixed per cap, independent of the number, erased by the same
# cleanup pass so it must be redrawn too or the caps end up blank there.
DASH_BOXES = {
    "cap1": (432, 673, 444, 687),
    "cap2": (608, 665, 620, 677),
    "cap3": (768, 694, 777, 704),
    "cap4": (944, 659, 952, 672),
}

INK_COLOR = np.array([22, 12, 9], dtype=np.float32)  # RGB, sampled from source ink

FONT_CANDIDATES = [
    r"C:\Windows\Fonts\ariblk.ttf",   # Arial Black — closest bold/blocky match
    r"C:\Windows\Fonts\arialbd.ttf",  # Arial Bold fallback
]


def load_font(size: int) -> ImageFont.FreeTypeFont:
    for path in FONT_CANDIDATES:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def ink_mask(region_rgb: np.ndarray) -> np.ndarray:
    r = region_rgb[..., 0].astype(np.int16)
    g = region_rgb[..., 1].astype(np.int16)
    mask = ((r - g) < 15) & (r < 90)
    return (mask * 255).astype(np.uint8)


def remove_old_digits(region_rgb: np.ndarray) -> np.ndarray:
    mask = ink_mask(region_rgb)
    # wide dilation needed: TELEA leaves a dark residual in thick strokes
    # unless the mask extends well past the ink into clean background.
    mask = cv2.dilate(mask, np.ones((5, 5), np.uint8), iterations=3)
    cleaned = cv2.inpaint(region_rgb, mask, 7, cv2.INPAINT_TELEA)
    return cv2.GaussianBlur(cleaned, (0, 0), sigmaX=0.8)


def render_digits(canvas_w: int, canvas_h: int, offset: tuple[int, int],
                   target_w: int, target_h: int, text: str, angle_deg: float,
                   dash_rect: tuple[int, int, int, int] | None = None) -> Image.Image:
    """L-mode alpha layer sized canvas_w x canvas_h, with the glyphs non-uniformly
    scaled to exactly target_w x target_h and placed at offset — matching
    the original ink footprint instead of the font's native aspect ratio.
    dash_rect, if given, is a canvas-local (x0, y0, x1, y1) blob drawn
    alongside the digits for the fixed trailing "-" mark."""
    font = load_font(100)
    draw = ImageDraw.Draw(Image.new("L", (1, 1)))
    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]

    glyph = Image.new("L", (tw, th), 0)
    ImageDraw.Draw(glyph).text((-bbox[0], -bbox[1]), text, font=font, fill=255)
    glyph = glyph.resize((max(1, target_w), max(1, target_h)), Image.LANCZOS)

    layer = Image.new("L", (canvas_w, canvas_h), 0)
    layer.paste(glyph, offset)
    if dash_rect:
        radius = min(dash_rect[2] - dash_rect[0], dash_rect[3] - dash_rect[1]) // 3
        ImageDraw.Draw(layer).rounded_rectangle(dash_rect, radius=max(1, radius), fill=255)
    if angle_deg:
        layer = layer.rotate(angle_deg, resample=Image.BICUBIC, center=(canvas_w / 2, canvas_h / 2))
    return layer


def stamp_box(full_rgb: np.ndarray, box: tuple[int, int, int, int], tight_box: tuple[int, int, int, int],
              dash_box: tuple[int, int, int, int], number: str, angle_deg: float) -> None:
    x0, y0, x1, y1 = box
    tx0, ty0, tx1, ty1 = tight_box
    dx0, dy0, dx1, dy1 = dash_box
    region = full_rgb[y0:y1, x0:x1].copy()
    cleaned = remove_old_digits(region)

    alpha_l = render_digits(
        x1 - x0, y1 - y0, (tx0 - x0, ty0 - y0), tx1 - tx0, ty1 - ty0, number, angle_deg,
        dash_rect=(dx0 - x0, dy0 - y0, dx1 - x0, dy1 - y0),
    )
    alpha = np.array(alpha_l, dtype=np.float32)[..., None] / 255.0

    blended = cleaned.astype(np.float32) * (1 - alpha) + INK_COLOR * alpha
    blended = blended.astype(np.uint8)

    # match the soft focus of the source photo
    blended = cv2.GaussianBlur(blended, (0, 0), sigmaX=0.6)

    full_rgb[y0:y1, x0:x1] = blended


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--number", type=int, default=None, help="fixed 3-digit number; omit for random each run")
    parser.add_argument("--count", type=int, default=N_VARIANTS)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    src_img = Image.open(SRC).convert("RGB")
    src_arr = np.array(src_img)

    for i in range(1, args.count + 1):
        number = str(args.number) if args.number is not None else str(random.randint(*NUM_RANGE))
        out_arr = src_arr.copy()
        for cap in BOXES:
            angle = random.uniform(-2.0, 2.0)  # per-cap jitter, matches natural tilt variance
            stamp_box(out_arr, BOXES[cap], TIGHT_BOXES[cap], DASH_BOXES[cap], number, angle)

        out_path = OUT_DIR / f"{SRC.stem}_v{number}_{i:02d}.jpg"
        Image.fromarray(out_arr).save(out_path, quality=95)
        print(f"wrote {out_path.name}")


if __name__ == "__main__":
    main()
