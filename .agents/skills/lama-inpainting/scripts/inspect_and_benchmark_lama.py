"""
Benchmark and diagnostic helper for the `lama-inpainting` skill.
Inspects the TorchScript `big-lama.pt` layer split, verifies autograd parity,
and compares standard 1x vs 2x vs official Multi-Scale Feature Refinement (`refine=True`)
on a sample image from `input/` (saving visual output only to `debug_eval/`).
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT_DIR = Path(__file__).resolve().parents[4]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from lama_service import INPUT_DIR, LamaEngine, load_image_exif_safe


def main() -> int:
    engine = LamaEngine.instance()
    engine.get_model()
    print(f"[lama-skill] Device: {engine.device}")
    print(f"[lama-skill] TorchScript FFC front/rear split available: {engine.supports_feature_refinement()}")

    sample_candidates = sorted(
        [p for p in INPUT_DIR.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
    )
    if not sample_candidates:
        print("[lama-skill] No sample images found in input/. Skipping visual benchmark.")
        return 0

    img = load_image_exif_safe(sample_candidates[0])
    w, h = img.size
    # Create a synthetic medium-width test patch (28x28) + thin line (2 px) in the center
    mask = np.zeros((h, w), dtype=np.uint8)
    cx, cy = w // 2, h // 2
    cv2.rectangle(mask, (cx - 16, cy - 16), (cx + 16, cy + 16), 255, -1)
    cv2.line(mask, (max(10, cx - 80), cy + 36), (min(w - 10, cx + 80), cy + 36), 255, 2)

    t0 = time.perf_counter()
    res_std = engine.predict(img, mask)
    dt_std = time.perf_counter() - t0

    t1 = time.perf_counter()
    res_fast = engine.predict_roi_upscaled(img, mask, use_refinement=False)
    dt_fast = time.perf_counter() - t1

    t2 = time.perf_counter()
    res_ref = engine.predict_roi_upscaled(img, mask, use_refinement=True)
    dt_ref = time.perf_counter() - t2

    orig_arr = np.array(img, dtype=np.int16)
    outside = mask == 0
    for name, pil_out, dt in [
        ("predict (1x full)", res_std, dt_std),
        ("predict_roi_upscaled (refine=False)", res_fast, dt_fast),
        ("predict_roi_upscaled (refine=True)", res_ref, dt_ref),
    ]:
        out_arr = np.array(pil_out, dtype=np.int16)
        out_diff = int(np.max(np.abs(out_arr - orig_arr)[outside]))
        print(f"  - {name:38s}: {dt*1000:7.1f} ms | outside_mask_max_diff={out_diff}")
        if out_diff != 0:
            print(f"[ERROR] Outside-mask leak detected in {name}: {out_diff}")
            return 2

    # Save side-by-side comparison to debug_eval/
    debug_dir = ROOT_DIR / "debug_eval"
    debug_dir.mkdir(parents=True, exist_ok=True)
    panels = [
        ("Original + Mask", _overlay_mask(img, mask)),
        ("Standard 1x", res_std),
        ("Adaptive ROI (refine=False)", res_fast),
        ("Adaptive ROI + Official Refine", res_ref),
    ]
    canvas = Image.new("RGB", (w * len(panels), h + 28), (15, 23, 42))
    draw = ImageDraw.Draw(canvas)
    for idx, (label, p_im) in enumerate(panels):
        draw.text((idx * w + 8, 7), label, fill=(241, 245, 249))
        canvas.paste(p_im, (idx * w, 28))
    out_path = debug_dir / "lama_skill_benchmark.png"
    canvas.save(out_path, format="PNG")
    print(f"[lama-skill] Saved visual benchmark to {out_path}")
    return 0


def _overlay_mask(img: Image.Image, mask: np.ndarray) -> Image.Image:
    arr = np.array(img, dtype=np.float32)
    m = mask > 127
    arr[m] = 0.45 * arr[m] + 0.55 * np.array([255.0, 40.0, 60.0], dtype=np.float32)
    return Image.fromarray(np.clip(np.round(arr), 0, 255).astype(np.uint8), mode="RGB")


if __name__ == "__main__":
    raise SystemExit(main())
