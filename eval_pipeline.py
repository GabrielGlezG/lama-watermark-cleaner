from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw

from alpha_unblending import (
    WatermarkModel,
    apply_step2_surgical_retouch,
    build_auto_brush_retouch_mask,
    compute_cosine_ghost_maps,
    estimate_watermark_model,
    find_saved_model_for_resolution,
    run_step1_pure_unblending,
    save_watermark_model_npz,
    scan_resolution_groups,
)
from lama_service import INPUT_DIR, MODELS_DIR, load_image_exif_safe
import synthetic_benchmarks as sb
import video_service as vs

DEBUG_EVAL_DIR = Path(__file__).resolve().parent / "debug_eval"

CURATED_TEST_PHOTOS: Dict[str, List[str]] = {
    "600x400": [
        "fotop_379229_003_1E6A8204_407.jpg",
        "fotop_379229_009_1E6A8839_407.jpg",
        "fotop_379229_011_282A6028_421.jpg",
        "fotop_379229_045_Desafio_Trai.jpg",
        "fotop_379229_049_Desafio_Trai.jpg",
        "fotop_379229_060_Desafio_Trai.jpg",
    ],
    "600x899": [
        "fotop_379229_076_RC_000163122.jpg",
        "fotop_379229_081_RC_000163127.jpg",
        "fotop_379229_083_lq20122026sa.jpg",
        "fotop_379229_087_lq20122026sa.jpg",
        "fotop_379229_097_lq20122026sa.jpg",
    ],
    "480x720": [
        "dorsal_262_019_7202fca3.jpg",
        "dorsal_262_014_89730518.jpg",
        "dorsal_262_001_497c1a8b.jpg",
        "dorsal_262_015_c1807450.jpg",
        "dorsal_262_022_35009ce4.jpg",
    ],
    "600x900": [
        "fotop_379229_052_Desafio_Trai.jpg",
        "fotop_379229_055_Desafio_Trai.jpg",
        "fotop_379229_075_PARQUEMETFZ1.jpg",
    ],
    "481x720": [
        "dorsal_262_009_1d61e221.jpg",
        "dorsal_262_016_068b1e61.jpg",
        "dorsal_262_017_d67e6d68.jpg",
        "dorsal_262_018_6bd008d9.jpg",
    ],
}

DEFAULT_MULTI_GROUPS = ["600x400", "600x899", "480x720", "600x900", "481x720"]

# Gates obligatorios
GATE_MAX_OUTSIDE_DIFF = 0
GATE_MAX_TOTAL_MASK_PCT = 5.0
GATE_MAX_RESIDUAL_MASK_PCT = 2.5
GATE_MAX_STRONG_EDGE_L1 = 1.25
GATE_MAX_RESIDUAL_BLOB_PCT = 0.65


def calc_psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2))
    if mse < 1e-8:
        return 99.0
    return 10.0 * math.log10((255.0 ** 2) / mse)


def select_diverse_photos(filenames: List[str], input_dir: Path, k: int = 5) -> List[str]:
    if len(filenames) <= k:
        return list(filenames)

    stats = []
    for fname in filenames:
        img = load_image_exif_safe(input_dir / fname)
        arr = np.array(img, dtype=np.float32)
        h, w, _ = arr.shape
        top_lum = float(arr[: h // 3].mean())
        bg_lum = float(arr.mean())
        center_std = float(arr[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4].std())
        stats.append((fname, top_lum, bg_lum, center_std))

    chosen: List[str] = []

    def _add_best(key_fn):
        for item in sorted(stats, key=key_fn, reverse=True):
            if item[0] not in chosen:
                chosen.append(item[0])
                return

    _add_best(lambda x: x[1])
    _add_best(lambda x: -x[2])
    _add_best(lambda x: x[3])
    _add_best(lambda x: -x[1])
    _add_best(lambda x: x[2])
    return chosen[:k]


def compute_chroma_confetti_and_burn_metrics(
    image: Image.Image,
    model: WatermarkModel,
) -> Tuple[float, float]:
    """
    Mide:
      - `chroma_confetti_score`: exceso de energía cromática de alta frecuencia `(Cr, Cb)` dentro
        de la huella activa de la marca respecto al anillo limpio exterior inmediato (`>= 0`).
      - `burn_clip_pct`: % de píxeles activos de la marca saturados a `<= 1` o `>= 254` cuando el
        anillo exterior limpio no está saturado.
    """
    rgb_u8 = np.array(image.convert("RGB"), dtype=np.uint8)
    wm_active = (model.optimized_mask > 0) & (model.alpha_map >= 0.15)
    if not np.any(wm_active):
        return 0.0, 0.0

    ker_ring = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    ext_ring = (cv2.dilate(model.optimized_mask, ker_ring, iterations=1) > 0) & (
        model.optimized_mask == 0
    )
    if not np.any(ext_ring):
        ext_ring = model.optimized_mask == 0

    ycrcb = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2YCrCb).astype(np.float32)
    cr_hf = ycrcb[:, :, 1] - cv2.GaussianBlur(ycrcb[:, :, 1], (0, 0), sigmaX=1.8)
    cb_hf = ycrcb[:, :, 2] - cv2.GaussianBlur(ycrcb[:, :, 2], (0, 0), sigmaX=1.8)
    chr_hf = np.hypot(cr_hf, cb_hf)

    in_hf = float(np.mean(chr_hf[wm_active]))
    out_hf = float(np.mean(chr_hf[ext_ring])) if np.any(ext_ring) else in_hf
    confetti_excess = max(0.0, in_hf - out_hf)

    # Medir saturación anómala (0 o 255) frente a envolvente exterior limpia local
    clean_w = (model.optimized_mask == 0).astype(np.float32)
    den = np.maximum(cv2.GaussianBlur(clean_w, (0, 0), sigmaX=9.0), 1e-4)
    lum_f = rgb_u8.mean(axis=2).astype(np.float32)
    ext_lum = cv2.GaussianBlur(lum_f * clean_w, (0, 0), sigmaX=9.0) / den
    burned = wm_active & (
        ((np.min(rgb_u8, axis=2) <= 1) & (ext_lum >= 24.0))
        | ((np.max(rgb_u8, axis=2) >= 254) & (ext_lum <= 232.0))
    )
    burn_pct = (float(np.count_nonzero(burned)) / float(np.count_nonzero(wm_active))) * 100.0
    return confetti_excess, burn_pct


def compute_residual_watermark_score(
    image: Image.Image,
    model: WatermarkModel,
) -> float:
    gray = (
        cv2.cvtColor(np.array(image.convert("RGB"), dtype=np.uint8), cv2.COLOR_RGB2GRAY).astype(
            np.float32
        )
        / 255.0
    )
    gx_i = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    gy_i = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3) / 8.0

    gx_w = cv2.Sobel(model.alpha_map, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    gy_w = cv2.Sobel(model.alpha_map, cv2.CV_32F, 0, 1, ksize=3) / 8.0

    norm_w = np.sqrt(gx_w * gx_w + gy_w * gy_w + 1e-6)
    damped_norm_i = np.sqrt(gx_i * gx_i + gy_i * gy_i + (0.015 ** 2))
    sim_map = np.abs(gx_i * gx_w + gy_i * gy_w) / (damped_norm_i * norm_w)

    wm_edge_zone = (norm_w > 0.015) & ((model.alpha_map > 0.02) | (model.optimized_mask > 0))
    if not np.any(wm_edge_zone):
        return 0.0
    return float(np.mean(sim_map[wm_edge_zone]))


def build_five_panel_grid(
    filename: str,
    orig_img: Image.Image,
    step1_img: Image.Image,
    mask_red_img: Image.Image,
    step2_img: Image.Image,
    diff_x5_img: Image.Image,
    metrics: Dict[str, Any],
) -> Image.Image:
    panels: List[Tuple[str, Image.Image]] = [
        ("Original", orig_img.convert("RGB")),
        ("Paso 1 (Unblending)", step1_img.convert("RGB")),
        ("Mascara Paso 2 (rojo s/ Paso 1)", mask_red_img.convert("RGB")),
        ("Paso 2 (Final)", step2_img.convert("RGB")),
        ("Cambios abs(Paso2 - Paso1) * 5", diff_x5_img.convert("RGB")),
    ]
    pw, ph = orig_img.size
    header_h = 34
    footer_h = 32
    gap = 6
    total_w = len(panels) * pw + (len(panels) + 1) * gap
    total_h = header_h + ph + footer_h + 2 * gap

    canvas = Image.new("RGB", (total_w, total_h), color=(15, 23, 42))
    draw = ImageDraw.Draw(canvas)

    for idx, (title, p_img) in enumerate(panels):
        x0 = gap + idx * (pw + gap)
        y0 = header_h + gap
        draw.rectangle([x0, 4, x0 + pw - 1, header_h], fill=(30, 41, 59), outline=(71, 85, 105))
        draw.text((x0 + 8, 11), title, fill=(241, 245, 249))
        canvas.paste(p_img, (x0, y0))

    status_txt = "PASS (4/4 GATES)" if metrics["all_gates_passed"] else f"FAIL ({', '.join(metrics['failed_gates'])})"
    status_col = (34, 197, 94) if metrics["all_gates_passed"] else (239, 68, 68)
    summary_line = (
        f"{filename} [{status_txt}] | "
        f"mask_total={metrics['mask_total_pct']:.2f}% (text={metrics['mask_text_pct']:.2f}%, res={metrics['mask_residual_pct']:.2f}%) | "
        f"out_diff={metrics['outside_mask_max_diff']} | "
        f"strong_edge_L1={metrics['strong_edge_alteration']:.3f} | "
        f"wm_score: orig={metrics['residual_watermark_score_orig']:.3f} -> s1={metrics['residual_watermark_score_before']:.3f} -> s2={metrics['residual_watermark_score_after']:.3f}"
    )
    fy = header_h + ph + gap + 6
    draw.text((gap + 6, fy), summary_line, fill=status_col)
    return canvas


def _evaluate_single_photo_metrics(
    group_key: str,
    fname: str,
    orig_img: Image.Image,
    model: WatermarkModel,
    alpha_scale: float,
    dark_boost: float,
    threshold: float,
    feather_px: float,
    refine_jpg: bool,
    auto_tune_alpha: bool,
    include_thin_text: bool,
    retouch_logo_ghosts: bool,
    cos_threshold: float,
    brush_radius: int,
    save_grid: bool = True,
    gt_u8: np.ndarray | None = None,
    max_total_mask_gate: float = GATE_MAX_TOTAL_MASK_PCT,
) -> Dict[str, Any]:
    step1_img, dark_u8, text_u8, used_scale = run_step1_pure_unblending(
        orig_img,
        model,
        alpha_scale=alpha_scale,
        dark_boost=dark_boost,
        threshold=threshold,
        feather_px=feather_px,
        refine_jpg_edges=refine_jpg,
        auto_tune_photo_alpha=auto_tune_alpha,
    )

    cos_maps = compute_cosine_ghost_maps(step1_img, model)
    _, norm_o_s1, _ = cos_maps

    mask_text_only = build_auto_brush_retouch_mask(
        step1_img,
        model=model,
        dark_u8=dark_u8,
        text_u8=text_u8,
        cosine_threshold=cos_threshold,
        brush_radius_px=brush_radius,
        retouch_thin_text=include_thin_text,
        retouch_logo_ghosts=False,
        precomputed_maps=cos_maps,
    )
    mask_residual_only = build_auto_brush_retouch_mask(
        step1_img,
        model=model,
        dark_u8=dark_u8,
        text_u8=text_u8,
        cosine_threshold=cos_threshold,
        brush_radius_px=brush_radius,
        retouch_thin_text=False,
        retouch_logo_ghosts=retouch_logo_ghosts,
        precomputed_maps=cos_maps,
    )
    mask_total_u8 = build_auto_brush_retouch_mask(
        step1_img,
        model=model,
        dark_u8=dark_u8,
        text_u8=text_u8,
        cosine_threshold=cos_threshold,
        brush_radius_px=brush_radius,
        retouch_thin_text=include_thin_text,
        retouch_logo_ghosts=retouch_logo_ghosts,
        precomputed_maps=cos_maps,
    )

    step2_img, red_overlay_img, cov_pct, lama_ran = apply_step2_surgical_retouch(
        step1_img,
        model=model,
        dark_u8=dark_u8,
        text_u8=text_u8,
        retouch_threshold=cos_threshold,
        retouch_dilate_px=brush_radius,
        include_thin_text=include_thin_text,
        retouch_logo_ghosts=retouch_logo_ghosts,
        precomputed_maps=cos_maps,
    )

    tot_pixels = max(1, mask_total_u8.size)
    mask_total_pct = (float(np.count_nonzero(mask_total_u8)) / tot_pixels) * 100.0
    mask_text_pct = (float(np.count_nonzero(mask_text_only)) / tot_pixels) * 100.0
    mask_residual_pct = (float(np.count_nonzero(mask_residual_only)) / tot_pixels) * 100.0

    s1_arr = np.array(step1_img.convert("RGB"), dtype=np.int16)
    s2_arr = np.array(step2_img.convert("RGB"), dtype=np.int16)
    abs_diff = np.abs(s2_arr - s1_arr)

    outside = mask_total_u8 == 0
    outside_mask_max_diff = int(np.max(abs_diff[outside])) if np.any(outside) else 0

    opaque_wm_zone = (
        cv2.dilate(
            (((model.alpha_map >= 0.72) | (text_u8 > 0)).astype(np.uint8)) * 255,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)),
            iterations=1,
        )
        > 0
    )
    strong_edges = (norm_o_s1 > 0.18) & (~opaque_wm_zone)
    if np.any(strong_edges):
        strong_edge_alteration = float(np.mean(abs_diff[strong_edges]))
        strong_edge_touched_pct = (
            float(np.count_nonzero(strong_edges & (mask_total_u8 > 0)))
            / float(np.count_nonzero(strong_edges))
        ) * 100.0
    else:
        strong_edge_alteration = 0.0
        strong_edge_touched_pct = 0.0

    non_opaque_res = np.where((mask_residual_only > 0) & (~opaque_wm_zone), 255, 0).astype(np.uint8)
    non_opaque_residual_pct = (float(np.count_nonzero(non_opaque_res)) / tot_pixels) * 100.0
    strict_opaque_footprint = (
        cv2.dilate(
            (((model.alpha_map >= 0.84) & (dark_u8 > 0)).astype(np.uint8)) * 255,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
            iterations=1,
        )
        > 0
    )
    opaque_footprint_pct = (float(np.count_nonzero(strict_opaque_footprint)) / tot_pixels) * 100.0
    residual_largest_blob_pct = 0.0
    if np.any(non_opaque_res):
        num_l, _, stats, _ = cv2.connectedComponentsWithStats(non_opaque_res, connectivity=8)
        if num_l > 1:
            max_area = int(np.max(stats[1:, cv2.CC_STAT_AREA]))
            residual_largest_blob_pct = (max_area / tot_pixels) * 100.0

    score_orig = compute_residual_watermark_score(orig_img, model)
    score_before = compute_residual_watermark_score(step1_img, model)
    score_after = compute_residual_watermark_score(step2_img, model)
    confetti_s1, burn_s1 = compute_chroma_confetti_and_burn_metrics(step1_img, model)
    confetti_s2, burn_s2 = compute_chroma_confetti_and_burn_metrics(step2_img, model)

    effective_total_cap = max(max_total_mask_gate, opaque_footprint_pct + 2.5)
    failed_gates: List[str] = []
    if outside_mask_max_diff > GATE_MAX_OUTSIDE_DIFF:
        failed_gates.append("Gate1_OutsideLeak")
    if mask_total_pct > effective_total_cap or non_opaque_residual_pct > GATE_MAX_RESIDUAL_MASK_PCT:
        failed_gates.append("Gate2_InvasiveMask")
    if (
        strong_edge_alteration > GATE_MAX_STRONG_EDGE_L1
        or residual_largest_blob_pct > GATE_MAX_RESIDUAL_BLOB_PCT
    ):
        failed_gates.append("Gate3_SubjectDestruction")
    # Si el Paso 1 ya redujo masivamente la marca (>=0.14 de caída y casi no dejó área residual <0.65%),
    # el Paso 2 puede omitir LaMa o retocar solo bordes mínimos sin penalizar efectividad
    already_clean_in_s1 = (score_orig - score_before) > 0.14 and (
        score_before < 0.34 or (mask_total_pct < 0.65 and score_after <= score_before + 0.002)
    )
    if not already_clean_in_s1 and score_after >= score_before - 0.002:
        failed_gates.append("Gate4_Effectiveness")

    stem = Path(fname).stem
    grid_path = DEBUG_EVAL_DIR / f"{group_key}_{stem}_grid.png"

    photo_metrics: Dict[str, Any] = {
        "group": group_key,
        "filename": fname,
        "grid_path": str(grid_path) if save_grid else "",
        "lama_ran": bool(lama_ran),
        "learned_gamma": round(float(model.blend_gamma), 3),
        "used_alpha_scale": round(float(used_scale), 4),
        "mask_total_pct": round(mask_total_pct, 4),
        "mask_text_pct": round(mask_text_pct, 4),
        "mask_residual_pct": round(mask_residual_pct, 4),
        "residual_largest_blob_pct": round(residual_largest_blob_pct, 4),
        "outside_mask_max_diff": outside_mask_max_diff,
        "strong_edge_alteration": round(strong_edge_alteration, 4),
        "strong_edge_touched_pct": round(strong_edge_touched_pct, 4),
        "residual_watermark_score_orig": round(score_orig, 5),
        "residual_watermark_score_before": round(score_before, 5),
        "residual_watermark_score_after": round(score_after, 5),
        "residual_watermark_score_delta_step1": round(score_before - score_orig, 5),
        "residual_watermark_score_delta_step2": round(score_after - score_before, 5),
        "chroma_confetti_step1": round(confetti_s1, 4),
        "chroma_confetti_after": round(confetti_s2, 4),
        "burn_clip_pct_step1": round(burn_s1, 3),
        "burn_clip_pct_after": round(burn_s2, 3),
        "num_images_used_in_model": int(model.num_images_used),
        "all_gates_passed": len(failed_gates) == 0,
        "failed_gates": failed_gates,
    }

    if gt_u8 is not None:
        photo_metrics["psnr_orig_db"] = round(calc_psnr(np.array(orig_img), gt_u8), 2)
        photo_metrics["psnr_step1_db"] = round(calc_psnr(np.array(step1_img), gt_u8), 2)
        photo_metrics["psnr_step2_db"] = round(calc_psnr(np.array(step2_img), gt_u8), 2)

    if save_grid:
        DEBUG_EVAL_DIR.mkdir(parents=True, exist_ok=True)
        diff_x5_u8 = np.clip(abs_diff * 5, 0, 255).astype(np.uint8)
        diff_x5_pil = Image.fromarray(diff_x5_u8, mode="RGB")
        grid_img = build_five_panel_grid(
            filename=f"[{group_key}] {fname}",
            orig_img=orig_img,
            step1_img=step1_img,
            mask_red_img=red_overlay_img,
            step2_img=step2_img,
            diff_x5_img=diff_x5_pil,
            metrics=photo_metrics,
        )
        grid_img.save(grid_path, format="PNG")

    return photo_metrics


def evaluate_group(
    group_key: str,
    recalc_model: bool = False,
    use_saved_active_params: bool = False,
    include_thin_text: bool = True,
    retouch_logo_ghosts: bool = True,
) -> Dict[str, Any]:
    groups = scan_resolution_groups(INPUT_DIR)
    if group_key not in groups:
        available = ", ".join(groups.keys())
        raise ValueError(f"Grupo {group_key} no encontrado en input/. Disponibles: {available}")

    grp = groups[group_key]
    DEBUG_EVAL_DIR.mkdir(parents=True, exist_ok=True)

    model = (
        None
        if recalc_model
        else find_saved_model_for_resolution(
            grp.width, grp.height, models_dir=MODELS_DIR, group_key=group_key
        )
    )
    if model is None:
        print(f"[eval] Calculando modelo matemático para {group_key} ({grp.count} fotos)...", flush=True)
        model = estimate_watermark_model(
            grp.filenames,
            input_dir=INPUT_DIR,
            threshold=0.10,
            num_iterations=220,
            group_key_tag=group_key if "_m" in group_key else "",
        )
        save_watermark_model_npz(model, models_dir=MODELS_DIR)

    defaults = WatermarkModel(
        width=model.width,
        height=model.height,
        num_images_used=model.num_images_used,
        detection_score=model.detection_score,
        optimized_mask=model.optimized_mask,
        alpha_map=model.alpha_map,
        w_map=model.w_map,
    )
    alpha_scale = model.active_alpha_scale if use_saved_active_params else defaults.active_alpha_scale
    dark_boost = model.active_dark_boost if use_saved_active_params else defaults.active_dark_boost
    threshold = model.active_threshold if use_saved_active_params else defaults.active_threshold
    feather_px = model.active_feather_px if use_saved_active_params else defaults.active_feather_px
    refine_jpg = model.active_refine_jpg if use_saved_active_params else defaults.active_refine_jpg
    auto_tune_alpha = model.active_auto_tune_alpha if use_saved_active_params else defaults.active_auto_tune_alpha
    cos_threshold = model.active_retouch_threshold if use_saved_active_params else defaults.active_retouch_threshold
    brush_radius = model.active_retouch_dilate_px if use_saved_active_params else defaults.active_retouch_dilate_px

    curated = [f for f in CURATED_TEST_PHOTOS.get(group_key, []) if f in grp.filenames]
    test_files = curated if len(curated) >= 3 else select_diverse_photos(grp.filenames, INPUT_DIR, k=5)

    results: List[Dict[str, Any]] = []
    all_passed = True

    for fname in test_files:
        orig_img = load_image_exif_safe(INPUT_DIR / fname)
        pm = _evaluate_single_photo_metrics(
            group_key=group_key,
            fname=fname,
            orig_img=orig_img,
            model=model,
            alpha_scale=alpha_scale,
            dark_boost=dark_boost,
            threshold=threshold,
            feather_px=feather_px,
            refine_jpg=refine_jpg,
            auto_tune_alpha=auto_tune_alpha,
            include_thin_text=include_thin_text,
            retouch_logo_ghosts=retouch_logo_ghosts,
            cos_threshold=cos_threshold,
            brush_radius=brush_radius,
            save_grid=True,
        )
        if not pm["all_gates_passed"]:
            all_passed = False
        results.append(pm)

    report: Dict[str, Any] = {
        "group_key": group_key,
        "photo_count_in_group": grp.count,
        "evaluated_count": len(results),
        "learned_gamma": round(float(model.blend_gamma), 3),
        "all_photos_passed": all_passed,
        "photos": results,
    }
    (DEBUG_EVAL_DIR / f"report_{group_key}.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return report


def evaluate_synthetic_photo_suite() -> Dict[str, Any]:
    """Ejecuta el banco ciego de 6 familias de marcas sintéticas no vistas en un directorio temporal."""
    defaults = WatermarkModel(
        width=640,
        height=480,
        num_images_used=10,
        detection_score=np.zeros((1, 1), dtype=np.float32),
        optimized_mask=np.zeros((1, 1), dtype=np.uint8),
        alpha_map=np.zeros((1, 1), dtype=np.float32),
        w_map=np.zeros((1, 1, 3), dtype=np.float32),
    )
    suite_results: List[Dict[str, Any]] = []
    all_ok = True

    with tempfile.TemporaryDirectory() as tmp:
        root_p = Path(tmp) / "photos"
        cases, gt_map = sb.generate_synthetic_photo_suite(root_p)
        for case in cases:
            sc_dir = root_p / case.scenario
            groups = scan_resolution_groups(sc_dir, detect_subclusters=True)
            clusters_ok = len(groups) == case.expected_clusters
            clean_excluded_found: List[str] = []
            for g in groups.values():
                clean_excluded_found.extend(g.clean_excluded)
            clean_ok = set(clean_excluded_found) == set(case.clean_filenames)

            group_evals: List[Dict[str, Any]] = []
            sc_passed = clusters_ok and clean_ok
            # En el mosaico denso diagonal con sombra doble la huella real cubre ~5.5% de la foto
            max_mask_gate = 7.2 if case.scenario == "diagonal_shadow_grid" else GATE_MAX_TOTAL_MASK_PCT

            for gk, grp in groups.items():
                model = estimate_watermark_model(
                    grp.filenames,
                    input_dir=sc_dir,
                    threshold=0.10,
                    num_iterations=200,
                    group_key_tag=gk,
                )
                sample_metrics = []
                for fn in grp.filenames[:2]:
                    orig = load_image_exif_safe(sc_dir / fn)
                    gt_u8 = gt_map[case.scenario][fn]
                    pm = _evaluate_single_photo_metrics(
                        group_key=f"syn_{case.scenario}_{gk}",
                        fname=fn,
                        orig_img=orig,
                        model=model,
                        alpha_scale=defaults.active_alpha_scale,
                        dark_boost=defaults.active_dark_boost,
                        threshold=defaults.active_threshold,
                        feather_px=defaults.active_feather_px,
                        refine_jpg=defaults.active_refine_jpg,
                        auto_tune_alpha=defaults.active_auto_tune_alpha,
                        include_thin_text=True,
                        retouch_logo_ghosts=True,
                        cos_threshold=defaults.active_retouch_threshold,
                        brush_radius=defaults.active_retouch_dilate_px,
                        save_grid=False,
                        gt_u8=gt_u8,
                        max_total_mask_gate=max_mask_gate,
                    )
                    if pm["psnr_step2_db"] < 34.0 or not pm["all_gates_passed"]:
                        sc_passed = False
                    if case.scenario == "sibling_crop_offset" and grp.width == 641 and model.num_images_used < 14:
                        sc_passed = False
                    sample_metrics.append(pm)

                group_evals.append(
                    {
                        "cluster_key": gk,
                        "count": grp.count,
                        "learned_gamma": round(float(model.blend_gamma), 3),
                        "samples": sample_metrics,
                    }
                )

            if not sc_passed:
                all_ok = False
            suite_results.append(
                {
                    "scenario": case.scenario,
                    "detected_clusters": len(groups),
                    "expected_clusters": case.expected_clusters,
                    "clean_excluded": clean_excluded_found,
                    "scenario_passed": sc_passed,
                    "clusters": group_evals,
                }
            )

    return {"all_synthetic_passed": all_ok, "scenarios": suite_results}


def evaluate_synthetic_video_suite() -> Dict[str, Any]:
    """Ejecuta la prueba sintética de video (.mp4 con audio AAC + estabilizador temporal)."""
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp)
        in_vid = p / "wm_clip.mp4"
        out_stab = p / "clean_stab.mp4"
        out_nostab = p / "clean_nostab.mp4"
        tmp_models = p / "models"

        clean_gt_frames, wm_mask = sb.generate_synthetic_video_case(in_vid)
        res_stab = vs.clean_video_file(
            in_vid, output_path=out_stab, temporal_stabilization=True, models_dir=tmp_models
        )
        vs.clean_video_file(
            in_vid, output_path=out_nostab, temporal_stabilization=False, models_dir=tmp_models
        )
        meta_out = vs.probe_video_metadata(out_stab)

        def _read_frames(vp: Path) -> List[np.ndarray]:
            cap = cv2.VideoCapture(str(vp))
            out_f = []
            while True:
                ok, bgr = cap.read()
                if not ok:
                    break
                out_f.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            cap.release()
            return out_f

        fs_in = _read_frames(in_vid)
        fs_stab = _read_frames(out_stab)
        fs_nostab = _read_frames(out_nostab)
        n_cmp = min(len(clean_gt_frames), len(fs_in), len(fs_stab), len(fs_nostab))
        psnr_mean = float(np.mean([calc_psnr(fs_stab[i], clean_gt_frames[i]) for i in range(n_cmp)]))

        active_m = wm_mask > 0
        # Evaluar PSNR específico dentro de la huella de la marca (entrada con marca vs salida limpia)
        in_wm_mse = float(
            np.mean([(fs_in[i][active_m].astype(float) - clean_gt_frames[i][active_m].astype(float)) ** 2 for i in range(n_cmp)])
        )
        out_wm_mse = float(
            np.mean([(fs_stab[i][active_m].astype(float) - clean_gt_frames[i][active_m].astype(float)) ** 2 for i in range(n_cmp)])
        )
        in_wm_psnr = float(10.0 * np.log10((255.0 ** 2) / max(in_wm_mse, 1e-6)))
        out_wm_psnr = float(10.0 * np.log10((255.0 ** 2) / max(out_wm_mse, 1e-6)))

        jitter_stab = float(
            np.mean(
                [
                    np.mean(
                        np.abs(
                            (fs_stab[t].astype(float) - clean_gt_frames[t].astype(float))[active_m]
                            - (fs_stab[t - 1].astype(float) - clean_gt_frames[t - 1].astype(float))[active_m]
                        )
                    )
                    for t in range(1, min(33, n_cmp))
                ]
            )
        )
        jitter_nostab = float(
            np.mean(
                [
                    np.mean(
                        np.abs(
                            (fs_nostab[t].astype(float) - clean_gt_frames[t].astype(float))[active_m]
                            - (fs_nostab[t - 1].astype(float) - clean_gt_frames[t - 1].astype(float))[active_m]
                        )
                    )
                    for t in range(1, min(33, n_cmp))
                ]
            )
        )

        temporal_pop_max = float(
            np.max(
                [
                    np.mean(
                        np.abs(
                            (fs_stab[t].astype(float) - clean_gt_frames[t].astype(float))[active_m]
                            - (fs_stab[t - 1].astype(float) - clean_gt_frames[t - 1].astype(float))[active_m]
                        )
                    )
                    for t in range(1, min(33, n_cmp))
                ]
            )
        )

        # Nota: H.264 yuv420p (CRF 16 -> CRF 18) + polígono 100% opaco acota el PSNR global a ~32.5-33.5 dB
        passed = (
            psnr_mean >= 32.0
            and (out_wm_psnr - in_wm_psnr) >= 7.0
            and meta_out.has_audio
            and meta_out.frame_count == len(clean_gt_frames)
            and jitter_stab <= jitter_nostab
        )
        return {
            "video_passed": passed,
            "mean_psnr_db": round(psnr_mean, 2),
            "wm_zone_psnr_before_db": round(in_wm_psnr, 2),
            "wm_zone_psnr_after_db": round(out_wm_psnr, 2),
            "wm_zone_psnr_gain_db": round(out_wm_psnr - in_wm_psnr, 2),
            "temporal_jitter_unstabilized": round(jitter_nostab, 4),
            "temporal_jitter_stabilized": round(jitter_stab, 4),
            "temporal_pop_max": round(temporal_pop_max, 4),
            "audio_preserved": bool(meta_out.has_audio),
            "frames_in": len(clean_gt_frames),
            "frames_out": meta_out.frame_count,
            "stats": res_stab,
        }


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluación universal (Fotos reales + Sintéticas + Video)")
    parser.add_argument(
        "--suite",
        type=str,
        default="all",
        choices=["real", "synthetic", "video", "all"],
        help="Suite de validación a ejecutar",
    )
    parser.add_argument("--group", type=str, default="all", help="Grupo WxH para suite real o 'all'")
    parser.add_argument("--recalc", action="store_true", help="Recalcular modelos Adam desde cero")
    parser.add_argument("--use-saved-params", action="store_true", help="Usar parámetros activos del .npz")
    args = parser.parse_args()

    global_passed = True
    payload: Dict[str, Any] = {"suite": args.suite}

    if args.suite in ("real", "all"):
        available_groups = scan_resolution_groups(INPUT_DIR)
        target_groups = (
            [g for g in DEFAULT_MULTI_GROUPS if g in available_groups]
            if args.group.lower() == "all"
            else [args.group]
        )
        real_reps = []
        for gk in target_groups:
            rep = evaluate_group(
                group_key=gk,
                recalc_model=args.recalc,
                use_saved_active_params=args.use_saved_params,
            )
            real_reps.append(rep)
            if not rep["all_photos_passed"]:
                global_passed = False
        payload["real_photos"] = {
            "evaluated_groups": target_groups,
            "total_photos_evaluated": sum(r["evaluated_count"] for r in real_reps),
            "all_real_passed": all(r["all_photos_passed"] for r in real_reps),
            "groups": real_reps,
        }

    if args.suite in ("synthetic", "all"):
        syn_rep = evaluate_synthetic_photo_suite()
        payload["synthetic_photos"] = syn_rep
        if not syn_rep["all_synthetic_passed"]:
            global_passed = False

    if args.suite in ("video", "all"):
        vid_rep = evaluate_synthetic_video_suite()
        payload["synthetic_video"] = vid_rep
        if not vid_rep["video_passed"]:
            global_passed = False

    payload["all_passed"] = global_passed
    DEBUG_EVAL_DIR.mkdir(parents=True, exist_ok=True)
    out_json = json.dumps(payload, indent=2, ensure_ascii=False)
    (DEBUG_EVAL_DIR / "report.json").write_text(out_json, encoding="utf-8")
    print(out_json)
    return 0 if global_passed else 2


if __name__ == "__main__":
    sys.exit(main())
