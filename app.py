from __future__ import annotations

import re
import shutil
import time
from pathlib import Path
from typing import Generator

import gradio as gr
import numpy as np
from PIL import Image

from alpha_unblending import (
    WatermarkModel,
    apply_saved_model_unblending,
    apply_step2_surgical_retouch,
    build_auto_brush_retouch_mask,
    compute_cosine_ghost_maps,
    estimate_watermark_model,
    find_saved_model_for_resolution,
    get_cached_or_disk_model_by_name,
    list_saved_unblend_models,
    load_all_saved_models,
    render_alpha_grayscale_preview,
    render_extracted_watermark_preview,
    render_loss_curve_image,
    render_step2_brush_overlay,
    render_submasks_overlay_preview,
    run_step1_pure_unblending,
    save_watermark_model_npz,
    scan_resolution_groups,
    split_dark_and_text_masks,
    sync_model_active_params,
    try_borrow_sibling_model,
)
from lama_service import (
    INPUT_DIR,
    MASKS_DIR,
    MODELS_DIR,
    OUTPUT_DIR,
    LamaEngine,
    dilate_mask,
    ensure_directories,
    extract_mask_from_editor,
    get_device_description,
    is_already_processed,
    list_images_in_dir,
    list_masks_in_dir,
    list_videos_in_dir,
    load_image_exif_safe,
    load_mask_file,
    resize_mask_nearest,
    resolve_output_path,
    run_inpainting_pipeline,
    save_mask_file,
    save_output_image,
)
from video_service import (
    clean_video_file,
    extract_and_preview_video_watermark,
    probe_video_metadata,
)

AUTO_UNBLEND_CHOICE = "Automático por resolución"


def _unblend_dropdown_choices() -> list[str]:
    return [AUTO_UNBLEND_CHOICE] + list_saved_unblend_models(MODELS_DIR)


def build_header_status() -> str:
    """Genera resumen compacto en vivo del dispositivo y conteo de archivos."""
    in_count = len(list_images_in_dir(INPUT_DIR))
    in_vid_count = len(list_videos_in_dir(INPUT_DIR))
    model_count = len(list_saved_unblend_models(MODELS_DIR))
    out_count = len(list_images_in_dir(OUTPUT_DIR))
    out_vid_count = len(list_videos_in_dir(OUTPUT_DIR))
    device_str = get_device_description()
    return (
        f'<div class="studio-topbar">'
        f'  <div class="studio-brand">'
        f'    <span class="studio-title">LaMa Studio</span>'
        f'    <span class="studio-subtitle">Watermark Cleaner</span>'
        f'  </div>'
        f'  <div class="studio-metrics">'
        f'    <span class="metric-pill metric-device">{device_str}</span>'
        f'    <span class="metric-pill">input: <b>{in_count}</b> fotos · <b>{in_vid_count}</b> vid</span>'
        f'    <span class="metric-pill">models: <b>{model_count}</b></span>'
        f'    <span class="metric-pill">output: <b>{out_count}</b> fotos · <b>{out_vid_count}</b> vid</span>'
        f'  </div>'
        f'</div>'
    )


def _make_safe_editor_value(pil_or_path: Image.Image | str) -> dict:
    """
    Construye siempre el diccionario seguro para gr.ImageEditor con `composite: None`
    para evitar bloqueos del lienzo en Gradio.
    """
    return {"background": pil_or_path, "layers": [], "composite": None}


def _images_look_different(img_a: Image.Image, img_b: Image.Image) -> bool:
    """Detecta si el usuario subió una imagen distinta directamente en el ImageEditor."""
    ratio_a = img_a.width / max(1, img_a.height)
    ratio_b = img_b.width / max(1, img_b.height)
    if abs(ratio_a - ratio_b) > 0.03:
        return True
    thumb_a = np.array(img_a.convert("RGB").resize((48, 48)), dtype=np.float32)
    thumb_b = np.array(img_b.convert("RGB").resize((48, 48)), dtype=np.float32)
    return float(np.mean(np.abs(thumb_a - thumb_b))) > 14.0


def resolve_active_source_image(
    editor_value: dict | None,
    source_state: dict | None,
) -> tuple[Image.Image | None, str]:
    """Obtiene la imagen activa garantizando resolución original completa y rotación EXIF correcta."""
    editor_bg = None
    if isinstance(editor_value, dict) and editor_value.get("background") is not None:
        bg_raw = editor_value["background"]
        if isinstance(bg_raw, Image.Image):
            editor_bg = load_image_exif_safe(bg_raw)
        elif isinstance(bg_raw, np.ndarray):
            editor_bg = load_image_exif_safe(Image.fromarray(bg_raw))
        elif isinstance(bg_raw, str) and Path(bg_raw).exists():
            editor_bg = load_image_exif_safe(bg_raw)

    if source_state and isinstance(source_state.get("image"), Image.Image):
        state_img: Image.Image = source_state["image"]
        state_name: str = source_state.get("name", "imagen")
        if editor_bg is not None and _images_look_different(editor_bg, state_img):
            return editor_bg, "subida_en_editor"
        return state_img, state_name

    if editor_bg is not None:
        return editor_bg, "subida_en_editor"

    return None, ""


# ==============================================================================
# PESTAÑA PRINCIPAL: Flujo Automático (Paso 1 y Paso 2)
# ==============================================================================


def _format_group_choices():
    groups = scan_resolution_groups(INPUT_DIR)
    choices = [(grp.label, key) for key, grp in groups.items()]
    default_key = choices[0][1] if choices else None
    return groups, choices, default_key


def refresh_auto_groups(current_key: str | None):
    load_all_saved_models(MODELS_DIR)
    groups, choices, default_key = _format_group_choices()
    selected_key = current_key if current_key in groups else default_key
    test_files = groups[selected_key].filenames if (selected_key and selected_key in groups) else []
    default_test = test_files[0] if test_files else None

    if not groups:
        info = "Aviso: No se encontraron imágenes en `input/`. Coloca tus fotografías en `input/` y actualiza."
    else:
        grp = groups[selected_key]
        saved_m = find_saved_model_for_resolution(
            grp.width, grp.height, models_dir=MODELS_DIR, group_key=selected_key
        )
        saved_tag = (
            f" (modelo `models/{saved_m.saved_filename}` disponible, γ={saved_m.blend_gamma:.2f})"
            if saved_m is not None
            else " (sin modelo `.npz` aún)"
        )
        info = f"Grupo seleccionado: **{grp.label}**{saved_tag}."

    return (
        gr.update(choices=choices, value=selected_key),
        gr.update(choices=test_files, value=default_test),
        info,
        build_header_status(),
    )


def _format_area_badge_md(cov_pct: float) -> str:
    """Genera el indicador visual del porcentaje de área cubierta y alerta si supera el 8%."""
    if cov_pct > 8.0:
        return (
            f"### Advertencia: Área a retocar: **{cov_pct:.1f}% de la imagen** (> 8%)\n"
            "La sensibilidad está demasiado alta y LaMa podría borrar bordes reales del sujeto. "
            "Sube `umbral_coseno`, reduce `radio_pincel` o desmarca el retoque del logo central."
        )
    if cov_pct == 0.0:
        return "**Área a retocar: 0.0% de la imagen** (No se aplicará LaMa)."
    return f"**Área a retocar: {cov_pct:.1f}% de la imagen**"


def on_select_auto_group(group_key: str | None):
    """
    Al iniciar la app o cambiar de grupo de resolución, si ya existe un modelo `.npz`
    en `models/` para esa resolución lo carga automáticamente y pre-ejecuta el Paso 1
    sobre la primera foto de prueba.
    """
    groups = scan_resolution_groups(INPUT_DIR)
    keep_sliders = (
        gr.update(),
        gr.update(),
        gr.update(),
        gr.update(),
        gr.update(),
        gr.update(),
        gr.update(),
        gr.update(),
        gr.update(),
        gr.update(),
    )
    if not group_key or group_key not in groups:
        return (
            None,
            None,
            None,
            gr.update(choices=[], value=None),
            None,
            None,
            None,
            "",
            None,
            None,
            None,
            None,
            "Selecciona un grupo de resolución válido en `input/`.",
            *keep_sliders,
        )

    grp = groups[group_key]
    default_test = grp.filenames[0] if grp.filenames else None
    saved_model = find_saved_model_for_resolution(
        grp.width, grp.height, models_dir=MODELS_DIR, group_key=group_key
    )

    if saved_model is None:
        msg = (
            f"Grupo **{grp.width} × {grp.height} px** (`{grp.count}` fotos). "
            "Pulsa **1. Calcular / Cargar modelo matemático** para generar `models/unblend_"
            f"{grp.width}x{grp.height}.npz`."
        )
        return (
            None,
            None,
            None,
            gr.update(choices=grp.filenames, value=default_test),
            None,
            None,
            None,
            "",
            None,
            None,
            None,
            None,
            msg,
            *keep_sliders,
        )

    # Normalizar parámetros de versiones anteriores del .npz a los rangos seguros de coseno [0.50, 0.95] y radio [1, 3]
    cos_thr = float(np.clip(saved_model.active_retouch_threshold, 0.50, 0.95))
    if saved_model.active_retouch_threshold < 0.50:
        cos_thr = 0.80
    rad_px = int(np.clip(saved_model.active_retouch_dilate_px, 1, 3))

    thr = float(saved_model.active_threshold)
    alpha_gray = render_alpha_grayscale_preview(saved_model, threshold=thr)
    wm_prev = render_extracted_watermark_preview(saved_model, threshold=thr)
    loss_img = render_loss_curve_image(saved_model.loss_history, saved_model.device_used)

    step1_state = None
    step1_img = None
    orig_img = None
    brush_overlay_pil = None
    area_md = ""
    if default_test:
        orig_img = load_image_exif_safe(INPUT_DIR / default_test)
        step1_img, dark_u8, text_u8, used_sc = run_step1_pure_unblending(
            orig_img,
            saved_model,
            alpha_scale=saved_model.active_alpha_scale,
            dark_boost=saved_model.active_dark_boost,
            threshold=thr,
            feather_px=saved_model.active_feather_px,
            refine_jpg_edges=saved_model.active_refine_jpg,
            auto_tune_photo_alpha=saved_model.active_auto_tune_alpha,
        )
        cos_maps = compute_cosine_ghost_maps(step1_img, saved_model)
        brush_mask = build_auto_brush_retouch_mask(
            step1_img,
            model=saved_model,
            dark_u8=dark_u8,
            text_u8=text_u8,
            cosine_threshold=cos_thr,
            brush_radius_px=rad_px,
            retouch_thin_text=bool(saved_model.active_include_thin_text),
            retouch_logo_ghosts=bool(saved_model.active_retouch_logo_ghosts),
            precomputed_maps=cos_maps,
        )
        brush_overlay_pil = render_step2_brush_overlay(step1_img, brush_mask)
        cov_pct = (float(np.count_nonzero(brush_mask)) / max(1, brush_mask.size)) * 100.0
        area_md = _format_area_badge_md(cov_pct)
        step1_state = {
            "filename": default_test,
            "orig_image": orig_img,
            "step1_image": step1_img,
            "dark_mask": dark_u8,
            "text_mask": text_u8,
            "cosine_maps": cos_maps,
            "used_scale": used_sc,
        }

    submasks_prev = render_submasks_overlay_preview(
        saved_model,
        base_image=orig_img,
        threshold=thr,
        text_dilate_px=1,
        use_lama_on_text=bool(saved_model.active_include_thin_text),
    )

    model_state = {
        "model": saved_model,
        "group_key": group_key,
        "filenames": grp.filenames,
    }
    msg = (
        f"Modelo `models/{saved_model.saved_filename}` ({saved_model.width}×{saved_model.height}) "
        f"— Paso 1 aplicado en `{default_test}`."
    )
    return (
        model_state,
        step1_state,
        None,
        gr.update(choices=grp.filenames, value=default_test),
        step1_img,
        (orig_img, step1_img) if (orig_img is not None and step1_img is not None) else None,
        brush_overlay_pil,
        area_md,
        alpha_gray,
        wm_prev,
        submasks_prev,
        loss_img,
        msg,
        gr.update(value=round(float(saved_model.active_alpha_scale), 2)),
        gr.update(value=round(float(saved_model.active_dark_boost), 2)),
        gr.update(value=round(float(saved_model.active_threshold), 3)),
        gr.update(value=round(float(saved_model.active_feather_px), 2)),
        gr.update(value=bool(saved_model.active_refine_jpg)),
        gr.update(value=bool(saved_model.active_auto_tune_alpha)),
        gr.update(value=bool(saved_model.active_include_thin_text)),
        gr.update(value=bool(saved_model.active_retouch_logo_ghosts)),
        gr.update(value=round(float(cos_thr), 2)),
        gr.update(value=int(rad_px)),
    )


def calculate_or_load_model_cb(
    group_key: str | None,
    test_photo_name: str | None,
    force_recalc: bool,
    adam_iters: int,
    alpha_scale: float,
    dark_boost: float,
    threshold: float,
    feather_px: float,
    refine_jpg: bool,
    auto_tune_alpha: bool,
    include_thin_text: bool,
    retouch_logo_ghosts: bool,
    cosine_threshold: float,
    brush_radius_px: int,
    progress=gr.Progress(),
):
    groups = scan_resolution_groups(INPUT_DIR)
    if not group_key or group_key not in groups:
        raise gr.Error("Selecciona primero un grupo de resolución válido de 'input/'.")

    grp = groups[group_key]
    existing_model = (
        None
        if force_recalc
        else find_saved_model_for_resolution(
            grp.width, grp.height, models_dir=MODELS_DIR, group_key=group_key
        )
    )

    if existing_model is not None:
        model = existing_model
        source_note = f"Modelo reutilizado desde `models/{model.saved_filename}` (γ={model.blend_gamma:.2f})"
    else:
        if grp.count < 2:
            samples_np = [np.array(load_image_exif_safe(INPUT_DIR / fn), dtype=np.uint8) for fn in grp.filenames]
            borrowed = try_borrow_sibling_model(grp.width, grp.height, samples_np, models_dir=MODELS_DIR)
            if borrowed is not None:
                model = borrowed
                model.group_key_tag = group_key if "_m" in group_key else ""
                source_note = f"Modelo adaptado automáticamente de resolución hermana ({model.device_used})"
            else:
                raise gr.Error(
                    f"El grupo {group_key} solo tiene {grp.count} foto y no hay un modelo hermano compatible. "
                    "Se requieren al menos 2 fotos (recomendado: 5–10+ fotos)."
                )
        else:
            t0 = time.perf_counter()
            model = estimate_watermark_model(
                grp.filenames,
                input_dir=INPUT_DIR,
                threshold=float(threshold),
                num_iterations=int(adam_iters),
                group_key_tag=group_key if "_m" in group_key else "",
                progress_cb=lambda frac, desc: progress(frac, desc=desc),
            )
            dt = time.perf_counter() - t0
            source_note = f"Modelo universal optimizado en **{dt:.2f} s** (γ={model.blend_gamma:.2f})"

    sync_model_active_params(
        model,
        alpha_scale=alpha_scale,
        dark_boost=dark_boost,
        threshold=threshold,
        feather_px=feather_px,
        use_lama_text=bool(include_thin_text),
        text_dilate_px=1,
        refine_jpg=refine_jpg,
        auto_tune_alpha=auto_tune_alpha,
        lama_edge_post=False,
    )
    model.active_retouch_threshold = float(cosine_threshold)
    model.active_retouch_dilate_px = int(brush_radius_px)
    model.active_include_thin_text = bool(include_thin_text)
    model.active_retouch_logo_ghosts = bool(retouch_logo_ghosts)
    saved_npz = save_watermark_model_npz(model, models_dir=MODELS_DIR)

    chosen_test = test_photo_name if test_photo_name in grp.filenames else grp.filenames[0]
    orig_img = load_image_exif_safe(INPUT_DIR / chosen_test)

    step1_img, dark_u8, text_u8, used_sc = run_step1_pure_unblending(
        orig_img,
        model,
        alpha_scale=float(alpha_scale),
        dark_boost=float(dark_boost),
        threshold=float(threshold),
        feather_px=float(feather_px),
        refine_jpg_edges=bool(refine_jpg),
        auto_tune_photo_alpha=bool(auto_tune_alpha),
    )
    cos_maps = compute_cosine_ghost_maps(step1_img, model)
    brush_mask = build_auto_brush_retouch_mask(
        step1_img,
        model=model,
        dark_u8=dark_u8,
        text_u8=text_u8,
        cosine_threshold=float(cosine_threshold),
        brush_radius_px=int(brush_radius_px),
        retouch_thin_text=bool(include_thin_text),
        retouch_logo_ghosts=bool(retouch_logo_ghosts),
        precomputed_maps=cos_maps,
    )
    brush_overlay_pil = render_step2_brush_overlay(step1_img, brush_mask)
    cov_pct = (float(np.count_nonzero(brush_mask)) / max(1, brush_mask.size)) * 100.0
    area_md = _format_area_badge_md(cov_pct)

    alpha_gray = render_alpha_grayscale_preview(model, threshold=float(threshold))
    wm_prev = render_extracted_watermark_preview(model, threshold=float(threshold))
    submasks_prev = render_submasks_overlay_preview(
        model,
        base_image=orig_img,
        threshold=float(threshold),
        text_dilate_px=1,
        use_lama_on_text=bool(include_thin_text),
    )
    loss_img = render_loss_curve_image(model.loss_history, model.device_used)

    model_state = {
        "model": model,
        "group_key": group_key,
        "filenames": grp.filenames,
    }
    step1_state = {
        "filename": chosen_test,
        "orig_image": orig_img,
        "step1_image": step1_img,
        "dark_mask": dark_u8,
        "text_mask": text_u8,
        "cosine_maps": cos_maps,
        "used_scale": used_sc,
    }

    msg = (
        f"{source_note} (`models/{saved_npz.name}`, **{model.width} × {model.height} px**) — "
        f"**Paso 1** aplicado a `{chosen_test}`."
    )
    return (
        model_state,
        step1_state,
        None,
        gr.update(choices=grp.filenames, value=chosen_test),
        step1_img,
        None,
        brush_overlay_pil,
        area_md,
        alpha_gray,
        wm_prev,
        submasks_prev,
        loss_img,
        msg,
        gr.update(choices=_unblend_dropdown_choices()),
        build_header_status(),
    )


def apply_step1_single_cb(
    model_state: dict | None,
    test_photo_name: str | None,
    alpha_scale: float,
    dark_boost: float,
    threshold: float,
    feather_px: float,
    refine_jpg: bool,
    auto_tune_alpha: bool,
    include_thin_text: bool,
    retouch_logo_ghosts: bool,
    cosine_threshold: float,
    brush_radius_px: int,
    use_lama_refine: bool = True,
    protect_faces: bool = True,
):
    if not model_state or not isinstance(model_state.get("model"), WatermarkModel):
        raise gr.Error("Primero pulsa '1. Calcular / Cargar modelo matemático'.")

    model: WatermarkModel = model_state["model"]
    filenames: list[str] = model_state.get("filenames", [])
    chosen_test = (
        test_photo_name
        if (test_photo_name in filenames)
        else (filenames[0] if filenames else None)
    )
    if not chosen_test:
        raise gr.Error("Selecciona una foto de prueba del grupo.")

    sync_model_active_params(
        model,
        alpha_scale=alpha_scale,
        dark_boost=dark_boost,
        threshold=threshold,
        feather_px=feather_px,
        use_lama_text=bool(include_thin_text),
        text_dilate_px=1,
        refine_jpg=refine_jpg,
        auto_tune_alpha=auto_tune_alpha,
        lama_edge_post=False,
    )
    model.active_retouch_threshold = float(cosine_threshold)
    model.active_retouch_dilate_px = int(brush_radius_px)
    model.active_include_thin_text = bool(include_thin_text)
    model.active_retouch_logo_ghosts = bool(retouch_logo_ghosts)
    saved_npz = save_watermark_model_npz(model, models_dir=MODELS_DIR)

    t0 = time.perf_counter()
    orig_img = load_image_exif_safe(INPUT_DIR / chosen_test)
    step1_img, dark_u8, text_u8, used_sc = run_step1_pure_unblending(
        orig_img,
        model,
        alpha_scale=float(alpha_scale),
        dark_boost=float(dark_boost),
        threshold=float(threshold),
        feather_px=float(feather_px),
        refine_jpg_edges=bool(refine_jpg),
        auto_tune_photo_alpha=bool(auto_tune_alpha),
    )
    cos_maps = compute_cosine_ghost_maps(step1_img, model)
    brush_mask = build_auto_brush_retouch_mask(
        step1_img,
        model=model,
        dark_u8=dark_u8,
        text_u8=text_u8,
        cosine_threshold=float(cosine_threshold),
        brush_radius_px=int(brush_radius_px),
        retouch_thin_text=bool(include_thin_text),
        retouch_logo_ghosts=bool(retouch_logo_ghosts),
        precomputed_maps=cos_maps,
    )
    brush_overlay_pil = render_step2_brush_overlay(step1_img, brush_mask)
    cov_pct = (float(np.count_nonzero(brush_mask)) / max(1, brush_mask.size)) * 100.0
    area_md = _format_area_badge_md(cov_pct)
    dt_ms = (time.perf_counter() - t0) * 1000.0

    alpha_gray = render_alpha_grayscale_preview(model, threshold=float(threshold))
    wm_prev = render_extracted_watermark_preview(model, threshold=float(threshold))
    submasks_prev = render_submasks_overlay_preview(
        model,
        base_image=orig_img,
        threshold=float(threshold),
        text_dilate_px=1,
        use_lama_on_text=bool(include_thin_text),
    )

    step1_state = {
        "filename": chosen_test,
        "orig_image": orig_img,
        "step1_image": step1_img,
        "dark_mask": dark_u8,
        "text_mask": text_u8,
        "cosine_maps": cos_maps,
        "used_scale": used_sc,
    }
    msg = (
        f"**Paso 1 completado** sobre `{chosen_test}` en **{dt_ms:.0f} ms** "
        f"(`models/{saved_npz.name}`) — Área a retocar: `{cov_pct:.1f}%` de la imagen."
    )
    return (
        step1_state,
        None,
        step1_img,
        (orig_img, step1_img),
        brush_overlay_pil,
        area_md,
        alpha_gray,
        wm_prev,
        submasks_prev,
        msg,
    )


def preview_auto_brush_calibration_cb(
    model_state: dict | None,
    step1_state: dict | None,
    include_thin_text: bool,
    retouch_logo_ghosts: bool,
    cosine_threshold: float,
    brush_radius_px: int,
    use_lama_refine: bool = True,
    protect_faces: bool = True,
):
    if (
        not model_state
        or not isinstance(model_state.get("model"), WatermarkModel)
        or not step1_state
        or not isinstance(step1_state.get("step1_image"), Image.Image)
    ):
        return gr.update(), gr.update(), gr.update()

    model: WatermarkModel = model_state["model"]
    model.active_retouch_threshold = float(cosine_threshold)
    model.active_retouch_dilate_px = int(brush_radius_px)
    model.active_include_thin_text = bool(include_thin_text)
    model.active_retouch_logo_ghosts = bool(retouch_logo_ghosts)
    save_watermark_model_npz(model, models_dir=MODELS_DIR)

    step1_img: Image.Image = step1_state["step1_image"]
    dark_u8: np.ndarray = step1_state["dark_mask"]
    text_u8: np.ndarray = step1_state["text_mask"]
    cos_maps = step1_state.get("cosine_maps")

    brush_mask = build_auto_brush_retouch_mask(
        step1_img,
        model=model,
        dark_u8=dark_u8,
        text_u8=text_u8,
        cosine_threshold=float(cosine_threshold),
        brush_radius_px=int(brush_radius_px),
        retouch_thin_text=bool(include_thin_text),
        retouch_logo_ghosts=bool(retouch_logo_ghosts),
        precomputed_maps=cos_maps,
    )
    overlay_pil = render_step2_brush_overlay(step1_img, brush_mask)
    cov_pct = (float(np.count_nonzero(brush_mask)) / max(1, brush_mask.size)) * 100.0
    area_md = _format_area_badge_md(cov_pct)
    fname = step1_state.get("filename", "foto")

    if cov_pct > 8.0:
        msg = (
            f"**Sensibilidad demasiado alta en `{fname}`** (`{cov_pct:.1f}% > 8%`): "
            "Sube `umbral_coseno` o reduce `radio_pincel` para no afectar al sujeto."
        )
    elif cov_pct == 0.0:
        msg = f"**Área a retocar: 0.0% de la imagen** en `{fname}` — No se aplicará LaMa."
    else:
        msg = (
            f"**Vista previa actualizada** en `{fname}` — Área a retocar: `{cov_pct:.1f}% de la imagen` "
            f"(`textos={'Sí' if include_thin_text else 'No'}`, `fantasmas logo={'Sí' if retouch_logo_ghosts else 'No'}`)."
        )
    return overlay_pil, area_md, msg


def apply_step2_auto_retouch_cb(
    model_state: dict | None,
    step1_state: dict | None,
    test_photo_name: str | None,
    alpha_scale: float,
    dark_boost: float,
    threshold: float,
    feather_px: float,
    refine_jpg: bool,
    auto_tune_alpha: bool,
    include_thin_text: bool,
    retouch_logo_ghosts: bool,
    cosine_threshold: float,
    brush_radius_px: int,
    use_lama_refine: bool = True,
    protect_faces: bool = True,
):
    if not model_state or not isinstance(model_state.get("model"), WatermarkModel):
        raise gr.Error("Primero pulsa '1. Calcular / Cargar modelo matemático'.")

    model: WatermarkModel = model_state["model"]
    filenames: list[str] = model_state.get("filenames", [])
    chosen_test = (
        test_photo_name
        if (test_photo_name in filenames)
        else (filenames[0] if filenames else None)
    )
    if not chosen_test:
        raise gr.Error("Selecciona una foto de prueba del grupo.")

    model.active_retouch_threshold = float(cosine_threshold)
    model.active_retouch_dilate_px = int(brush_radius_px)
    model.active_include_thin_text = bool(include_thin_text)
    model.active_retouch_logo_ghosts = bool(retouch_logo_ghosts)
    save_watermark_model_npz(model, models_dir=MODELS_DIR)

    if (
        not step1_state
        or not isinstance(step1_state.get("step1_image"), Image.Image)
        or step1_state.get("filename") != chosen_test
    ):
        orig_img = load_image_exif_safe(INPUT_DIR / chosen_test)
        step1_img, dark_u8, text_u8, used_sc = run_step1_pure_unblending(
            orig_img,
            model,
            alpha_scale=float(alpha_scale),
            dark_boost=float(dark_boost),
            threshold=float(threshold),
            feather_px=float(feather_px),
            refine_jpg_edges=bool(refine_jpg),
            auto_tune_photo_alpha=bool(auto_tune_alpha),
        )
        cos_maps = compute_cosine_ghost_maps(step1_img, model)
        step1_state = {
            "filename": chosen_test,
            "orig_image": orig_img,
            "step1_image": step1_img,
            "dark_mask": dark_u8,
            "text_mask": text_u8,
            "cosine_maps": cos_maps,
            "used_scale": used_sc,
        }
    else:
        step1_img = step1_state["step1_image"]
        dark_u8 = step1_state["dark_mask"]
        text_u8 = step1_state["text_mask"]
        cos_maps = step1_state.get("cosine_maps")

    t0 = time.perf_counter()
    final_pil, red_overlay_pil, cov_pct, lama_ran = apply_step2_surgical_retouch(
        step1_img,
        model,
        dark_u8=dark_u8,
        text_u8=text_u8,
        retouch_threshold=float(cosine_threshold),
        retouch_dilate_px=int(brush_radius_px),
        include_thin_text=bool(include_thin_text),
        retouch_logo_ghosts=bool(retouch_logo_ghosts),
        precomputed_maps=cos_maps,
        protect_faces=bool(protect_faces),
        use_lama_refinement=bool(use_lama_refine),
    )
    dt = time.perf_counter() - t0
    area_md = _format_area_badge_md(cov_pct)

    step2_state = {
        "filename": chosen_test,
        "final_image": final_pil,
    }
    if not lama_ran:
        msg = (
            f"**Paso 1 dejó `{chosen_test}` impecable** (máscara vacía `0.0%`) — "
            "No se ejecutó LaMa y se conserva la imagen del Paso 1 intacta."
        )
    else:
        warn_s = " Aviso: (>8%, revisa sensibilidad)" if cov_pct > 8.0 else ""
        msg = (
            f"**Paso 2 completado** sobre `{chosen_test}` en **{dt:.2f} s** — "
            f"Área a retocar: `{cov_pct:.1f}% de la imagen`{warn_s}."
        )
    orig_for_compare = step1_state.get("orig_image") if isinstance(step1_state, dict) else None
    compare_left = orig_for_compare if isinstance(orig_for_compare, Image.Image) else step1_img
    return (
        step1_state,
        step2_state,
        step1_img,
        (compare_left, final_pil),
        red_overlay_pil,
        area_md,
        msg,
    )


def save_single_auto_photo_cb(
    step2_state: dict | None,
    step1_state: dict | None,
    output_format: str,
):
    """Guarda en output/ la foto procesada actual respetando el nombre y resolución originales."""
    if step2_state and isinstance(step2_state.get("final_image"), Image.Image):
        img_to_save: Image.Image = step2_state["final_image"]
        fname: str = step2_state["filename"]
        stage = "Paso 1 + Paso 2 (Final)"
    elif step1_state and isinstance(step1_state.get("step1_image"), Image.Image):
        img_to_save = step1_state["step1_image"]
        fname = step1_state["filename"]
        stage = "Paso 1 (Solo Unblending)"
    else:
        raise gr.Error("Ejecuta primero el Paso 1 y el Paso 2 sobre una foto de prueba antes de guardar.")

    in_path = INPUT_DIR / fname
    out_path = resolve_output_path(in_path, OUTPUT_DIR, output_format)
    save_output_image(img_to_save, out_path, fmt_choice=output_format)

    out_files = list_images_in_dir(OUTPUT_DIR)
    w, h = img_to_save.size
    msg = f"Foto guardada en `output/{out_path.name}` (**{w} × {h} px**, {stage}, `{output_format}`)."
    gr.Info(f"Guardado: output/{out_path.name}")
    return (
        msg,
        gr.update(choices=out_files, value=out_path.name),
        build_header_status(),
    )


def run_auto_two_step_group_batch_cb(
    model_state: dict | None,
    group_key: str | None,
    alpha_scale: float,
    dark_boost: float,
    threshold: float,
    feather_px: float,
    refine_jpg: bool,
    auto_tune_alpha: bool,
    include_thin_text: bool,
    retouch_logo_ghosts: bool,
    cosine_threshold: float,
    brush_radius_px: int,
    skip_existing: bool,
    output_format: str,
    use_lama_refine: bool = True,
    protect_faces: bool = True,
    progress=gr.Progress(),
) -> Generator[tuple[str, dict, str], None, None]:
    groups = scan_resolution_groups(INPUT_DIR)
    if not group_key or group_key not in groups:
        raise gr.Error("Selecciona un grupo de resolución válido de 'input/'.")

    grp = groups[group_key]
    model: WatermarkModel | None = None
    if (
        model_state
        and isinstance(model_state.get("model"), WatermarkModel)
        and model_state.get("group_key") == group_key
    ):
        model = model_state["model"]
    else:
        model = find_saved_model_for_resolution(
            grp.width, grp.height, models_dir=MODELS_DIR, group_key=group_key
        )

    if model is None:
        raise gr.Error(
            f"Primero pulsa '1. Calcular / Cargar modelo matemático' para el grupo {grp.width}×{grp.height}."
        )

    sync_model_active_params(
        model,
        alpha_scale=alpha_scale,
        dark_boost=dark_boost,
        threshold=threshold,
        feather_px=feather_px,
        use_lama_text=bool(include_thin_text),
        text_dilate_px=1,
        refine_jpg=refine_jpg,
        auto_tune_alpha=auto_tune_alpha,
        lama_edge_post=False,
    )
    model.active_retouch_threshold = float(cosine_threshold)
    model.active_retouch_dilate_px = int(brush_radius_px)
    model.active_include_thin_text = bool(include_thin_text)
    model.active_retouch_logo_ghosts = bool(retouch_logo_ghosts)
    save_watermark_model_npz(model, models_dir=MODELS_DIR)

    dark_u8_base, text_u8_base, _ = split_dark_and_text_masks(
        model, threshold=float(threshold), text_dilate_px=1
    )

    filenames = grp.filenames
    total = len(filenames)
    logs: list[str] = [
        f"=== Lote Automático (Paso 1 + Paso 2 Similitud Coseno) — Grupo {grp.width}×{grp.height} ({total} fotos) ===",
        f"Paso 1: alpha_scale={alpha_scale:.2f}, boost={dark_boost:.2f}, umbral={threshold:.3f}, feather={feather_px:.2f}px, auto_tune={auto_tune_alpha}",
        f"Paso 2: textos_finos={'Sí (1-2px)' if include_thin_text else 'No'} | fantasmas_logo={'Sí (cos>' + f'{cosine_threshold:.2f}, r={int(brush_radius_px)}px)' if retouch_logo_ghosts else 'No'} | Formato: {output_format}",
        "-" * 90,
    ]
    yield "\n".join(logs), gr.update(), build_header_status()

    processed_count = 0
    lama_used_count = 0
    spotless_skip_lama_count = 0
    skipped_count = 0
    error_count = 0
    t_start = time.perf_counter()

    for idx, fname in enumerate(filenames):
        progress((idx, total), desc=f"Paso 1 + Paso 2 ({idx + 1}/{total}): {fname}")
        in_path = INPUT_DIR / fname

        if skip_existing:
            existing = is_already_processed(in_path, OUTPUT_DIR, output_format)
            if existing is not None:
                skipped_count += 1
                logs.append(f"[{idx + 1}/{total}] OMITIDA: {fname} (ya existe output/{existing.name})")
                yield "\n".join(logs), gr.update(), build_header_status()
                continue

        try:
            t_img = time.perf_counter()
            orig_img = load_image_exif_safe(in_path)

            step1_img, _, _, used_sc = run_step1_pure_unblending(
                orig_img,
                model,
                alpha_scale=float(alpha_scale),
                dark_boost=float(dark_boost),
                threshold=float(threshold),
                feather_px=float(feather_px),
                refine_jpg_edges=bool(refine_jpg),
                auto_tune_photo_alpha=bool(auto_tune_alpha),
            )
            final_img, _, cov_pct, lama_ran = apply_step2_surgical_retouch(
                step1_img,
                model,
                dark_u8=dark_u8_base,
                text_u8=text_u8_base,
                retouch_threshold=float(cosine_threshold),
                retouch_dilate_px=int(brush_radius_px),
                include_thin_text=bool(include_thin_text),
                retouch_logo_ghosts=bool(retouch_logo_ghosts),
                protect_faces=bool(protect_faces),
                use_lama_refinement=bool(use_lama_refine),
            )
            if lama_ran:
                lama_used_count += 1
                warn_tag = " [Aviso: >8%]" if cov_pct > 8.0 else ""
                s2_note = f"área LaMa={cov_pct:.1f}%{warn_tag}"
            else:
                spotless_skip_lama_count += 1
                s2_note = "Paso 1 impecable (LaMa omitido)"

            out_path = resolve_output_path(in_path, OUTPUT_DIR, output_format)
            save_output_image(final_img, out_path, fmt_choice=output_format)

            dt = time.perf_counter() - t_img
            processed_count += 1
            logs.append(
                f"[{idx + 1}/{total}] OK: {fname} -> output/{out_path.name} "
                f"(α_eff={used_sc:.3f}, {s2_note}) [{dt:.2f}s]"
            )
        except Exception as exc:
            error_count += 1
            logs.append(f"[{idx + 1}/{total}] ERROR en {fname}: {exc}")

        yield "\n".join(logs), gr.update(), build_header_status()

    progress((total, total), desc="Grupo completado")
    total_dt = time.perf_counter() - t_start
    logs.append("-" * 90)
    logs.append(
        f"=== Lote completado en {total_dt:.2f}s | Procesadas: {processed_count} "
        f"(con LaMa: {lama_used_count}, sin LaMa: {spotless_skip_lama_count}) | "
        f"Omitidas: {skipped_count} | Errores: {error_count} ==="
    )

    out_files = list_images_in_dir(OUTPUT_DIR)
    default_out = out_files[0] if out_files else None
    yield "\n".join(logs), gr.update(choices=out_files, value=default_out), build_header_status()


def run_auto_all_groups_global_batch_cb(
    alpha_scale: float,
    dark_boost: float,
    threshold: float,
    feather_px: float,
    refine_jpg: bool,
    auto_tune_alpha: bool,
    include_thin_text: bool,
    retouch_logo_ghosts: bool,
    cosine_threshold: float,
    brush_radius_px: int,
    adam_iters: int,
    skip_existing: bool,
    output_format: str,
    use_lama_refine: bool = True,
    protect_faces: bool = True,
    progress=gr.Progress(),
) -> Generator[tuple[str, dict, str], None, None]:
    """
    Flujo Global de 1 Clic: recorre TODOS los grupos de resolución y sub-agencias en `input/`,
    reutiliza o calcula automáticamente el modelo `.npz` de cada grupo (incluyendo préstamo
    entre resoluciones hermanas para grupos pequeños) y limpia todas las fotografías en `output/`.
    """
    load_all_saved_models(MODELS_DIR)
    groups = scan_resolution_groups(INPUT_DIR, detect_subclusters=True)
    if not groups:
        yield "Aviso: No se encontraron fotografías en `input/`.", gr.update(), build_header_status()
        return

    total_photos = sum(g.count for g in groups.values())
    logs: list[str] = [
        f"=== Lote Global Automático (Todos los Grupos y Marcas en input/) — {len(groups)} grupo(s), {total_photos} fotos ===",
        f"Formato de salida: {output_format} | Omitir existentes: {'Sí' if skip_existing else 'No'}",
        "-" * 92,
    ]
    yield "\n".join(logs), gr.update(), build_header_status()

    global_done = 0
    processed_count = 0
    skipped_count = 0
    isolated_omitted = 0
    error_count = 0
    t_global = time.perf_counter()

    for g_idx, (gk, grp) in enumerate(groups.items(), start=1):
        logs.append(f"\n▶ Grupo [{g_idx}/{len(groups)}] {grp.label}")
        if grp.clean_excluded:
            logs.append(
                f"   Detectadas {len(grp.clean_excluded)} foto(s) sin marca repetitiva en esta resolución (omitidas para no alterarlas): {', '.join(grp.clean_excluded[:5])}"
            )
        yield "\n".join(logs), gr.update(), build_header_status()

        model = find_saved_model_for_resolution(
            grp.width, grp.height, models_dir=MODELS_DIR, group_key=gk
        )
        if model is None:
            if grp.count < 2:
                samples_np = [np.array(load_image_exif_safe(INPUT_DIR / fn), dtype=np.uint8) for fn in grp.filenames]
                model = try_borrow_sibling_model(grp.width, grp.height, samples_np, models_dir=MODELS_DIR)
                if model is None:
                    try:
                        model = estimate_watermark_model(
                            grp.filenames,
                            input_dir=INPUT_DIR,
                            threshold=float(threshold),
                            num_iterations=int(adam_iters),
                            group_key_tag=gk if "_m" in gk else "",
                        )
                    except ValueError:
                        model = None
                if model is not None:
                    model.group_key_tag = gk if "_m" in gk else ""
                    save_watermark_model_npz(model, models_dir=MODELS_DIR)
                    logs.append(f"   Modelo hermano adaptado para {gk} ({model.device_used}).")
                else:
                    isolated_omitted += grp.count
                    global_done += grp.count
                    logs.append(
                        f"   AVISO: {grp.filenames[0]} ({grp.width}×{grp.height}) es una foto aislada sin grupo ni modelo hermano; omitida para retoque manual."
                    )
                    yield "\n".join(logs), gr.update(), build_header_status()
                    continue
            else:
                logs.append(f"   Calculando modelo universal Adam para {gk} ({grp.count} fotos)...")
                yield "\n".join(logs), gr.update(), build_header_status()
                model = estimate_watermark_model(
                    grp.filenames,
                    input_dir=INPUT_DIR,
                    threshold=float(threshold),
                    num_iterations=int(adam_iters),
                    group_key_tag=gk if "_m" in gk else "",
                )
                saved_p = save_watermark_model_npz(model, models_dir=MODELS_DIR)
                logs.append(f"   Modelo guardado en models/{saved_p.name} (γ={model.blend_gamma:.2f}).")

        dark_u8_base, text_u8_base, _ = split_dark_and_text_masks(
            model, threshold=float(threshold), text_dilate_px=1
        )

        for fname in grp.filenames:
            progress((global_done, total_photos), desc=f"[{gk}] {fname} ({global_done + 1}/{total_photos})")
            global_done += 1
            in_path = INPUT_DIR / fname

            if skip_existing:
                existing = is_already_processed(in_path, OUTPUT_DIR, output_format)
                if existing is not None:
                    skipped_count += 1
                    logs.append(f"   OMITIDA: {fname} (ya existe output/{existing.name})")
                    yield "\n".join(logs), gr.update(), build_header_status()
                    continue

            try:
                t_i = time.perf_counter()
                orig_img = load_image_exif_safe(in_path)
                s1_img, _, _, _ = run_step1_pure_unblending(
                    orig_img,
                    model,
                    alpha_scale=float(alpha_scale),
                    dark_boost=float(dark_boost),
                    threshold=float(threshold),
                    feather_px=float(feather_px),
                    refine_jpg_edges=bool(refine_jpg),
                    auto_tune_photo_alpha=bool(auto_tune_alpha),
                )
                final_img, _, cov_pct, lama_ran = apply_step2_surgical_retouch(
                    s1_img,
                    model,
                    dark_u8=dark_u8_base,
                    text_u8=text_u8_base,
                    retouch_threshold=float(cosine_threshold),
                    retouch_dilate_px=int(brush_radius_px),
                    include_thin_text=bool(include_thin_text),
                    retouch_logo_ghosts=bool(retouch_logo_ghosts),
                    protect_faces=bool(protect_faces),
                    use_lama_refinement=bool(use_lama_refine),
                )
                out_path = resolve_output_path(in_path, OUTPUT_DIR, output_format)
                save_output_image(final_img, out_path, fmt_choice=output_format)
                dt = time.perf_counter() - t_i
                processed_count += 1
                s2_tag = f"LaMa={cov_pct:.1f}%" if lama_ran else "Solo Paso 1"
                logs.append(f"   {fname} -> output/{out_path.name} ({s2_tag}) [{dt:.2f}s]")
            except Exception as exc:
                error_count += 1
                logs.append(f"   ERROR en {fname}: {exc}")

            yield "\n".join(logs), gr.update(), build_header_status()

    progress((total_photos, total_photos), desc="Lote global finalizado")
    dt_all = time.perf_counter() - t_global
    logs.append("-" * 92)
    logs.append(
        f"=== Lote Global completado en {dt_all:.1f}s | Procesadas: {processed_count} | "
        f"Omitidas existentes: {skipped_count} | Aisladas sin grupo: {isolated_omitted} | Errores: {error_count} ==="
    )
    out_files = list_images_in_dir(OUTPUT_DIR)
    default_out = out_files[0] if out_files else None
    yield "\n".join(logs), gr.update(choices=out_files, value=default_out), build_header_status()


# ==============================================================================
# PESTAÑA 2: Limpieza Universal de Videos (Paso 1 + Paso 2 Anti-Flicker + Audio)
# ==============================================================================


def refresh_video_inputs_cb(current_vid: str | None):
    vids = list_videos_in_dir(INPUT_DIR)
    sel = current_vid if current_vid in vids else (vids[0] if vids else None)
    if not vids:
        msg = "Coloca tus videos (`.mp4`, `.mov`, `.mkv`, `.avi`, `.webm`) en `input/` o sube uno directamente."
    else:
        meta = probe_video_metadata(INPUT_DIR / sel)
        aud = "con audio" if meta.has_audio else "sin audio"
        msg = (
            f"Video seleccionado: **`{sel}`** (**{meta.width} × {meta.height} px**, "
            f"`{meta.fps:.2f} FPS`, `{meta.frame_count}` cuadros, `{meta.duration_s:.1f} s`, {aud})."
        )
    return gr.update(choices=vids, value=sel), msg, build_header_status()


def on_upload_video_cb(uploaded_file: str | None):
    if not uploaded_file:
        return gr.update(), "No se seleccionó ningún archivo de video.", build_header_status()
    src = Path(uploaded_file)
    INPUT_DIR.mkdir(parents=True, exist_ok=True)
    dst = INPUT_DIR / src.name
    if src.resolve() != dst.resolve():
        shutil.copy2(src, dst)
    vids = list_videos_in_dir(INPUT_DIR)
    meta = probe_video_metadata(dst)
    aud = "con audio" if meta.has_audio else "sin audio"
    msg = (
        f"Video `{dst.name}` copiado a `input/` (**{meta.width} × {meta.height} px**, "
        f"`{meta.fps:.2f} FPS`, `{meta.frame_count}` cuadros, {aud})."
    )
    return gr.update(choices=vids, value=dst.name), msg, build_header_status()


def preview_video_watermark_cb(
    video_name: str | None,
    force_recalc: bool,
    alpha_scale: float,
    dark_boost: float,
    threshold: float,
    feather_px: float,
    include_thin_text: bool,
    retouch_logo_ghosts: bool,
    cosine_threshold: float,
    brush_radius_px: int,
    progress=gr.Progress(),
):
    if not video_name:
        raise gr.Error("Selecciona o sube primero un video en 'input/'.")
    vpath = INPUT_DIR / video_name
    if not vpath.exists():
        raise gr.Error(f"No existe el video: input/{video_name}")

    t0 = time.perf_counter()
    model, meta, orig_pil, s1_pil, red_pil, s2_pil, cov_pct = extract_and_preview_video_watermark(
        vpath,
        force_recalc=bool(force_recalc),
        threshold=float(threshold),
        num_iterations=200,
        alpha_scale=float(alpha_scale),
        dark_boost=float(dark_boost),
        feather_px=float(feather_px),
        include_thin_text=bool(include_thin_text),
        retouch_logo_ghosts=bool(retouch_logo_ghosts),
        cosine_threshold=float(cosine_threshold),
        brush_radius_px=int(brush_radius_px),
        models_dir=MODELS_DIR,
        progress_cb=lambda f, d: progress(f, desc=d),
    )
    dt = time.perf_counter() - t0
    vid_state = {"video_name": video_name, "model": model}
    msg = (
        f"**Marca de video extraída en {dt:.1f} s** (`models/{model.saved_filename}`, γ={model.blend_gamma:.2f}) — "
        f"**{meta.width} × {meta.height} px** @ `{meta.fps:.2f} FPS` | "
        f"Área Paso 2 en frame de muestra: **`{cov_pct:.2f}%`**."
    )
    return vid_state, s1_pil, red_pil, (orig_pil, s2_pil), msg, build_header_status()


def run_single_video_clean_cb(
    vid_state: dict | None,
    video_name: str | None,
    video_mode_label: str,
    temporal_stab: bool,
    alpha_scale: float,
    dark_boost: float,
    threshold: float,
    feather_px: float,
    include_thin_text: bool,
    retouch_logo_ghosts: bool,
    cosine_threshold: float,
    brush_radius_px: int,
    progress=gr.Progress(),
):
    if not video_name:
        raise gr.Error("Selecciona un video de 'input/' primero.")
    vpath = INPUT_DIR / video_name
    if not vpath.exists():
        raise gr.Error(f"No se encontró input/{video_name}")

    cached_model = None
    if vid_state and vid_state.get("video_name") == video_name:
        cached_model = vid_state.get("model")

    mode_code = "step1_only" if "Solo Paso 1" in video_mode_label else "two_step_antiflicker"
    out_path = OUTPUT_DIR / f"{vpath.stem}.mp4"

    stats = clean_video_file(
        vpath,
        output_path=out_path,
        model=cached_model,
        mode=mode_code,
        alpha_scale=float(alpha_scale),
        dark_boost=float(dark_boost),
        threshold=float(threshold),
        feather_px=float(feather_px),
        include_thin_text=bool(include_thin_text),
        retouch_logo_ghosts=bool(retouch_logo_ghosts),
        cosine_threshold=float(cosine_threshold),
        brush_radius_px=int(brush_radius_px),
        temporal_stabilization=bool(temporal_stab),
        models_dir=MODELS_DIR,
        progress_cb=lambda f, d: progress(f, desc=d),
    )
    aud_note = "Audio original conservado" if stats["audio_preserved"] else "Sin pista de audio"
    summary = (
        f"**Video limpio guardado en `output/{out_path.name}`** — "
        f"`{stats['frames_processed']}` cuadros (**{stats['width']}×{stats['height']}** @ `{stats['fps']} FPS`), "
        f"área media LaMa `{stats['avg_mask_pct']}%`, {aud_note}, tiempo total **{stats['elapsed_seconds']} s**."
    )
    log_line = (
        f"OK: {video_name} -> output/{out_path.name} | "
        f"frames={stats['frames_processed']} | LaMa_frames={stats['lama_frames']} | "
        f"avg_mask={stats['avg_mask_pct']}% | audio={stats['audio_preserved']} | {stats['elapsed_seconds']}s"
    )
    return str(out_path), summary, log_line, build_header_status()


def run_all_videos_batch_cb(
    video_mode_label: str,
    temporal_stab: bool,
    skip_existing: bool,
    alpha_scale: float,
    dark_boost: float,
    threshold: float,
    feather_px: float,
    include_thin_text: bool,
    retouch_logo_ghosts: bool,
    cosine_threshold: float,
    brush_radius_px: int,
    progress=gr.Progress(),
) -> Generator[tuple[str | None, str, str], None, None]:
    vids = list_videos_in_dir(INPUT_DIR)
    if not vids:
        yield None, "Aviso: No hay archivos de video en `input/`.", build_header_status()
        return

    mode_code = "step1_only" if "Solo Paso 1" in video_mode_label else "two_step_antiflicker"
    logs = [
        f"=== Lote de Videos en input/ ({len(vids)} video(s)) | Modo: {video_mode_label} ===",
        "-" * 88,
    ]
    yield None, "\n".join(logs), build_header_status()

    last_out: str | None = None
    for idx, vname in enumerate(vids, start=1):
        in_p = INPUT_DIR / vname
        out_p = OUTPUT_DIR / f"{in_p.stem}.mp4"
        if skip_existing and out_p.exists():
            logs.append(f"[{idx}/{len(vids)}] OMITIDO: {vname} (ya existe output/{out_p.name})")
            last_out = str(out_p)
            yield last_out, "\n".join(logs), build_header_status()
            continue

        try:
            stats = clean_video_file(
                in_p,
                output_path=out_p,
                model=None,
                mode=mode_code,
                alpha_scale=float(alpha_scale),
                dark_boost=float(dark_boost),
                threshold=float(threshold),
                feather_px=float(feather_px),
                include_thin_text=bool(include_thin_text),
                retouch_logo_ghosts=bool(retouch_logo_ghosts),
                cosine_threshold=float(cosine_threshold),
                brush_radius_px=int(brush_radius_px),
                temporal_stabilization=bool(temporal_stab),
                models_dir=MODELS_DIR,
                progress_cb=lambda f, d, i=idx, tot=len(vids): progress(
                    ((i - 1) + f) / tot, desc=f"[Video {i}/{tot}] {d}"
                ),
            )
            last_out = str(out_p)
            logs.append(
                f"[{idx}/{len(vids)}] OK: {vname} -> output/{out_p.name} "
                f"({stats['frames_processed']} frames, máscara={stats['avg_mask_pct']}%, "
                f"audio={'Sí' if stats['audio_preserved'] else 'No'}) [{stats['elapsed_seconds']}s]"
            )
        except Exception as exc:
            logs.append(f"[{idx}/{len(vids)}] ERROR en {vname}: {exc}")

        yield last_out, "\n".join(logs), build_header_status()

    logs.append("-" * 88)
    logs.append("=== Lote de videos finalizado ===")
    yield last_out, "\n".join(logs), build_header_status()


# ==============================================================================
# Callbacks Extra 1: Retoque manual (pincel) sobre output/
# ==============================================================================


def refresh_retouch_outputs(current_val: str | None):
    files = list_images_in_dir(OUTPUT_DIR)
    selected = current_val if current_val in files else None
    return gr.update(choices=files, value=selected), build_header_status()


def load_from_output_dropdown(filename: str | None):
    if not filename:
        return None, None, None, None, "Selecciona una imagen de `output/` en el desplegable para retocarla."
    path = OUTPUT_DIR / filename
    if not path.exists():
        raise gr.Error(f"No se encontró el archivo: output/{filename}")

    img = load_image_exif_safe(path)
    w, h = img.size
    # Siempre composite: None para evitar congelamiento de gr.ImageEditor
    editor_payload = _make_safe_editor_value(img)
    state = {"image": img, "name": filename, "path": str(path)}
    msg = (
        f"Imagen `output/{filename}` cargada (**{w} × {h} px**). "
        "Pinta únicamente los detalles puntuales a corregir (ropa, dorsales, bordes)."
    )
    return editor_payload, state, None, None, msg


def preview_retouch(
    editor_value: dict | None,
    retouch_state: dict | None,
    dilate_px: int,
):
    if not retouch_state or not isinstance(retouch_state.get("image"), Image.Image):
        raise gr.Error("Primero selecciona una imagen procesada desde 'output/'.")

    base_img: Image.Image = retouch_state["image"]
    fname: str = retouch_state["name"]

    raw_mask = extract_mask_from_editor(editor_value, target_size=base_img.size)
    if raw_mask is None or not np.any(raw_mask):
        raise gr.Error("Pinta con el pincel sobre los detalles que quieras retocar.")

    t0 = time.perf_counter()
    retouched_img, _ = run_inpainting_pipeline(base_img, raw_mask, dilate_px=int(dilate_px))
    dt = time.perf_counter() - t0

    msg = (
        f"Previsualización lista para `output/{fname}` en **{dt:.2f} s**. "
        "Haz clic en **Ejecutar LaMa y sobrescribir en output/** para guardar este resultado."
    )
    return (base_img, retouched_img), retouched_img, msg


def execute_and_overwrite_retouch(
    editor_value: dict | None,
    retouch_state: dict | None,
    preview_cached: Image.Image | None,
    dilate_px: int,
):
    if not retouch_state or not isinstance(retouch_state.get("image"), Image.Image):
        raise gr.Error("Primero selecciona una imagen procesada desde 'output/'.")

    base_img: Image.Image = retouch_state["image"]
    fname: str = retouch_state["name"]
    out_path = OUTPUT_DIR / fname

    raw_mask = extract_mask_from_editor(editor_value, target_size=base_img.size)

    if raw_mask is not None and np.any(raw_mask):
        t0 = time.perf_counter()
        final_img, _ = run_inpainting_pipeline(base_img, raw_mask, dilate_px=int(dilate_px))
        dt_note = f" (LaMa ejecutado en {time.perf_counter() - t0:.2f} s)"
    elif isinstance(preview_cached, Image.Image):
        final_img = preview_cached
        dt_note = " (usando última previsualización)"
    else:
        raise gr.Error("Pinta sobre las zonas a retocar antes de ejecutar y guardar.")

    save_output_image(final_img, out_path, fmt_choice=None)

    new_editor_payload = _make_safe_editor_value(final_img)
    new_state = {"image": final_img, "name": fname, "path": str(out_path)}
    w, h = final_img.size
    msg = (
        f"Versión final guardada y sobrescrita en `output/{fname}` (**{w} × {h} px**){dt_note}. "
        "El editor se actualizó con la imagen limpia por si deseas otro toque puntual."
    )
    gr.Info(f"Guardado: output/{fname}")
    return (
        new_editor_payload,
        new_state,
        (base_img, final_img),
        None,
        msg,
        build_header_status(),
    )


# ==============================================================================
# Callbacks Extra 2: Crear plantilla manual
# ==============================================================================


def _get_folder_by_choice(folder_choice: str) -> Path:
    return OUTPUT_DIR if "output" in folder_choice.lower() else INPUT_DIR


def refresh_template_folder_photos(folder_choice: str, current_val: str | None):
    folder = _get_folder_by_choice(folder_choice)
    files = list_images_in_dir(folder)
    selected = current_val if current_val in files else None
    return gr.update(choices=files, value=selected), build_header_status()


def load_for_template_dropdown(folder_choice: str, filename: str | None):
    if not filename:
        return None, None, "Selecciona una foto de la lista desplegable para pintar la plantilla."
    folder = _get_folder_by_choice(folder_choice)
    path = folder / filename
    if not path.exists():
        raise gr.Error(f"No se encontró el archivo: {path}")

    img = load_image_exif_safe(path)
    w, h = img.size
    orient = "Vertical" if h >= w else "Horizontal"
    editor_payload = _make_safe_editor_value(img)
    state = {"image": img, "name": filename, "path": str(path)}
    msg = f"Foto `{folder.name}/{filename}` cargada — Resolución: **{w} × {h} px** ({orient}). Pinta sobre la marca."
    return editor_payload, state, msg


def load_from_manual_upload(uploaded_filepath: str | None):
    if not uploaded_filepath:
        return gr.update(), gr.update(), gr.update(), "No se seleccionó ningún archivo."
    p = Path(uploaded_filepath)
    img = load_image_exif_safe(p)
    w, h = img.size
    orient = "Vertical" if h >= w else "Horizontal"
    editor_payload = _make_safe_editor_value(img)
    state = {"image": img, "name": p.name, "path": str(p)}
    msg = f"Foto subida manualmente (`{p.name}`) — Resolución: **{w} × {h} px** ({orient}). Pinta sobre la marca."
    return gr.update(value=None), editor_payload, state, msg


def test_mask_on_single_photo(
    editor_value: dict | None,
    source_state: dict | None,
    dilate_px: int,
):
    img, name = resolve_active_source_image(editor_value, source_state)
    if img is None:
        raise gr.Error("Primero selecciona una fotografía del desplegable o sube una manualmente.")

    raw_mask = extract_mask_from_editor(editor_value, target_size=img.size)
    if raw_mask is None or not np.any(raw_mask):
        raise gr.Error("No has pintado ninguna zona en el editor. Usa el pincel sobre la marca.")

    t0 = time.perf_counter()
    cleaned_img, applied_mask = run_inpainting_pipeline(img, raw_mask, dilate_px=int(dilate_px))
    elapsed = time.perf_counter() - t0

    mask_preview = Image.fromarray(applied_mask, mode="L")
    covered_pct = (float(np.count_nonzero(applied_mask)) / applied_mask.size) * 100.0
    w, h = img.size
    status = (
        f"Prueba completada sobre `{name}` (**{w} × {h} px**) en **{elapsed:.2f} s** — "
        f"Dilatación: `{int(dilate_px)} px` | Área cubierta: `{covered_pct:.2f}%`."
    )
    return (img, cleaned_img), mask_preview, status


def toggle_custom_mask_name(preset_choice: str):
    return gr.update(visible=(preset_choice == "personalizado"))


def save_mask_template(
    editor_value: dict | None,
    source_state: dict | None,
    preset_choice: str,
    custom_name: str,
    dilate_px: int,
    include_dilation: bool,
):
    img, _ = resolve_active_source_image(editor_value, source_state)
    target_size = img.size if img is not None else None

    raw_mask = extract_mask_from_editor(editor_value, target_size=target_size)
    if raw_mask is None or not np.any(raw_mask):
        raise gr.Error("No hay ningún trazo pintado para guardar como plantilla.")

    if preset_choice in ("vertical", "horizontal"):
        final_stem = preset_choice
    else:
        cleaned_stem = re.sub(r"[^a-zA-Z0-9_\-]", "_", (custom_name or "").strip()).strip("_")
        if not cleaned_stem:
            raise gr.Error("Ingresa un nombre válido para la plantilla personalizada.")
        final_stem = cleaned_stem

    mask_to_save = dilate_mask(raw_mask, int(dilate_px)) if include_dilation else raw_mask
    out_path = MASKS_DIR / f"{final_stem}.png"
    save_mask_file(mask_to_save, out_path)

    h, w = mask_to_save.shape[:2]
    dil_note = f"con dilatación de {int(dilate_px)} px incluida" if include_dilation else "trazo base sin dilatar"
    masks_list = list_masks_in_dir()
    msg = f"Plantilla guardada en `masks/{out_path.name}` (**{w} × {h} px**, {dil_note})."
    gr.Info(f"Plantilla guardada: masks/{out_path.name}")
    return (
        msg,
        gr.update(choices=masks_list, value=out_path.name),
        build_header_status(),
    )


# ==============================================================================
# Callbacks Extra 3: Lote con plantilla manual
# ==============================================================================


def toggle_two_step_controls(enabled: bool):
    choices = _unblend_dropdown_choices()
    return gr.update(visible=bool(enabled), choices=choices)


def refresh_unblend_models_dropdown(current_choice: str | None):
    load_all_saved_models(MODELS_DIR)
    choices = _unblend_dropdown_choices()
    selected = current_choice if current_choice in choices else AUTO_UNBLEND_CHOICE
    return gr.update(choices=choices, value=selected), build_header_status()


def toggle_batch_mode(mode: str):
    is_specific = mode == "Plantilla específica"
    masks = list_masks_in_dir()
    default_val = masks[0] if masks else None
    return gr.update(visible=is_specific, choices=masks, value=default_val)


def refresh_masks_dropdown(current_mask: str | None):
    masks = list_masks_in_dir()
    val = current_mask if current_mask in masks else (masks[0] if masks else None)
    return gr.update(choices=masks, value=val), build_header_status()


def run_manual_template_batch_processing(
    two_step_enabled: bool,
    unblend_model_choice: str | None,
    mode: str,
    specific_mask_name: str | None,
    dilate_px: int,
    skip_existing: bool,
    output_format: str,
    progress=gr.Progress(),
) -> Generator[tuple[str, dict, str], None, None]:
    ensure_directories()
    input_files = list_images_in_dir(INPUT_DIR)
    total = len(input_files)

    if total == 0:
        msg = "Aviso: La carpeta `input/` está vacía."
        yield msg, gr.update(), build_header_status()
        return

    if two_step_enabled:
        load_all_saved_models(MODELS_DIR)

    mask_cache: dict[str, np.ndarray] = {}
    if mode == "Plantilla específica":
        if not specific_mask_name:
            raise gr.Error("Selecciona una plantilla de máscara de 'masks/'.")
        spec_path = MASKS_DIR / specific_mask_name
        if not spec_path.exists():
            raise gr.Error(f"No existe la plantilla seleccionada: masks/{specific_mask_name}")
        mask_cache[specific_mask_name] = load_mask_file(spec_path)
    else:
        for orient_name in ("vertical.png", "horizontal.png"):
            p = MASKS_DIR / orient_name
            if p.exists():
                mask_cache[orient_name] = load_mask_file(p)
        if not mask_cache:
            raise gr.Error(
                "Modo automático requiere al menos 'masks/vertical.png' o 'masks/horizontal.png'. "
                "Crea primero una plantilla en 'Extra: Crear plantilla manual'."
            )

    flow_desc = (
        f"2 Pasos (Unblending [{unblend_model_choice or AUTO_UNBLEND_CHOICE}] -> LaMa plantilla)"
        if two_step_enabled
        else "1 Paso (Solo LaMa con plantilla)"
    )
    logs: list[str] = [
        f"=== Lote con Plantilla Manual ({total} fotos en input/) ===",
        f"Flujo: {flow_desc} | Máscara: {mode} | Dilatación: {int(dilate_px)} px | Formato: {output_format}",
        "-" * 80,
    ]
    yield "\n".join(logs), gr.update(), build_header_status()

    LamaEngine.instance().get_model()

    processed_count = 0
    two_step_applied_count = 0
    lama_only_fallback_count = 0
    skipped_count = 0
    error_count = 0
    t_batch_start = time.perf_counter()

    for idx, fname in enumerate(input_files):
        progress((idx, total), desc=f"Procesando {idx + 1}/{total}: {fname}")
        in_path = INPUT_DIR / fname

        if skip_existing:
            existing_out = is_already_processed(in_path, OUTPUT_DIR, output_format)
            if existing_out is not None:
                skipped_count += 1
                logs.append(f"[{idx + 1}/{total}] OMITIDA: {fname} (ya existe output/{existing_out.name})")
                yield "\n".join(logs), gr.update(), build_header_status()
                continue

        try:
            t_img = time.perf_counter()
            img = load_image_exif_safe(in_path)
            w, h = img.size

            if mode == "Automático por orientación":
                chosen_mask_name = "vertical.png" if h >= w else "horizontal.png"
                if chosen_mask_name not in mask_cache:
                    error_count += 1
                    logs.append(
                        f"[{idx + 1}/{total}] Aviso: SIN PLANTILLA: {fname} ({w}x{h}) requiere masks/{chosen_mask_name}"
                    )
                    yield "\n".join(logs), gr.update(), build_header_status()
                    continue
                base_mask = mask_cache[chosen_mask_name]
            else:
                chosen_mask_name = specific_mask_name or ""
                base_mask = mask_cache[chosen_mask_name]

            working_img = img
            step1_note = "Solo LaMa"

            if two_step_enabled:
                ub_model: WatermarkModel | None = None
                choice = unblend_model_choice or AUTO_UNBLEND_CHOICE
                if choice == AUTO_UNBLEND_CHOICE:
                    ub_model = find_saved_model_for_resolution(w, h, models_dir=MODELS_DIR)
                    if ub_model is None:
                        lama_only_fallback_count += 1
                        logs.append(
                            f"   Aviso en {fname} ({w}x{h}): no hay modelo en models/ para {w}x{h}; "
                            "aplicando solo LaMa."
                        )
                else:
                    candidate = get_cached_or_disk_model_by_name(choice, models_dir=MODELS_DIR)
                    if candidate is None or (candidate.width, candidate.height) != (w, h):
                        lama_only_fallback_count += 1
                        logs.append(
                            f"   Aviso en {fname} ({w}x{h}): modelo {choice} incompatible; aplicando solo LaMa."
                        )
                    else:
                        ub_model = candidate

                if ub_model is not None:
                    working_img, _, _, _ = run_step1_pure_unblending(
                        img,
                        ub_model,
                        alpha_scale=ub_model.active_alpha_scale,
                        dark_boost=ub_model.active_dark_boost,
                        threshold=ub_model.active_threshold,
                        feather_px=ub_model.active_feather_px,
                        refine_jpg_edges=ub_model.active_refine_jpg,
                        auto_tune_photo_alpha=ub_model.active_auto_tune_alpha,
                    )
                    two_step_applied_count += 1
                    step1_note = f"Unblend({ub_model.saved_filename}) + LaMa"

            mh, mw = base_mask.shape[:2]
            resize_note = ""
            if (mw, mh) != (w, h):
                aligned_mask = resize_mask_nearest(base_mask, w, h)
                resize_note = f", NEAREST {mw}x{mh}->{w}x{h}"
            else:
                aligned_mask = base_mask

            dilated = dilate_mask(aligned_mask, int(dilate_px))
            cleaned = LamaEngine.instance().predict(working_img, dilated)

            out_path = resolve_output_path(in_path, OUTPUT_DIR, output_format)
            save_output_image(cleaned, out_path, fmt_choice=output_format)

            dt = time.perf_counter() - t_img
            processed_count += 1
            logs.append(
                f"[{idx + 1}/{total}] OK: {fname} -> output/{out_path.name} "
                f"({w}x{h} | {step1_note}, máscara: {chosen_mask_name}{resize_note}) [{dt:.2f}s]"
            )
        except Exception as exc:
            error_count += 1
            logs.append(f"[{idx + 1}/{total}] ERROR en {fname}: {exc}")

        yield "\n".join(logs), gr.update(), build_header_status()

    progress((total, total), desc="Lote finalizado")
    total_time = time.perf_counter() - t_batch_start
    step_summary = (
        f" (2 pasos: {two_step_applied_count}, solo LaMa: {lama_only_fallback_count})"
        if two_step_enabled
        else ""
    )
    logs.append("-" * 80)
    logs.append(
        f"=== Lote completado en {total_time:.2f}s | "
        f"Procesadas: {processed_count}{step_summary} | Omitidas: {skipped_count} | Errores: {error_count} ==="
    )

    out_files = list_images_in_dir(OUTPUT_DIR)
    default_out = out_files[0] if out_files else None
    yield "\n".join(logs), gr.update(choices=out_files, value=default_out), build_header_status()


# ==============================================================================
# Callbacks de Subida Directa a input/ y Utilidades UI
# ==============================================================================


def upload_photos_to_input_cb(uploaded_files: list[str] | str | None, current_group: str | None):
    """Copia un lote de fotografías subidas desde el navegador a `input/` y refresca los grupos."""
    if not uploaded_files:
        return (
            gr.update(),
            gr.update(),
            gr.update(),
            "No se seleccionaron fotografías para subir.",
            build_header_status(),
        )
    files_list = [uploaded_files] if isinstance(uploaded_files, str) else list(uploaded_files)
    INPUT_DIR.mkdir(parents=True, exist_ok=True)
    copied = 0
    for fpath_str in files_list:
        src = Path(fpath_str)
        if not src.exists() or src.suffix.lower() not in SUPPORTED_IMAGE_EXTS:
            continue
        dst = INPUT_DIR / src.name
        if src.resolve() != dst.resolve():
            shutil.copy2(src, dst)
        copied += 1

    groups_map, choices, default_key = _format_group_choices()
    selected_key = current_group if (current_group in groups_map) else default_key
    group_files = (
        groups_map[selected_key].filenames
        if (selected_key and selected_key in groups_map)
        else []
    )
    all_inputs = list_images_in_dir(INPUT_DIR)
    msg = (
        f"**{copied} foto(s) agregada(s) a `input/`** — "
        f"Detectado(s) **{len(groups_map)}** grupo(s) de resolución. "
        "Pulsa **Limpiar TODA la carpeta input/ automáticamente** o prueba primero en un grupo."
    )
    return (
        gr.update(choices=choices, value=selected_key),
        gr.update(choices=group_files, value=group_files[0] if group_files else None),
        gr.update(choices=all_inputs, value=all_inputs[0] if all_inputs else None),
        msg,
        build_header_status(),
    )


# ==============================================================================
# Construcción de la Interfaz Web Gradio 6 (Dark Minimalist Studio)
# ==============================================================================

APP_THEME = gr.themes.Base(
    primary_hue="zinc",
    secondary_hue="zinc",
    neutral_hue="zinc",
    font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui", "sans-serif"],
    font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "ui-monospace", "monospace"],
    radius_size=gr.themes.sizes.radius_sm,
    spacing_size=gr.themes.sizes.spacing_sm,
    text_size=gr.themes.sizes.text_sm,
).set(
    # Forzar paleta obsidiana oscura tanto en modo claro como oscuro del SO
    body_background_fill="#09090b",
    body_background_fill_dark="#09090b",
    body_text_color="#e4e4e7",
    body_text_color_dark="#e4e4e7",
    body_text_color_subdued="#8e8e98",
    body_text_color_subdued_dark="#8e8e98",
    background_fill_primary="#111114",
    background_fill_primary_dark="#111114",
    background_fill_secondary="#0d0d10",
    background_fill_secondary_dark="#0d0d10",
    border_color_primary="#222228",
    border_color_primary_dark="#222228",
    border_color_accent="#3f3f46",
    border_color_accent_dark="#3f3f46",
    block_background_fill="#111114",
    block_background_fill_dark="#111114",
    block_border_color="#1f1f25",
    block_border_color_dark="#1f1f25",
    block_border_width="1px",
    block_label_background_fill="transparent",
    block_label_background_fill_dark="transparent",
    block_label_text_color="#a1a1aa",
    block_label_text_color_dark="#a1a1aa",
    block_title_text_color="#a1a1aa",
    block_title_text_color_dark="#a1a1aa",
    block_shadow="none",
    block_shadow_dark="none",
    input_background_fill="#18181c",
    input_background_fill_dark="#18181c",
    input_border_color="#27272e",
    input_border_color_dark="#27272e",
    input_border_color_focus="#71717a",
    input_border_color_focus_dark="#71717a",
    input_placeholder_color="#63636e",
    input_placeholder_color_dark="#63636e",
    button_primary_background_fill="#f4f4f5",
    button_primary_background_fill_dark="#f4f4f5",
    button_primary_background_fill_hover="#ffffff",
    button_primary_background_fill_hover_dark="#ffffff",
    button_primary_text_color="#09090b",
    button_primary_text_color_dark="#09090b",
    button_primary_border_color="#f4f4f5",
    button_primary_border_color_dark="#f4f4f5",
    button_secondary_background_fill="#18181d",
    button_secondary_background_fill_dark="#18181d",
    button_secondary_background_fill_hover="#23232a",
    button_secondary_background_fill_hover_dark="#23232a",
    button_secondary_text_color="#e4e4e7",
    button_secondary_text_color_dark="#e4e4e7",
    button_secondary_border_color="#2a2a32",
    button_secondary_border_color_dark="#2a2a32",
    checkbox_background_color="#18181c",
    checkbox_background_color_dark="#18181c",
    checkbox_background_color_selected="#52525b",
    checkbox_background_color_selected_dark="#52525b",
    checkbox_border_color="#32323c",
    checkbox_border_color_dark="#32323c",
    checkbox_border_color_selected="#71717a",
    checkbox_border_color_selected_dark="#71717a",
    checkbox_label_background_fill="#141418",
    checkbox_label_background_fill_dark="#141418",
    checkbox_label_background_fill_selected="#222229",
    checkbox_label_background_fill_selected_dark="#222229",
    checkbox_label_text_color="#d4d4d8",
    checkbox_label_text_color_dark="#d4d4d8",
    checkbox_label_text_color_selected="#ffffff",
    checkbox_label_text_color_selected_dark="#ffffff",
    slider_color="#e4e4e7",
    slider_color_dark="#e4e4e7",
)

CUSTOM_CSS = """
:root, body, .gradio-container {
    background-color: #09090b !important;
    color: #e4e4e7 !important;
    color-scheme: dark !important;
}
input[type="number"]::-webkit-inner-spin-button,
input[type="number"]::-webkit-outer-spin-button {
    opacity: 0.45;
}
.advanced-drawer {
    margin-top: 10px !important;
    background: #101014 !important;
    border: 1px solid #1e1e24 !important;
    border-radius: 10px !important;
}
.advanced-col {
    background: #0d0d11 !important;
    border: 1px solid #1b1b22 !important;
    border-radius: 8px !important;
    padding: 12px 14px !important;
    gap: 10px !important;
}
.gradio-container {
    width: 100% !important;
    max-width: 1480px !important;
    margin: 0 auto !important;
    padding: 12px 22px 24px 22px !important;
    box-sizing: border-box !important;
}
.gradio-container main,
.gradio-container .contain {
    width: 100% !important;
    max-width: 100% !important;
}
footer {
    display: none !important;
}

/* Barra superior minimalista en una sola línea */
.topbar-wrap {
    padding: 0 !important;
    margin: 0 0 10px 0 !important;
    border: none !important;
    background: transparent !important;
}
.studio-topbar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    padding: 6px 0 14px 0;
    border-bottom: 1px solid #1e1e24;
}
.studio-brand {
    display: flex;
    align-items: baseline;
    gap: 10px;
}
.studio-title {
    font-size: 1.05rem;
    font-weight: 600;
    letter-spacing: -0.02em;
    color: #fafafa;
}
.studio-subtitle {
    font-size: 0.78rem;
    color: #71717a;
    letter-spacing: 0.01em;
}
.studio-metrics {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 6px;
}
.metric-pill {
    font-family: 'JetBrains Mono', ui-monospace, monospace;
    font-size: 0.72rem;
    color: #a1a1aa;
    background: #131317;
    border: 1px solid #222229;
    padding: 3px 9px;
    border-radius: 999px;
}
.metric-pill b {
    color: #f4f4f5;
    font-weight: 500;
}
.metric-device {
    color: #d4d4d8;
    border-color: #2e2e38;
}

/* Navegación de pestañas limpia estilo Linear */
.tab-nav {
    border-bottom: 1px solid #1e1e24 !important;
    gap: 4px !important;
    margin-bottom: 14px !important;
}
.tab-nav button {
    background: transparent !important;
    border: none !important;
    border-bottom: 2px solid transparent !important;
    border-radius: 0 !important;
    color: #71717a !important;
    font-size: 0.86rem !important;
    font-weight: 500 !important;
    padding: 8px 14px !important;
    transition: color 0.15s ease, border-color 0.15s ease !important;
}
.tab-nav button:hover {
    color: #d4d4d8 !important;
}
.tab-nav button.selected {
    color: #fafafa !important;
    border-bottom-color: #fafafa !important;
}

/* Panel lateral estilo inspector (Lightroom) — ancho unificado en las 4 pestañas */
.inspector-panel {
    background: #101014 !important;
    border: 1px solid #1e1e24 !important;
    border-radius: 10px !important;
    padding: 12px !important;
    gap: 8px !important;
}
@media (min-width: 960px) {
    .inspector-panel {
        flex: 0 0 320px !important;
        max-width: 320px !important;
        min-width: 320px !important;
    }
}
.inspector-panel button {
    height: 36px !important;
    min-height: 36px !important;
    padding-top: 0 !important;
    padding-bottom: 0 !important;
    font-size: 0.82rem !important;
}
.section-kicker {
    margin: 0 0 2px 0 !important;
    padding: 0 !important;
}
.section-kicker p {
    margin: 0 !important;
    font-size: 0.67rem !important;
    font-weight: 600 !important;
    letter-spacing: 0.08em !important;
    text-transform: uppercase !important;
    color: #71717a !important;
}
.section-divider {
    border-top: 1px solid #1d1d24;
    margin: 4px 0 2px 0;
}

/* Lienzo principal fotográfico — altura y centrado unificados */
.canvas-stage {
    background: #060608 !important;
    border: 1px solid #1c1c22 !important;
    border-radius: 10px !important;
    overflow: hidden !important;
}
.canvas-stage .image-container,
.canvas-stage .slider-wrap,
.canvas-stage .fixed-height {
    display: flex !important;
    align-items: center !important;
    justify-content: center !important;
    margin: 0 auto !important;
}
.canvas-stage img {
    margin: 0 auto !important;
}
.status-line {
    padding: 0 2px 4px 2px !important;
    margin: 0 !important;
    min-width: 0 !important;
    max-width: 100% !important;
}
.status-line p {
    margin: 0 !important;
    font-size: 0.81rem !important;
    color: #a1a1aa !important;
    overflow-wrap: anywhere !important;
}
.empty-guide {
    padding: 10px 14px !important;
    border-radius: 8px !important;
    background: #141418 !important;
    border: 1px solid #2b2b34 !important;
    margin-bottom: 12px !important;
}
.empty-guide p {
    margin: 0 !important;
    font-size: 0.84rem !important;
    color: #d4d4d8 !important;
}

/* Botones sobrios de alto contraste */
button.primary {
    font-weight: 600 !important;
    letter-spacing: -0.01em !important;
    transition: opacity 0.15s ease, transform 0.08s ease !important;
}
button.secondary {
    font-weight: 500 !important;
}

/* Consola de registro compacta */
.terminal-log textarea {
    font-family: 'JetBrains Mono', ui-monospace, monospace !important;
    font-size: 0.76rem !important;
    line-height: 1.45 !important;
    background: #0b0b0e !important;
    color: #a1a1aa !important;
    border-color: #1e1e24 !important;
}

/* Quitar cajas anidadas ruidosas dentro de grupos */
.gr-group {
    background: transparent !important;
    border: none !important;
}

/* Fix solapamiento de flecha en dropdowns Gradio 6 */
.inspector-panel .wrap-inner input,
.inspector-panel input[role="listbox"],
.inspector-panel .secondary-wrap input {
    padding-right: 28px !important;
    text-overflow: ellipsis !important;
    overflow: hidden !important;
    white-space: nowrap !important;
}
.inline-row {
    align-items: flex-end !important;
    gap: 6px !important;
}
.compact-row {
    gap: 6px !important;
}
.icon-btn {
    min-width: 36px !important;
    max-width: 38px !important;
    padding-left: 0 !important;
    padding-right: 0 !important;
    height: 36px !important;
    min-height: 36px !important;
}
.compact-radio .wrap {
    display: flex !important;
    flex-direction: row !important;
    flex-wrap: wrap !important;
    gap: 6px !important;
}
.compact-radio .wrap label {
    flex: 1 1 auto !important;
    padding: 5px 8px !important;
    font-size: 0.78rem !important;
    justify-content: center !important;
}
"""


def create_app() -> gr.Blocks:
    ensure_directories()
    loaded_on_startup = load_all_saved_models(MODELS_DIR)
    if loaded_on_startup:
        print(
            f"[Modelos] Cargados automáticamente {len(loaded_on_startup)} modelo(s) desde models/: "
            f"{', '.join(loaded_on_startup.keys())}"
        )

    initial_inputs = list_images_in_dir(INPUT_DIR)
    initial_videos = list_videos_in_dir(INPUT_DIR)
    initial_masks = list_masks_in_dir()
    initial_outputs = list_images_in_dir(OUTPUT_DIR)
    initial_unblend_choices = _unblend_dropdown_choices()
    init_groups_map, init_group_choices, init_group_key = _format_group_choices()
    init_group_files = (
        init_groups_map[init_group_key].filenames
        if (init_group_key and init_group_key in init_groups_map)
        else []
    )
    has_initial_photos = len(initial_inputs) > 0

    brush_cfg = gr.Brush(
        default_size=26,
        colors=["#ff2d55", "#00e5ff", "#ffea00", "#ffffff"],
        default_color="#ff2d55",
    )

    with gr.Blocks(title="LaMa Studio — Watermark Cleaner") as demo:
        header_status = gr.HTML(value=build_header_status(), elem_classes=["topbar-wrap"])

        with gr.Tabs():
            # ==================================================================
            # PESTAÑA 1 (PRINCIPAL): Fotos — Dark Minimalist Studio
            # ==================================================================
            with gr.Tab("Fotos"):
                auto_model_state = gr.State(value=None)
                auto_step1_state = gr.State(value=None)
                auto_step2_state = gr.State(value=None)

                if not has_initial_photos:
                    gr.Markdown(
                        "Carpeta `input/` vacía. Sube un lote de fotos (recomendado: 5–10+ con la misma marca de agua) "
                        "desde el panel izquierdo o cópialas en `input/`.",
                        elem_classes=["empty-guide"],
                    )

                with gr.Row(equal_height=False):
                    # --- Columna Izquierda: Inspector limpio (scale=3) ---
                    with gr.Column(scale=3, min_width=310, elem_classes=["inspector-panel"]):
                        gr.Markdown("ENTRADA Y MODELO", elem_classes=["section-kicker"])
                        with gr.Row(elem_classes=["inline-row"]):
                            res_group_dropdown = gr.Dropdown(
                                choices=init_group_choices,
                                value=init_group_key,
                                label="Grupo de resolución",
                                scale=8,
                                min_width=0,
                            )
                            refresh_groups_btn = gr.Button(
                                "↻",
                                scale=0,
                                min_width=38,
                                elem_classes=["icon-btn"],
                            )
                        with gr.Row(elem_classes=["compact-row"]):
                            upload_photos_btn = gr.UploadButton(
                                "Subir fotos",
                                file_types=["image"],
                                file_count="multiple",
                                variant="secondary",
                                scale=1,
                                min_width=0,
                            )
                            calc_or_load_btn = gr.Button(
                                "Calcular",
                                variant="secondary",
                                scale=1,
                                min_width=0,
                            )

                        gr.HTML('<div class="section-divider"></div>')
                        gr.Markdown("VISTA PREVIA", elem_classes=["section-kicker"])
                        test_photo_dropdown = gr.Dropdown(
                            choices=init_group_files,
                            value=init_group_files[0] if init_group_files else None,
                            label="Foto de prueba",
                        )
                        with gr.Row(elem_classes=["compact-row"]):
                            apply_step2_btn = gr.Button(
                                "Aplicar limpieza",
                                variant="primary",
                                scale=2,
                                min_width=0,
                            )
                            apply_step1_btn = gr.Button(
                                "Paso 1",
                                variant="secondary",
                                scale=1,
                                min_width=0,
                            )
                        save_single_auto_btn = gr.Button(
                            "Guardar esta foto en output/",
                            variant="secondary",
                        )

                        gr.HTML('<div class="section-divider"></div>')
                        gr.Markdown("PROCESAMIENTO POR LOTES", elem_classes=["section-kicker"])
                        auto_output_format_radio = gr.Radio(
                            choices=["JPG calidad 95%", "PNG sin pérdida"],
                            value="JPG calidad 95%",
                            label="Formato",
                            elem_classes=["compact-radio"],
                        )
                        auto_skip_existing_chk = gr.Checkbox(
                            value=True,
                            label="Omitir fotos ya procesadas",
                        )
                        run_auto_all_global_btn = gr.Button(
                            "Limpiar toda la carpeta input/",
                            variant="primary",
                        )
                        run_auto_group_batch_btn = gr.Button(
                            "Procesar solo este grupo",
                            variant="secondary",
                        )

                    # --- Columna Derecha: Lienzo Fotográfico Protagonista (scale=9) ---
                    with gr.Column(scale=9):
                        auto_status_md = gr.Markdown(
                            "Listo. Selecciona una foto de prueba o inicia el procesamiento por lotes.",
                            elem_classes=["status-line"],
                        )
                        with gr.Tabs():
                            with gr.Tab("Comparación"):
                                step1_vs_step2_slider = gr.ImageSlider(
                                    label="Antes (Original) / Después",
                                    show_label=False,
                                    type="pil",
                                    format="png",
                                    max_height=500,
                                    elem_classes=["canvas-stage"],
                                )
                            with gr.Tab("Máscara"):
                                area_coverage_md = gr.Markdown("", elem_classes=["status-line"])
                                surgical_mask_preview_img = gr.Image(
                                    label="Área de inpainting Paso 2",
                                    show_label=False,
                                    type="pil",
                                    image_mode="RGB",
                                    interactive=False,
                                    height=500,
                                    elem_classes=["canvas-stage"],
                                )
                            with gr.Tab("Solo Paso 1"):
                                step1_preview_img = gr.Image(
                                    label="Extracción matemática",
                                    show_label=False,
                                    type="pil",
                                    interactive=False,
                                    height=500,
                                    elem_classes=["canvas-stage"],
                                )
                            with gr.Tab("Mapas del modelo"):
                                with gr.Row():
                                    alpha_gray_img = gr.Image(
                                        label="Alpha",
                                        type="pil",
                                        image_mode="L",
                                        interactive=False,
                                        height=240,
                                    )
                                    extracted_wm_img = gr.Image(
                                        label="Marca (α · W)",
                                        type="pil",
                                        interactive=False,
                                        height=240,
                                    )
                                    submasks_overlay_img = gr.Image(
                                        label="Sub-máscaras",
                                        type="pil",
                                        interactive=False,
                                        height=240,
                                    )
                                loss_curve_img = gr.Image(
                                    label="Curva de optimización (Adam)",
                                    type="pil",
                                    interactive=False,
                                    height=200,
                                )

                        auto_batch_log_box = gr.Textbox(
                            label="Registro",
                            lines=5,
                            max_lines=10,
                            interactive=False,
                            placeholder="El progreso del lote aparecerá aquí...",
                            elem_classes=["terminal-log"],
                        )

                # --- Panel inferior desplegable en ancho completo (2 columnas equilibradas) ---
                with gr.Accordion("Ajustes avanzados", open=False, elem_classes=["advanced-drawer"]):
                    with gr.Row(equal_height=True):
                        with gr.Column(scale=1, elem_classes=["advanced-col"]):
                            gr.Markdown("PASO 1 · ALPHA UNBLENDING", elem_classes=["section-kicker"])
                            with gr.Row():
                                alpha_scale_slider = gr.Slider(
                                    minimum=0.5,
                                    maximum=1.5,
                                    value=1.0,
                                    step=0.02,
                                    label="Alpha scale",
                                )
                                dark_boost_slider = gr.Slider(
                                    minimum=0.8,
                                    maximum=1.4,
                                    value=1.03,
                                    step=0.01,
                                    label="Dark boost",
                                )
                            with gr.Row():
                                mask_threshold_slider = gr.Slider(
                                    minimum=0.01,
                                    maximum=0.50,
                                    value=0.10,
                                    step=0.005,
                                    label="Umbral",
                                )
                                edge_feather_slider = gr.Slider(
                                    minimum=0.0,
                                    maximum=5.0,
                                    value=1.5,
                                    step=0.25,
                                    label="Feather (px)",
                                )
                            adam_iters_slider = gr.Slider(
                                minimum=150,
                                maximum=250,
                                value=200,
                                step=10,
                                label="Iteraciones Adam",
                            )
                            with gr.Row():
                                refine_jpg_chk = gr.Checkbox(
                                    value=True,
                                    label="Refinado JPG",
                                )
                                auto_tune_alpha_chk = gr.Checkbox(
                                    value=False,
                                    label="Auto-tune alpha",
                                )
                                force_recalc_chk = gr.Checkbox(
                                    value=False,
                                    label="Forzar recálculo",
                                )

                        with gr.Column(scale=1, elem_classes=["advanced-col"]):
                            gr.Markdown("PASO 2 · BIG-LAMA QUIRÚRGICO", elem_classes=["section-kicker"])
                            with gr.Row():
                                retouch_threshold_slider = gr.Slider(
                                    minimum=0.50,
                                    maximum=0.95,
                                    value=0.80,
                                    step=0.01,
                                    label="Umbral coseno",
                                )
                                retouch_dilate_slider = gr.Slider(
                                    minimum=1,
                                    maximum=3,
                                    value=1,
                                    step=1,
                                    label="Radio (px)",
                                )
                            with gr.Row():
                                include_thin_text_chk = gr.Checkbox(
                                    value=True,
                                    label="Retocar trazos finos",
                                )
                                retouch_logo_ghosts_chk = gr.Checkbox(
                                    value=True,
                                    label="Retocar núcleos y fantasmas",
                                )
                            with gr.Row():
                                use_lama_refine_chk = gr.Checkbox(
                                    value=True,
                                    label="Feature Refinement LaMa",
                                )
                                protect_faces_chk = gr.Checkbox(
                                    value=True,
                                    label="Proteger rostros (Face Shield)",
                                )

            # ==================================================================
            # PESTAÑA 2: Videos
            # ==================================================================
            with gr.Tab("Videos"):
                video_model_state = gr.State(value=None)

                with gr.Row(equal_height=False):
                    with gr.Column(scale=3, min_width=320, elem_classes=["inspector-panel"]):
                        gr.Markdown("VIDEO DE ENTRADA", elem_classes=["section-kicker"])
                        with gr.Row(elem_classes=["inline-row"]):
                            video_dropdown = gr.Dropdown(
                                choices=initial_videos,
                                value=initial_videos[0] if initial_videos else None,
                                label="Archivo en input/",
                                scale=8,
                                min_width=0,
                            )
                            refresh_videos_btn = gr.Button(
                                "↻",
                                scale=0,
                                min_width=36,
                                elem_classes=["icon-btn"],
                            )
                        with gr.Row(elem_classes=["compact-row"]):
                            upload_video_btn = gr.UploadButton(
                                "Subir video",
                                file_types=["video"],
                                file_count="single",
                                variant="secondary",
                                scale=1,
                                min_width=0,
                            )
                            preview_video_btn = gr.Button(
                                "Previsualizar",
                                variant="secondary",
                                scale=1,
                                min_width=0,
                            )
                        vid_force_recalc_chk = gr.Checkbox(
                            value=False,
                            label="Forzar recálculo del modelo",
                        )

                        gr.HTML('<div class="section-divider"></div>')
                        gr.Markdown("EXPORTACIÓN", elem_classes=["section-kicker"])
                        video_mode_radio = gr.Radio(
                            choices=[
                                "Automático: Paso 1 + Paso 2 con anti-flicker (recomendado)",
                                "Ultra-rápido: Solo Paso 1 matemático (marcas translúcidas)",
                            ],
                            value="Automático: Paso 1 + Paso 2 con anti-flicker (recomendado)",
                            label="Modo de limpieza",
                        )
                        video_temporal_stab_chk = gr.Checkbox(
                            value=True,
                            label="Estabilización temporal (flujo óptico)",
                        )
                        video_skip_existing_chk = gr.Checkbox(
                            value=True,
                            label="Omitir videos ya procesados",
                        )
                        run_single_video_btn = gr.Button(
                            "Limpiar video y guardar en output/",
                            variant="primary",
                        )
                        run_all_videos_btn = gr.Button(
                            "Procesar todos los videos",
                            variant="secondary",
                        )

                    with gr.Column(scale=9):
                        video_status_md = gr.Markdown(
                            "Selecciona o sube un video en `input/` para previsualizar o limpiar conservando el audio.",
                            elem_classes=["status-line"],
                        )
                        with gr.Tabs():
                            with gr.Tab("Comparación de cuadro"):
                                vid_compare_slider = gr.ImageSlider(
                                    label="Original vs. Final",
                                    show_label=False,
                                    type="pil",
                                    format="png",
                                    max_height=500,
                                    elem_classes=["canvas-stage"],
                                )
                            with gr.Tab("Video exportado"):
                                cleaned_video_player = gr.Video(
                                    label="Resultado en output/",
                                    show_label=False,
                                    interactive=False,
                                    height=500,
                                    elem_classes=["canvas-stage"],
                                )
                            with gr.Tab("Diagnóstico"):
                                with gr.Row(equal_height=True):
                                    vid_step1_img = gr.Image(
                                        label="Paso 1 (Matemático)",
                                        type="pil",
                                        interactive=False,
                                        height=500,
                                        elem_classes=["canvas-stage"],
                                    )
                                    vid_mask_img = gr.Image(
                                        label="Máscara Paso 2",
                                        type="pil",
                                        interactive=False,
                                        height=500,
                                        elem_classes=["canvas-stage"],
                                    )

                        video_batch_log_box = gr.Textbox(
                            label="Registro",
                            lines=5,
                            max_lines=10,
                            interactive=False,
                            elem_classes=["terminal-log"],
                        )

            # ==================================================================
            # PESTAÑA 3: Retoque Manual (Pincel sobre output/)
            # ==================================================================
            with gr.Tab("Retoque manual"):
                retouch_manual_state = gr.State(value=None)
                retouch_preview_cache = gr.State(value=None)

                with gr.Row(equal_height=False):
                    with gr.Column(scale=3, min_width=320, elem_classes=["inspector-panel"]):
                        gr.Markdown("ARCHIVO EN OUTPUT/", elem_classes=["section-kicker"])
                        with gr.Row(elem_classes=["inline-row"]):
                            output_dropdown = gr.Dropdown(
                                choices=initial_outputs,
                                value=None,
                                label="Foto procesada",
                                scale=8,
                                min_width=0,
                            )
                            refresh_output_btn = gr.Button(
                                "↻",
                                scale=0,
                                min_width=36,
                                elem_classes=["icon-btn"],
                            )

                        gr.HTML('<div class="section-divider"></div>')
                        gr.Markdown("PINCEL LAMA", elem_classes=["section-kicker"])
                        retouch_dilate_manual = gr.Slider(
                            minimum=0,
                            maximum=15,
                            value=3,
                            step=1,
                            label="Dilatación (px)",
                        )
                        preview_retouch_btn = gr.Button(
                            "Previsualizar retoque",
                            variant="secondary",
                        )
                        overwrite_retouch_btn = gr.Button(
                            "Aplicar y sobrescribir en output/",
                            variant="primary",
                        )

                    with gr.Column(scale=9):
                        retouch_info_md = gr.Markdown(
                            "Abre una foto de `output/`, pinta solo el detalle a corregir y aplica LaMa.",
                            elem_classes=["status-line"],
                        )
                        with gr.Row(equal_height=True):
                            retouch_editor = gr.ImageEditor(
                                label="Lienzo (pinta las imperfecciones)",
                                type="pil",
                                image_mode="RGBA",
                                sources=(),
                                transforms=(),
                                brush=gr.Brush(
                                    default_size=18,
                                    colors=["#00e5ff", "#ff2d55", "#ffea00", "#ffffff"],
                                    default_color="#00e5ff",
                                ),
                                eraser=gr.Eraser(default_size=18),
                                layers=False,
                                format="png",
                                fixed_canvas=False,
                                height=500,
                                elem_classes=["canvas-stage"],
                            )
                            retouch_slider_compare = gr.ImageSlider(
                                label="Antes / Después",
                                show_label=False,
                                type="pil",
                                format="png",
                                max_height=500,
                                elem_classes=["canvas-stage"],
                            )

            # ==================================================================
            # PESTAÑA 4: Plantillas (Avanzado)
            # ==================================================================
            with gr.Tab("Plantillas"):
                with gr.Tabs():
                    with gr.Tab("Crear plantilla"):
                        tmpl_source_state = gr.State(value=None)

                        with gr.Row(equal_height=False):
                            with gr.Column(scale=3, min_width=320, elem_classes=["inspector-panel"]):
                                gr.Markdown("IMAGEN BASE", elem_classes=["section-kicker"])
                                tmpl_folder_radio = gr.Radio(
                                    choices=["input/", "output/"],
                                    value="input/",
                                    label="Carpeta",
                                    elem_classes=["compact-radio"],
                                )
                                with gr.Row(elem_classes=["inline-row"]):
                                    tmpl_photo_dropdown = gr.Dropdown(
                                        choices=initial_inputs,
                                        value=None,
                                        label="Seleccionar foto",
                                        scale=8,
                                        min_width=0,
                                    )
                                    refresh_tmpl_photos_btn = gr.Button(
                                        "↻",
                                        scale=0,
                                        min_width=36,
                                        elem_classes=["icon-btn"],
                                    )
                                manual_upload_btn = gr.UploadButton(
                                    "Subir imagen",
                                    file_types=["image"],
                                    file_count="single",
                                    variant="secondary",
                                )

                                gr.HTML('<div class="section-divider"></div>')
                                gr.Markdown("PRUEBA Y GUARDADO", elem_classes=["section-kicker"])
                                tmpl_dilate_slider = gr.Slider(
                                    minimum=0,
                                    maximum=15,
                                    value=5,
                                    step=1,
                                    label="Dilatación (px)",
                                )
                                test_tmpl_btn = gr.Button("Probar en esta foto", variant="primary")
                                mask_preset_radio = gr.Radio(
                                    choices=["vertical", "horizontal", "personalizado"],
                                    value="vertical",
                                    label="Nombre de plantilla",
                                    elem_classes=["compact-radio"],
                                )
                                custom_mask_textbox = gr.Textbox(
                                    label="Nombre personalizado",
                                    placeholder="ej: marca_esquina_inferior",
                                    visible=False,
                                )
                                bake_dilation_chk = gr.Checkbox(
                                    value=False,
                                    label="Incluir dilatación al guardar",
                                )
                                save_mask_btn = gr.Button("Guardar en masks/", variant="secondary")

                            with gr.Column(scale=9):
                                tmpl_info_md = gr.Markdown(
                                    "Pinta sobre logos, textos o esquinas para guardar una máscara reutilizable en `masks/`.",
                                    elem_classes=["status-line"],
                                )
                                with gr.Row(equal_height=True):
                                    tmpl_editor = gr.ImageEditor(
                                        label="Editor de plantilla",
                                        type="pil",
                                        image_mode="RGBA",
                                        sources=("upload",),
                                        transforms=(),
                                        brush=brush_cfg,
                                        eraser=gr.Eraser(default_size=24),
                                        layers=False,
                                        format="png",
                                        fixed_canvas=False,
                                        height=500,
                                        elem_classes=["canvas-stage"],
                                    )
                                    tmpl_slider_compare = gr.ImageSlider(
                                        label="Antes / Después",
                                        show_label=False,
                                        type="pil",
                                        format="png",
                                        max_height=500,
                                        elem_classes=["canvas-stage"],
                                    )
                                with gr.Accordion("Ver máscara binaria", open=False):
                                    tmpl_mask_preview = gr.Image(
                                        label="Máscara aplicada",
                                        type="pil",
                                        image_mode="L",
                                        interactive=False,
                                        height=220,
                                    )

                    with gr.Tab("Lote con plantilla"):
                        with gr.Row(equal_height=False):
                            with gr.Column(scale=3, min_width=320, elem_classes=["inspector-panel"]):
                                gr.Markdown("CONFIGURACIÓN", elem_classes=["section-kicker"])
                                batch_two_step_chk = gr.Checkbox(
                                    value=True,
                                    label="Aplicar Paso 1 matemático previo",
                                )
                                with gr.Row(elem_classes=["inline-row"]):
                                    batch_unblend_model_dropdown = gr.Dropdown(
                                        choices=initial_unblend_choices,
                                        value=AUTO_UNBLEND_CHOICE,
                                        label="Modelo en models/",
                                        visible=True,
                                        scale=8,
                                        min_width=0,
                                    )
                                    refresh_models_btn = gr.Button(
                                        "↻",
                                        scale=0,
                                        min_width=36,
                                        elem_classes=["icon-btn"],
                                    )

                                batch_mode_radio = gr.Radio(
                                    choices=["Automático por orientación", "Plantilla específica"],
                                    value="Automático por orientación",
                                    label="Modo de plantilla",
                                )
                                with gr.Row(elem_classes=["inline-row"]):
                                    specific_mask_dropdown = gr.Dropdown(
                                        choices=initial_masks,
                                        value=initial_masks[0] if initial_masks else None,
                                        label="Plantilla en masks/",
                                        visible=False,
                                        scale=8,
                                        min_width=0,
                                    )
                                    refresh_masks_btn = gr.Button(
                                        "↻",
                                        scale=0,
                                        min_width=36,
                                        elem_classes=["icon-btn"],
                                    )

                                batch_dilate_slider = gr.Slider(
                                    minimum=0,
                                    maximum=15,
                                    value=5,
                                    step=1,
                                    label="Dilatación (px)",
                                )
                                skip_processed_chk = gr.Checkbox(
                                    value=True,
                                    label="Omitir fotos ya procesadas",
                                )
                                output_format_radio = gr.Radio(
                                    choices=["JPG calidad 95%", "PNG sin pérdida"],
                                    value="JPG calidad 95%",
                                    label="Formato",
                                    elem_classes=["compact-radio"],
                                )
                                run_batch_btn = gr.Button(
                                    "Procesar input/ con plantilla",
                                    variant="primary",
                                )

                            with gr.Column(scale=9):
                                batch_log_box = gr.Textbox(
                                    label="Registro",
                                    lines=20,
                                    max_lines=26,
                                    interactive=False,
                                    elem_classes=["terminal-log"],
                                )

        # ======================================================================
        # Conexión de Eventos
        # ======================================================================

        # --- Pestaña 1 (Principal): Flujo Automático ---
        autoload_outputs = [
            auto_model_state,
            auto_step1_state,
            auto_step2_state,
            test_photo_dropdown,
            step1_preview_img,
            step1_vs_step2_slider,
            surgical_mask_preview_img,
            area_coverage_md,
            alpha_gray_img,
            extracted_wm_img,
            submasks_overlay_img,
            loss_curve_img,
            auto_status_md,
            alpha_scale_slider,
            dark_boost_slider,
            mask_threshold_slider,
            edge_feather_slider,
            refine_jpg_chk,
            auto_tune_alpha_chk,
            include_thin_text_chk,
            retouch_logo_ghosts_chk,
            retouch_threshold_slider,
            retouch_dilate_slider,
        ]

        upload_photos_btn.upload(
            fn=upload_photos_to_input_cb,
            inputs=[upload_photos_btn, res_group_dropdown],
            outputs=[
                res_group_dropdown,
                test_photo_dropdown,
                tmpl_photo_dropdown,
                auto_status_md,
                header_status,
            ],
        )

        refresh_groups_btn.click(
            fn=refresh_auto_groups,
            inputs=[res_group_dropdown],
            outputs=[res_group_dropdown, test_photo_dropdown, auto_status_md, header_status],
            show_progress="hidden",
        )
        res_group_dropdown.input(
            fn=on_select_auto_group,
            inputs=[res_group_dropdown],
            outputs=autoload_outputs,
        )
        demo.load(
            fn=on_select_auto_group,
            inputs=[res_group_dropdown],
            outputs=autoload_outputs,
        )

        calc_or_load_btn.click(
            fn=calculate_or_load_model_cb,
            inputs=[
                res_group_dropdown,
                test_photo_dropdown,
                force_recalc_chk,
                adam_iters_slider,
                alpha_scale_slider,
                dark_boost_slider,
                mask_threshold_slider,
                edge_feather_slider,
                refine_jpg_chk,
                auto_tune_alpha_chk,
                include_thin_text_chk,
                retouch_logo_ghosts_chk,
                retouch_threshold_slider,
                retouch_dilate_slider,
            ],
            outputs=[
                auto_model_state,
                auto_step1_state,
                auto_step2_state,
                test_photo_dropdown,
                step1_preview_img,
                step1_vs_step2_slider,
                surgical_mask_preview_img,
                area_coverage_md,
                alpha_gray_img,
                extracted_wm_img,
                submasks_overlay_img,
                loss_curve_img,
                auto_status_md,
                batch_unblend_model_dropdown,
                header_status,
            ],
        )

        step1_inputs = [
            auto_model_state,
            test_photo_dropdown,
            alpha_scale_slider,
            dark_boost_slider,
            mask_threshold_slider,
            edge_feather_slider,
            refine_jpg_chk,
            auto_tune_alpha_chk,
            include_thin_text_chk,
            retouch_logo_ghosts_chk,
            retouch_threshold_slider,
            retouch_dilate_slider,
        ]
        step1_outputs = [
            auto_step1_state,
            auto_step2_state,
            step1_preview_img,
            step1_vs_step2_slider,
            surgical_mask_preview_img,
            area_coverage_md,
            alpha_gray_img,
            extracted_wm_img,
            submasks_overlay_img,
            auto_status_md,
        ]
        apply_step1_btn.click(
            fn=apply_step1_single_cb,
            inputs=step1_inputs,
            outputs=step1_outputs,
        )
        test_photo_dropdown.input(
            fn=apply_step1_single_cb,
            inputs=step1_inputs,
            outputs=step1_outputs,
            show_progress="minimal",
        )

        # Calibración instantánea en vivo del área roja sobre la foto del Paso 1
        brush_calib_inputs = [
            auto_model_state,
            auto_step1_state,
            include_thin_text_chk,
            retouch_logo_ghosts_chk,
            retouch_threshold_slider,
            retouch_dilate_slider,
        ]
        brush_calib_outputs = [surgical_mask_preview_img, area_coverage_md, auto_status_md]
        retouch_threshold_slider.release(
            fn=preview_auto_brush_calibration_cb,
            inputs=brush_calib_inputs,
            outputs=brush_calib_outputs,
            show_progress="hidden",
        )
        retouch_dilate_slider.release(
            fn=preview_auto_brush_calibration_cb,
            inputs=brush_calib_inputs,
            outputs=brush_calib_outputs,
            show_progress="hidden",
        )
        include_thin_text_chk.input(
            fn=preview_auto_brush_calibration_cb,
            inputs=brush_calib_inputs,
            outputs=brush_calib_outputs,
            show_progress="hidden",
        )
        retouch_logo_ghosts_chk.input(
            fn=preview_auto_brush_calibration_cb,
            inputs=brush_calib_inputs,
            outputs=brush_calib_outputs,
            show_progress="hidden",
        )

        apply_step2_btn.click(
            fn=apply_step2_auto_retouch_cb,
            inputs=[
                auto_model_state,
                auto_step1_state,
                test_photo_dropdown,
                alpha_scale_slider,
                dark_boost_slider,
                mask_threshold_slider,
                edge_feather_slider,
                refine_jpg_chk,
                auto_tune_alpha_chk,
                include_thin_text_chk,
                retouch_logo_ghosts_chk,
                retouch_threshold_slider,
                retouch_dilate_slider,
                use_lama_refine_chk,
                protect_faces_chk,
            ],
            outputs=[
                auto_step1_state,
                auto_step2_state,
                step1_preview_img,
                step1_vs_step2_slider,
                surgical_mask_preview_img,
                area_coverage_md,
                auto_status_md,
            ],
        )

        save_single_auto_btn.click(
            fn=save_single_auto_photo_cb,
            inputs=[auto_step2_state, auto_step1_state, auto_output_format_radio],
            outputs=[auto_status_md, output_dropdown, header_status],
        )

        run_auto_group_batch_btn.click(
            fn=run_auto_two_step_group_batch_cb,
            inputs=[
                auto_model_state,
                res_group_dropdown,
                alpha_scale_slider,
                dark_boost_slider,
                mask_threshold_slider,
                edge_feather_slider,
                refine_jpg_chk,
                auto_tune_alpha_chk,
                include_thin_text_chk,
                retouch_logo_ghosts_chk,
                retouch_threshold_slider,
                retouch_dilate_slider,
                auto_skip_existing_chk,
                auto_output_format_radio,
                use_lama_refine_chk,
                protect_faces_chk,
            ],
            outputs=[auto_batch_log_box, output_dropdown, header_status],
        )

        run_auto_all_global_btn.click(
            fn=run_auto_all_groups_global_batch_cb,
            inputs=[
                alpha_scale_slider,
                dark_boost_slider,
                mask_threshold_slider,
                edge_feather_slider,
                refine_jpg_chk,
                auto_tune_alpha_chk,
                include_thin_text_chk,
                retouch_logo_ghosts_chk,
                retouch_threshold_slider,
                retouch_dilate_slider,
                adam_iters_slider,
                auto_skip_existing_chk,
                auto_output_format_radio,
                use_lama_refine_chk,
                protect_faces_chk,
            ],
            outputs=[auto_batch_log_box, output_dropdown, header_status],
        )

        # --- Pestaña 2: Videos ---
        refresh_videos_btn.click(
            fn=refresh_video_inputs_cb,
            inputs=[video_dropdown],
            outputs=[video_dropdown, video_status_md, header_status],
            show_progress="hidden",
        )
        video_dropdown.input(
            fn=refresh_video_inputs_cb,
            inputs=[video_dropdown],
            outputs=[video_dropdown, video_status_md, header_status],
        )
        upload_video_btn.upload(
            fn=on_upload_video_cb,
            inputs=[upload_video_btn],
            outputs=[video_dropdown, video_status_md, header_status],
        )
        preview_video_btn.click(
            fn=preview_video_watermark_cb,
            inputs=[
                video_dropdown,
                vid_force_recalc_chk,
                alpha_scale_slider,
                dark_boost_slider,
                mask_threshold_slider,
                edge_feather_slider,
                include_thin_text_chk,
                retouch_logo_ghosts_chk,
                retouch_threshold_slider,
                retouch_dilate_slider,
            ],
            outputs=[
                video_model_state,
                vid_step1_img,
                vid_mask_img,
                vid_compare_slider,
                video_status_md,
                header_status,
            ],
        )
        run_single_video_btn.click(
            fn=run_single_video_clean_cb,
            inputs=[
                video_model_state,
                video_dropdown,
                video_mode_radio,
                video_temporal_stab_chk,
                alpha_scale_slider,
                dark_boost_slider,
                mask_threshold_slider,
                edge_feather_slider,
                include_thin_text_chk,
                retouch_logo_ghosts_chk,
                retouch_threshold_slider,
                retouch_dilate_slider,
            ],
            outputs=[cleaned_video_player, video_status_md, video_batch_log_box, header_status],
        )
        run_all_videos_btn.click(
            fn=run_all_videos_batch_cb,
            inputs=[
                video_mode_radio,
                video_temporal_stab_chk,
                video_skip_existing_chk,
                alpha_scale_slider,
                dark_boost_slider,
                mask_threshold_slider,
                edge_feather_slider,
                include_thin_text_chk,
                retouch_logo_ghosts_chk,
                retouch_threshold_slider,
                retouch_dilate_slider,
            ],
            outputs=[cleaned_video_player, video_batch_log_box, header_status],
        )

        # --- Extra 1: Retoque manual (pincel) ---
        refresh_output_btn.click(
            fn=refresh_retouch_outputs,
            inputs=[output_dropdown],
            outputs=[output_dropdown, header_status],
            show_progress="hidden",
        )
        output_dropdown.input(
            fn=load_from_output_dropdown,
            inputs=[output_dropdown],
            outputs=[
                retouch_editor,
                retouch_manual_state,
                retouch_slider_compare,
                retouch_preview_cache,
                retouch_info_md,
            ],
        )
        preview_retouch_btn.click(
            fn=preview_retouch,
            inputs=[retouch_editor, retouch_manual_state, retouch_dilate_manual],
            outputs=[retouch_slider_compare, retouch_preview_cache, retouch_info_md],
        )
        overwrite_retouch_btn.click(
            fn=execute_and_overwrite_retouch,
            inputs=[retouch_editor, retouch_manual_state, retouch_preview_cache, retouch_dilate_manual],
            outputs=[
                retouch_editor,
                retouch_manual_state,
                retouch_slider_compare,
                retouch_preview_cache,
                retouch_info_md,
                header_status,
            ],
        )

        # --- Extra 2: Crear plantilla manual ---
        tmpl_folder_radio.input(
            fn=refresh_template_folder_photos,
            inputs=[tmpl_folder_radio, tmpl_photo_dropdown],
            outputs=[tmpl_photo_dropdown, header_status],
        )
        refresh_tmpl_photos_btn.click(
            fn=refresh_template_folder_photos,
            inputs=[tmpl_folder_radio, tmpl_photo_dropdown],
            outputs=[tmpl_photo_dropdown, header_status],
            show_progress="hidden",
        )
        tmpl_photo_dropdown.input(
            fn=load_for_template_dropdown,
            inputs=[tmpl_folder_radio, tmpl_photo_dropdown],
            outputs=[tmpl_editor, tmpl_source_state, tmpl_info_md],
        )
        manual_upload_btn.upload(
            fn=load_from_manual_upload,
            inputs=[manual_upload_btn],
            outputs=[tmpl_photo_dropdown, tmpl_editor, tmpl_source_state, tmpl_info_md],
        )
        test_tmpl_btn.click(
            fn=test_mask_on_single_photo,
            inputs=[tmpl_editor, tmpl_source_state, tmpl_dilate_slider],
            outputs=[tmpl_slider_compare, tmpl_mask_preview, tmpl_info_md],
        )
        mask_preset_radio.change(
            fn=toggle_custom_mask_name,
            inputs=[mask_preset_radio],
            outputs=[custom_mask_textbox],
        )
        save_mask_btn.click(
            fn=save_mask_template,
            inputs=[
                tmpl_editor,
                tmpl_source_state,
                mask_preset_radio,
                custom_mask_textbox,
                tmpl_dilate_slider,
                bake_dilation_chk,
            ],
            outputs=[tmpl_info_md, specific_mask_dropdown, header_status],
        )

        # --- Extra 3: Lote con plantilla manual ---
        batch_two_step_chk.change(
            fn=toggle_two_step_controls,
            inputs=[batch_two_step_chk],
            outputs=[batch_unblend_model_dropdown],
        )
        refresh_models_btn.click(
            fn=refresh_unblend_models_dropdown,
            inputs=[batch_unblend_model_dropdown],
            outputs=[batch_unblend_model_dropdown, header_status],
            show_progress="hidden",
        )
        batch_mode_radio.change(
            fn=toggle_batch_mode,
            inputs=[batch_mode_radio],
            outputs=[specific_mask_dropdown],
            show_progress="hidden",
        )
        refresh_masks_btn.click(
            fn=refresh_masks_dropdown,
            inputs=[specific_mask_dropdown],
            outputs=[specific_mask_dropdown, header_status],
            show_progress="hidden",
        )
        run_batch_btn.click(
            fn=run_manual_template_batch_processing,
            inputs=[
                batch_two_step_chk,
                batch_unblend_model_dropdown,
                batch_mode_radio,
                specific_mask_dropdown,
                batch_dilate_slider,
                skip_processed_chk,
                output_format_radio,
            ],
            outputs=[batch_log_box, output_dropdown, header_status],
        )

    return demo


if __name__ == "__main__":
    import os

    ensure_directories()
    port = int(os.environ.get("GRADIO_SERVER_PORT", "7860"))
    print(f"Iniciando LaMa Watermark Cleaner — Dispositivo detectado: {get_device_description()}")
    app = create_app()
    app.launch(
        server_name="127.0.0.1",
        server_port=port,
        theme=APP_THEME,
        css=CUSTOM_CSS,
        inbrowser=False,
    )
