from __future__ import annotations

from collections import deque
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

from alpha_unblending import (
    WatermarkModel,
    apply_step2_surgical_retouch,
    build_auto_brush_retouch_mask,
    compute_cosine_ghost_maps,
    estimate_watermark_model_from_arrays,
    find_saved_model_for_resolution,
    render_step2_brush_overlay,
    run_step1_pure_unblending,
    save_watermark_model_npz,
    select_diverse_subset_indices,
    split_dark_and_text_masks,
)
from lama_service import (
    MODELS_DIR,
    OUTPUT_DIR,
    LamaEngine,
    extract_roi_boxes,
)


@dataclass
class VideoMetadata:
    path: Path
    width: int
    height: int
    fps: float
    frame_count: int
    duration_s: float
    has_audio: bool


def probe_video_metadata(video_path: str | Path) -> VideoMetadata:
    """Obtiene dimensiones, FPS, número de cuadros, duración y presencia de pista de audio."""
    p = Path(video_path)
    if not p.exists():
        raise FileNotFoundError(f"No existe el archivo de video: {p}")

    cap = cv2.VideoCapture(str(p))
    if not cap.isOpened():
        raise RuntimeError(f"No se pudo abrir el video con OpenCV: {p.name}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    if fps <= 0.5 or fps > 240.0 or np.isnan(fps):
        fps = 30.0
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    if frame_count <= 0:
        frame_count = 1
    duration_s = frame_count / fps

    has_audio = False
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is not None:
        proc = subprocess.run(
            [ffmpeg_bin, "-hide_banner", "-i", str(p)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            timeout=15,
            check=False,
        )
        info_txt = proc.stderr.decode("utf-8", errors="ignore")
        has_audio = "Audio:" in info_txt

    return VideoMetadata(
        path=p,
        width=width,
        height=height,
        fps=fps,
        frame_count=frame_count,
        duration_s=duration_s,
        has_audio=has_audio,
    )


def sample_diverse_video_frames(
    video_path: str | Path,
    max_candidates: int = 72,
    target_diverse: int = 36,
) -> Tuple[np.ndarray, VideoMetadata]:
    """
    Muestrea cuadros a lo largo del video, descarta fundidos a negro o cuadros planos
    y selecciona hasta `target_diverse` cuadros con máxima diversidad de fondo.
    """
    meta = probe_video_metadata(video_path)
    cap = cv2.VideoCapture(str(meta.path))
    if not cap.isOpened():
        raise RuntimeError(f"No se pudo leer frames de: {meta.path.name}")

    total = max(1, meta.frame_count)
    n_cand = min(total, max(8, int(max_candidates)))
    cand_indices = np.unique(np.linspace(0, max(0, total - 1), n_cand, dtype=int))

    frames_rgb: List[np.ndarray] = []
    fallback_frames: List[np.ndarray] = []

    for f_idx in cand_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(f_idx))
        ok, bgr = cap.read()
        if not ok or bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if rgb.shape[1] != meta.width or rgb.shape[0] != meta.height:
            rgb = cv2.resize(rgb, (meta.width, meta.height), interpolation=cv2.INTER_AREA)
        fallback_frames.append(rgb)
        # Evitar fundidos a negro o pantallas blancas uniformes
        if float(rgb.std()) >= 7.5:
            frames_rgb.append(rgb)

    cap.release()

    usable = frames_rgb if len(frames_rgb) >= 4 else fallback_frames
    if len(usable) < 2:
        raise ValueError(
            f"El video '{meta.path.name}' tiene muy pocos cuadros legibles ({len(usable)}) para extraer la marca."
        )

    arr = np.stack(usable, axis=0)
    if arr.shape[0] > target_diverse:
        thumbs = np.stack(
            [cv2.resize(im, (32, 32), interpolation=cv2.INTER_AREA) for im in arr],
            axis=0,
        ).astype(np.float32) / 255.0
        sel = select_diverse_subset_indices(thumbs, max_count=target_diverse)
        arr = arr[sel]

    return arr, meta


class OpticalFlowTemporalStabilizer:
    """
    Estabilizador temporal guiado por flujo óptico (Farneback backward warp sobre contexto limpio)
    aplicado EXCLUSIVAMENTE dentro de los píxeles `mask > 0` de cada ROI.
    - Calcula el flujo sobre los cuadros ya sin marca estática para que restos fijos no frenen los vectores `(vx, vy)`.
    - Cuando el movimiento de cámara descubre fondo real limpio del cuadro `t-1` bajo la marca, propaga con mayor
      peso esa textura real; donde `t-1` también fue restaurado, estabiliza la síntesis de LaMa sin parpadeo.
    """

    def __init__(self, temporal_weight: float = 0.42) -> None:
        self.temporal_weight = float(np.clip(temporal_weight, 0.0, 0.78))
        self._prev_clean_gray: Optional[np.ndarray] = None
        self._prev_s1_gray: Optional[np.ndarray] = None
        self._prev_final_u8: Optional[np.ndarray] = None
        self._prev_mask_f32: Optional[np.ndarray] = None

    def reset(self) -> None:
        self._prev_clean_gray = None
        self._prev_s1_gray = None
        self._prev_final_u8 = None
        self._prev_mask_f32 = None

    def stabilize_frame(
        self,
        curr_s1_u8: np.ndarray,
        curr_lama_u8: np.ndarray,
        mask_u8: np.ndarray,
    ) -> np.ndarray:
        curr_s1_gray = cv2.cvtColor(curr_s1_u8, cv2.COLOR_RGB2GRAY)
        # Suavizar ligeramente dentro de mask_u8 para que el flujo siga el movimiento global del entorno limpio
        curr_clean_gray = cv2.cvtColor(curr_lama_u8, cv2.COLOR_RGB2GRAY)
        curr_mask_f = (mask_u8 > 0).astype(np.float32)

        if not np.any(mask_u8):
            self._prev_clean_gray = curr_s1_gray
            self._prev_s1_gray = curr_s1_gray
            self._prev_final_u8 = curr_s1_u8.copy()
            self._prev_mask_f32 = curr_mask_f
            return curr_s1_u8

        if (
            self._prev_clean_gray is None
            or self._prev_s1_gray is None
            or self._prev_final_u8 is None
            or self._prev_mask_f32 is None
        ):
            out_first = curr_lama_u8.copy()
            out_first[mask_u8 == 0] = curr_s1_u8[mask_u8 == 0]
            self._prev_clean_gray = cv2.cvtColor(out_first, cv2.COLOR_RGB2GRAY)
            self._prev_s1_gray = curr_s1_gray
            self._prev_final_u8 = out_first.copy()
            self._prev_mask_f32 = curr_mask_f
            return out_first

        out_u8 = curr_lama_u8.copy()
        boxes = extract_roi_boxes(mask_u8, merge_radius_px=44, context_pad_px=44)

        for (x0, y0, x1, y1) in boxes:
            roi_mask = mask_u8[y0:y1, x0:x1] > 0
            if not np.any(roi_mask):
                continue

            g_curr_flow = curr_clean_gray[y0:y1, x0:x1]
            g_prev_flow = self._prev_clean_gray[y0:y1, x0:x1]
            g_curr_s1 = curr_s1_gray[y0:y1, x0:x1]
            g_prev_s1 = self._prev_s1_gray[y0:y1, x0:x1]

            prev_rgb = self._prev_final_u8[y0:y1, x0:x1].astype(np.float32)
            curr_rgb = out_u8[y0:y1, x0:x1].astype(np.float32)

            flow = cv2.calcOpticalFlowFarneback(
                g_curr_flow,
                g_prev_flow,
                None,
                pyr_scale=0.5,
                levels=3,
                winsize=23,
                iterations=3,
                poly_n=7,
                poly_sigma=1.5,
                flags=0,
            )
            rh, rw = g_curr_flow.shape[:2]
            grid_x, grid_y = np.meshgrid(np.arange(rw, dtype=np.float32), np.arange(rh, dtype=np.float32))
            map_x = grid_x + flow[:, :, 0]
            map_y = grid_y + flow[:, :, 1]

            warped_prev_rgb = cv2.remap(
                prev_rgb,
                map_x,
                map_y,
                interpolation=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            )
            warped_prev_s1 = cv2.remap(
                g_prev_s1.astype(np.float32),
                map_x,
                map_y,
                interpolation=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            )

            clean_ctx = ~roi_mask
            if np.count_nonzero(clean_ctx) >= 32:
                warp_err = float(
                    np.mean(np.abs(warped_prev_s1[clean_ctx] - g_curr_s1.astype(np.float32)[clean_ctx]))
                )
            else:
                warp_err = 0.0

            if warp_err > 18.0:
                continue

            w_prev = self.temporal_weight * float(np.exp(-warp_err / 14.0))
            blended = (1.0 - w_prev) * curr_rgb + w_prev * warped_prev_rgb
            out_u8[y0:y1, x0:x1][roi_mask] = np.clip(np.round(blended[roi_mask]), 0, 255).astype(np.uint8)

        # Garantía estricta: fuera de mask_u8 se conserva curr_s1_u8 bit a bit
        outside = mask_u8 == 0
        out_u8[outside] = curr_s1_u8[outside]

        self._prev_clean_gray = cv2.cvtColor(out_u8, cv2.COLOR_RGB2GRAY)
        self._prev_s1_gray = curr_s1_gray
        self._prev_final_u8 = out_u8.copy()
        self._prev_mask_f32 = curr_mask_f
        return out_u8


def build_video_base_retouch_mask(
    sample_frames_u8: np.ndarray,
    model: WatermarkModel,
    dark_u8_base: np.ndarray,
    text_u8_base: np.ndarray,
    alpha_scale: float = 1.0,
    dark_boost: float = 1.03,
    threshold: float = 0.10,
    feather_px: float = 1.5,
    include_thin_text: bool = True,
    retouch_logo_ghosts: bool = True,
    cosine_threshold: float = 0.80,
    brush_radius_px: int = 1,
) -> np.ndarray:
    """
    Construye una máscara base estática para todo el video a partir de cuadros diversos muestreados:
      - Incluye trazos finos, núcleos opacos y bordes donde el residuo post-Paso 1 reaparece en >= 28%
        de los cuadros muestreados.
      - Al mantenerse activa de forma constante en el 100% de los cuadros del video, elimina de raíz el
        parpadeo de encendido/apagado (*popping*) cuando objetos o ramas cruzan detrás de la marca.
    """
    n_s = int(sample_frames_u8.shape[0])
    step = max(1, n_s // 16)
    sub_frames = sample_frames_u8[::step][:16]
    acc = np.zeros((model.height, model.width), dtype=np.float32)

    for fr_u8 in sub_frames:
        pil_f = Image.fromarray(fr_u8, mode="RGB")
        s1_pil, _, _, _ = run_step1_pure_unblending(
            pil_f,
            model,
            alpha_scale=alpha_scale,
            dark_boost=dark_boost,
            threshold=threshold,
            feather_px=feather_px,
            refine_jpg_edges=True,
            auto_tune_photo_alpha=False,
        )
        m_f = build_auto_brush_retouch_mask(
            s1_pil,
            model=model,
            dark_u8=dark_u8_base,
            text_u8=text_u8_base,
            cosine_threshold=cosine_threshold,
            brush_radius_px=brush_radius_px,
            retouch_thin_text=include_thin_text,
            retouch_logo_ghosts=retouch_logo_ghosts,
        )
        acc += (m_f > 0).astype(np.float32)

    freq = acc / max(1, len(sub_frames))
    base_mask = (freq >= 0.28).astype(np.uint8) * 255

    # Asegurar cobertura uniforme de trazos finos persistentes si están habilitados
    if include_thin_text and np.any(text_u8_base):
        ker3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        text_persistent = ((text_u8_base > 0) & (freq >= 0.15)).astype(np.uint8) * 255
        if np.any(text_persistent):
            base_mask = np.maximum(base_mask, cv2.dilate(text_persistent, ker3, iterations=1))

    return base_mask


def extract_and_preview_video_watermark(
    video_path: str | Path,
    force_recalc: bool = False,
    threshold: float = 0.10,
    num_iterations: int = 200,
    alpha_scale: float = 1.0,
    dark_boost: float = 1.03,
    feather_px: float = 1.5,
    include_thin_text: bool = True,
    retouch_logo_ghosts: bool = True,
    cosine_threshold: float = 0.80,
    brush_radius_px: int = 1,
    models_dir: Path = MODELS_DIR,
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> Tuple[WatermarkModel, VideoMetadata, Image.Image, Image.Image, Image.Image, Image.Image, float]:
    """
    Extrae (o carga desde `models/`) el modelo matemático universal de un video y genera
    una vista previa inmediata sobre un cuadro representativo:
    Devuelve `(model, meta, orig_pil, step1_pil, red_mask_pil, step2_pil, cov_pct)`.
    """
    p = Path(video_path)
    if progress_cb is not None:
        progress_cb(0.05, f"Muestreando cuadros diversos de {p.name}...")

    frames_arr, meta = sample_diverse_video_frames(p, max_candidates=72, target_diverse=36)
    vid_tag = f"vid_{meta.width}x{meta.height}_{p.stem[:18]}"

    model: Optional[WatermarkModel] = None
    if not force_recalc:
        model = find_saved_model_for_resolution(
            meta.width, meta.height, models_dir=models_dir, group_key=vid_tag
        )

    if model is None:
        model = estimate_watermark_model_from_arrays(
            frames_arr,
            threshold=threshold,
            num_iterations=num_iterations,
            group_key_tag=vid_tag,
            progress_cb=progress_cb,
        )
        save_watermark_model_npz(model, models_dir=models_dir)

    mid_frame_u8 = frames_arr[len(frames_arr) // 2]
    orig_pil = Image.fromarray(mid_frame_u8, mode="RGB")

    step1_pil, dark_u8, text_u8, _ = run_step1_pure_unblending(
        orig_pil,
        model,
        alpha_scale=alpha_scale,
        dark_boost=dark_boost,
        threshold=threshold,
        feather_px=feather_px,
        refine_jpg_edges=True,
        auto_tune_photo_alpha=False,
    )
    step2_pil, red_overlay_pil, cov_pct, _ = apply_step2_surgical_retouch(
        step1_pil,
        model=model,
        dark_u8=dark_u8,
        text_u8=text_u8,
        retouch_threshold=cosine_threshold,
        retouch_dilate_px=brush_radius_px,
        include_thin_text=include_thin_text,
        retouch_logo_ghosts=retouch_logo_ghosts,
    )
    return model, meta, orig_pil, step1_pil, red_overlay_pil, step2_pil, cov_pct


def clean_video_file(
    video_path: str | Path,
    output_path: Optional[str | Path] = None,
    model: Optional[WatermarkModel] = None,
    mode: str = "two_step_antiflicker",
    alpha_scale: float = 1.0,
    dark_boost: float = 1.03,
    threshold: float = 0.10,
    feather_px: float = 1.5,
    include_thin_text: bool = True,
    retouch_logo_ghosts: bool = True,
    cosine_threshold: float = 0.80,
    brush_radius_px: int = 1,
    temporal_stabilization: bool = True,
    models_dir: Path = MODELS_DIR,
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> Dict[str, object]:
    """
    Limpia un video completo en streaming (memoria RAM constante):
      - `mode='two_step_antiflicker'`: Paso 1 matemático + Paso 2 LaMa por ROI con estabilización temporal por flujo óptico.
      - `mode='step1_only'`: Solo Paso 1 matemático ultra-rápido.
      - Re-muxea la pista de audio original intacta mediante `ffmpeg` hacia `output/<nombre>.mp4`.
    """
    in_path = Path(video_path)
    if output_path is None:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        out_path = OUTPUT_DIR / f"{in_path.stem}.mp4"
    else:
        out_path = Path(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

    meta = probe_video_metadata(in_path)
    if model is None or (model.width, model.height) != (meta.width, meta.height):
        model, meta, _, _, _, _, _ = extract_and_preview_video_watermark(
            in_path,
            force_recalc=False,
            threshold=threshold,
            alpha_scale=alpha_scale,
            dark_boost=dark_boost,
            feather_px=feather_px,
            include_thin_text=include_thin_text,
            retouch_logo_ghosts=retouch_logo_ghosts,
            cosine_threshold=cosine_threshold,
            brush_radius_px=brush_radius_px,
            models_dir=models_dir,
            progress_cb=(lambda f, d: progress_cb(0.20 * f, d)) if progress_cb else None,
        )

    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None:
        raise RuntimeError("No se encontró ffmpeg en PATH para codificar el video de salida.")

    dark_u8_base, text_u8_base, _ = split_dark_and_text_masks(
        model, threshold=float(threshold), text_dilate_px=1
    )
    use_step2 = mode != "step1_only"
    base_video_mask_u8 = np.zeros((meta.height, meta.width), dtype=np.uint8)
    if use_step2 and temporal_stabilization:
        LamaEngine.instance().get_model()
        sample_frames_for_mask, _ = sample_diverse_video_frames(
            in_path, max_candidates=48, target_diverse=16
        )
        base_video_mask_u8 = build_video_base_retouch_mask(
            sample_frames_for_mask,
            model=model,
            dark_u8_base=dark_u8_base,
            text_u8_base=text_u8_base,
            alpha_scale=alpha_scale,
            dark_boost=dark_boost,
            threshold=threshold,
            feather_px=feather_px,
            include_thin_text=include_thin_text,
            retouch_logo_ghosts=retouch_logo_ghosts,
            cosine_threshold=cosine_threshold,
            brush_radius_px=brush_radius_px,
        )
        del sample_frames_for_mask
    elif use_step2:
        LamaEngine.instance().get_model()

    stabilizer = OpticalFlowTemporalStabilizer(temporal_weight=0.42 if temporal_stabilization else 0.0)

    cap = cv2.VideoCapture(str(in_path))
    if not cap.isOpened():
        raise RuntimeError(f"No se pudo abrir {in_path.name} para lectura en streaming.")

    t_start = time.perf_counter()
    frames_written = 0
    lama_frames = 0
    cov_sum = 0.0

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_dir_p = Path(tmpdir)
        tmp_silent_mp4 = tmp_dir_p / "clean_video_silent.mp4"
        ff_log_path = tmp_dir_p / "ffmpeg_encode.log"

        enc_cmd = [
            ffmpeg_bin,
            "-y",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{meta.width}x{meta.height}",
            "-r",
            f"{meta.fps:.6f}",
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-crf",
            "18",
            "-preset",
            "fast",
            "-pix_fmt",
            "yuv420p",
            str(tmp_silent_mp4),
        ]

        # Redirigir stderr a archivo temporal evita cualquier bloqueo de pipe en Windows
        with open(ff_log_path, "wb") as ff_log_file:
            proc = subprocess.Popen(
                enc_cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=ff_log_file,
            )
            assert proc.stdin is not None

            try:
                def _read_and_prepare_step1() -> Optional[Tuple[np.ndarray, Image.Image, np.ndarray]]:
                    ok_r, bgr_r = cap.read()
                    if not ok_r or bgr_r is None:
                        return None
                    rgb_r = cv2.cvtColor(bgr_r, cv2.COLOR_BGR2RGB)
                    if rgb_r.shape[1] != meta.width or rgb_r.shape[0] != meta.height:
                        rgb_r = cv2.resize(rgb_r, (meta.width, meta.height), interpolation=cv2.INTER_AREA)
                    orig_p = Image.fromarray(rgb_r, mode="RGB")
                    s1_p, _, _, _ = run_step1_pure_unblending(
                        orig_p,
                        model,
                        alpha_scale=alpha_scale,
                        dark_boost=dark_boost,
                        threshold=threshold,
                        feather_px=feather_px,
                        refine_jpg_edges=True,
                        auto_tune_photo_alpha=False,
                    )
                    s1_arr = np.array(s1_p, dtype=np.uint8)
                    if not use_step2:
                        return s1_arr, s1_p, np.zeros((meta.height, meta.width), dtype=np.uint8)
                    c_maps = compute_cosine_ghost_maps(s1_p, model)
                    raw_m = build_auto_brush_retouch_mask(
                        s1_p,
                        model=model,
                        dark_u8=dark_u8_base,
                        text_u8=text_u8_base,
                        cosine_threshold=cosine_threshold,
                        brush_radius_px=brush_radius_px,
                        retouch_thin_text=include_thin_text,
                        retouch_logo_ghosts=retouch_logo_ghosts,
                        precomputed_maps=c_maps,
                    )
                    return s1_arr, s1_p, raw_m

                def _emit_processed_frame(
                    prev_m: np.ndarray,
                    curr_pack: Tuple[np.ndarray, Image.Image, np.ndarray],
                    next_m: np.ndarray,
                ) -> None:
                    nonlocal frames_written, lama_frames, cov_sum
                    s1_u8, s1_pil, curr_m = curr_pack
                    if not use_step2:
                        final_u8 = s1_u8
                    else:
                        if temporal_stabilization:
                            # Histéresis temporal de 3 cuadros (voto >= 2 de 3) + máscara base estática del video:
                            # elimina cualquier parpadeo de 1 cuadro (0->1->0 o 1->0->1).
                            votes = (
                                (prev_m > 0).astype(np.uint8)
                                + (curr_m > 0).astype(np.uint8)
                                + (next_m > 0).astype(np.uint8)
                            )
                            dyn_on = (votes >= 2) & (base_video_mask_u8 == 0)
                            mask_u8 = np.where((base_video_mask_u8 > 0) | dyn_on, 255, 0).astype(np.uint8)
                        else:
                            mask_u8 = curr_m

                        cov_pct = (float(np.count_nonzero(mask_u8)) / max(1, mask_u8.size)) * 100.0
                        cov_sum += cov_pct
                        if not np.any(mask_u8):
                            final_u8 = stabilizer.stabilize_frame(s1_u8, s1_u8, mask_u8)
                        else:
                            lama_frames += 1
                            lama_pil = LamaEngine.instance().predict_roi_upscaled(
                                s1_pil, mask_u8, upscale_below_px=540, use_refinement=False
                            )
                            lama_u8 = np.array(lama_pil, dtype=np.uint8)
                            if temporal_stabilization:
                                final_u8 = stabilizer.stabilize_frame(s1_u8, lama_u8, mask_u8)
                            else:
                                final_u8 = lama_u8

                    proc.stdin.write(final_u8.tobytes())
                    frames_written += 1

                    if progress_cb is not None and (
                        frames_written % 5 == 0 or frames_written == meta.frame_count
                    ):
                        frac = 0.20 + 0.74 * min(1.0, frames_written / max(1, meta.frame_count))
                        progress_cb(
                            frac,
                            f"Procesando cuadro {frames_written}/{meta.frame_count} ({in_path.name})",
                        )

                # Buffer deslizante O(1) RAM de 3 cuadros [prev, curr, next]
                first_pack = _read_and_prepare_step1()
                if first_pack is not None:
                    second_pack = _read_and_prepare_step1()
                    if second_pack is None:
                        _emit_processed_frame(first_pack[2], first_pack, first_pack[2])
                    else:
                        # Emitir cuadro 0 con (m_0, pack_0, m_1)
                        _emit_processed_frame(first_pack[2], first_pack, second_pack[2])
                        window: deque[Tuple[np.ndarray, Image.Image, np.ndarray]] = deque(
                            [first_pack, second_pack], maxlen=3
                        )
                        while True:
                            nxt_pack = _read_and_prepare_step1()
                            if nxt_pack is None:
                                break
                            window.append(nxt_pack)
                            _emit_processed_frame(window[0][2], window[1], window[2][2])
                        # Emitir último cuadro con (m_{T-2}, pack_{T-1}, m_{T-1})
                        _emit_processed_frame(window[-2][2], window[-1], window[-1][2])
            finally:
                cap.release()
                proc.stdin.close()
                ret_enc = proc.wait(timeout=60)

        if ret_enc != 0 or not tmp_silent_mp4.exists():
            err_txt = ff_log_path.read_text(encoding="utf-8", errors="ignore")[-800:]
            raise RuntimeError(f"Error al codificar video limpio con ffmpeg: {err_txt}")

        # Re-muxear audio original intacto si existe
        audio_preserved = False
        if meta.has_audio:
            if progress_cb is not None:
                progress_cb(0.96, "Copiando pista de audio original sin pérdida...")
            mux_copy_cmd = [
                ffmpeg_bin,
                "-y",
                "-i",
                str(tmp_silent_mp4),
                "-i",
                str(in_path),
                "-map",
                "0:v:0",
                "-map",
                "1:a:0?",
                "-c:v",
                "copy",
                "-c:a",
                "copy",
                "-movflags",
                "+faststart",
                "-shortest",
                str(out_path),
            ]
            mux_res = subprocess.run(
                mux_copy_cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                timeout=60,
                check=False,
            )
            if mux_res.returncode == 0 and out_path.exists():
                audio_preserved = True
            else:
                # Respaldo: transcodificar audio a AAC si el códec original (ej. PCM en .mov/.avi) no cabe en MP4
                mux_aac_cmd = [
                    ffmpeg_bin,
                    "-y",
                    "-i",
                    str(tmp_silent_mp4),
                    "-i",
                    str(in_path),
                    "-map",
                    "0:v:0",
                    "-map",
                    "1:a:0?",
                    "-c:v",
                    "copy",
                    "-c:a",
                    "aac",
                    "-b:a",
                    "192k",
                    "-movflags",
                    "+faststart",
                    "-shortest",
                    str(out_path),
                ]
                mux_res2 = subprocess.run(
                    mux_aac_cmd,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                    timeout=60,
                    check=False,
                )
                if mux_res2.returncode == 0 and out_path.exists():
                    audio_preserved = True

        if not audio_preserved:
            shutil.copy2(tmp_silent_mp4, out_path)

    elapsed_s = time.perf_counter() - t_start
    if progress_cb is not None:
        progress_cb(1.0, f"Video guardado en output/{out_path.name} ({elapsed_s:.1f} s).")

    return {
        "input_video": in_path.name,
        "output_path": str(out_path),
        "width": meta.width,
        "height": meta.height,
        "fps": round(meta.fps, 3),
        "frames_processed": frames_written,
        "lama_frames": lama_frames,
        "avg_mask_pct": round(cov_sum / max(1, frames_written), 3) if use_step2 else 0.0,
        "had_input_audio": meta.has_audio,
        "audio_preserved": audio_preserved,
        "elapsed_seconds": round(elapsed_s, 2),
    }
