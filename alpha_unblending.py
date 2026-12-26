from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

from lama_service import (
    INPUT_DIR,
    MODELS_DIR,
    SUPPORTED_IMAGE_EXTS,
    LamaEngine,
    get_compute_device,
    load_image_exif_safe,
)

# Máximo de fotos cargadas simultáneamente en el tensor de optimización
# para mantener VRAM/RAM acotada incluso en lotes muy grandes.
MAX_ESTIMATION_IMAGES = 36
MAX_ALPHA_CAP = 0.955
MODEL_SCHEMA_VERSION = 2
MIN_STANDALONE_GROUP_IMAGES = 10


def _resolution_scale_factor(width: int, height: int) -> float:
    """Factor de escala invariante a la resolución (1.0 en ~400-540 px hasta 5.0 en 4K+)."""
    return float(np.clip(min(int(width), int(height)) / 540.0, 1.0, 5.0))


@dataclass
class ResolutionGroup:
    width: int
    height: int
    filenames: List[str]
    cluster_suffix: str = ""
    clean_excluded: List[str] = field(default_factory=list)

    @property
    def key(self) -> str:
        base = f"{self.width}x{self.height}"
        return f"{base}_{self.cluster_suffix}" if self.cluster_suffix else base

    @property
    def count(self) -> int:
        return len(self.filenames)

    @property
    def label(self) -> str:
        orient = "Vertical" if self.height >= self.width else "Horizontal"
        tag = f" [Marca {self.cluster_suffix.upper()}]" if self.cluster_suffix else ""
        clean_note = f" (+{len(self.clean_excluded)} limpias omitidas)" if self.clean_excluded else ""
        warn = " ⚠️ (pocas fotos; recomendado ≥ 5)" if self.count < 5 else ""
        return f"{self.width} × {self.height} px{tag} ({orient}) — {self.count} foto(s){clean_note}{warn}"


@dataclass
class WatermarkModel:
    width: int
    height: int
    num_images_used: int
    # Mapa continuo [0, 1] de magnitud de mediana de gradientes para umbralizar máscara
    detection_score: np.ndarray  # float32 (H, W) en [0, 1]
    # Máscara binaria base (0 o 255) usada durante la optimización con Adam
    optimized_mask: np.ndarray  # uint8 (H, W)
    # Mapa de opacidad optimizado en [0, 0.955], estrictamente 0 fuera de la máscara
    alpha_map: np.ndarray  # float32 (H, W)
    # Mapa de color RGB optimizado de la marca en [0, 255]
    w_map: np.ndarray  # float32 (H, W, 3)
    # Exponente físico de composición tonal I^gamma = (1-alpha)*O^gamma + alpha*W^gamma
    blend_gamma: float = 1.0
    # Identificador de grupo/sub-marca (ej. '1280x860_m1' o '')
    group_key_tag: str = ""
    # Umbral con el que fue optimizado el modelo
    trained_threshold: float = 0.10
    # Historial del loss por iteración durante la optimización Adam
    loss_history: List[float] = field(default_factory=list)
    device_used: str = "cpu"
    # Parámetros activos guardados junto con el modelo .npz para reutilizar en lotes de 2 pasos
    active_alpha_scale: float = 1.0
    active_dark_boost: float = 1.03
    active_threshold: float = 0.10
    active_feather_px: float = 1.5
    active_use_lama_text: bool = True
    active_text_dilate_px: int = 1
    active_refine_jpg: bool = True
    active_auto_tune_alpha: bool = False
    active_lama_edge_post: bool = False
    active_retouch_threshold: float = 0.80
    active_retouch_dilate_px: int = 1
    active_include_thin_text: bool = True
    active_retouch_logo_ghosts: bool = True
    saved_filename: str = ""
    schema_version: int = MODEL_SCHEMA_VERSION

    @property
    def resolution_key(self) -> str:
        return self.group_key_tag if self.group_key_tag else f"{self.width}x{self.height}"


# Caché global en memoria de modelos .npz cargados al iniciar la app o calculados en la sesión
_LOADED_MODELS_CACHE: Dict[str, WatermarkModel] = {}


def get_model_npz_path(
    width: int,
    height: int,
    models_dir: Path = MODELS_DIR,
    group_key: Optional[str] = None,
) -> Path:
    """Devuelve la ruta `models/unblend_<key>.npz` para una resolución o sub-marca."""
    models_dir.mkdir(parents=True, exist_ok=True)
    key = group_key.strip() if group_key else f"{int(width)}x{int(height)}"
    return models_dir / f"unblend_{key}.npz"


def save_watermark_model_npz(
    model: WatermarkModel,
    models_dir: Path = MODELS_DIR,
    custom_name: Optional[str] = None,
) -> Path:
    """
    Guarda en `models/unblend_<key>.npz` los mapas (`alpha`, `W`, `gamma`, `mask`, `detection_score`)
    y todos los parámetros activos, actualizando también la caché en memoria.
    """
    if custom_name:
        models_dir.mkdir(parents=True, exist_ok=True)
        fname = custom_name if custom_name.endswith(".npz") else f"{custom_name}.npz"
        out_path = models_dir / fname
    else:
        out_path = get_model_npz_path(
            model.width,
            model.height,
            models_dir=models_dir,
            group_key=model.group_key_tag or None,
        )
    model.saved_filename = out_path.name

    np.savez_compressed(
        out_path,
        width=np.int32(model.width),
        height=np.int32(model.height),
        num_images_used=np.int32(model.num_images_used),
        detection_score=model.detection_score.astype(np.float32),
        optimized_mask=model.optimized_mask.astype(np.uint8),
        alpha_map=model.alpha_map.astype(np.float32),
        w_map=model.w_map.astype(np.float32),
        blend_gamma=np.float32(model.blend_gamma),
        group_key_tag=np.array(str(model.group_key_tag)),
        trained_threshold=np.float32(model.trained_threshold),
        loss_history=np.array(model.loss_history, dtype=np.float32),
        device_used=np.array(str(model.device_used)),
        active_alpha_scale=np.float32(model.active_alpha_scale),
        active_dark_boost=np.float32(model.active_dark_boost),
        active_threshold=np.float32(model.active_threshold),
        active_feather_px=np.float32(model.active_feather_px),
        active_use_lama_text=np.bool_(model.active_use_lama_text),
        active_text_dilate_px=np.int32(model.active_text_dilate_px),
        active_refine_jpg=np.bool_(model.active_refine_jpg),
        active_auto_tune_alpha=np.bool_(model.active_auto_tune_alpha),
        active_lama_edge_post=np.bool_(model.active_lama_edge_post),
        active_retouch_threshold=np.float32(model.active_retouch_threshold),
        active_retouch_dilate_px=np.int32(model.active_retouch_dilate_px),
        active_include_thin_text=np.bool_(model.active_include_thin_text),
        active_retouch_logo_ghosts=np.bool_(model.active_retouch_logo_ghosts),
        schema_version=np.int32(MODEL_SCHEMA_VERSION),
    )
    model.schema_version = MODEL_SCHEMA_VERSION
    _LOADED_MODELS_CACHE[out_path.name] = model
    return out_path


def load_watermark_model_npz(npz_path: str | Path, allow_legacy: bool = False) -> WatermarkModel:
    """Carga un modelo `WatermarkModel` completo y sus parámetros activos desde un archivo `.npz`."""
    p = Path(npz_path)
    with np.load(p, allow_pickle=False) as data:
        schema_ver = int(data["schema_version"]) if "schema_version" in data else 1
        if not allow_legacy and schema_ver < MODEL_SCHEMA_VERSION:
            _LOADED_MODELS_CACHE.pop(p.name, None)
            raise ValueError(
                f"Esquema de modelo obsoleto en {p.name} (v{schema_ver} < v{MODEL_SCHEMA_VERSION}); se recalculará."
            )
        width = int(data["width"])
        height = int(data["height"])
        num_images_used = int(data["num_images_used"]) if "num_images_used" in data else 0
        detection_score = data["detection_score"].astype(np.float32)
        optimized_mask = data["optimized_mask"].astype(np.uint8)
        alpha_map = data["alpha_map"].astype(np.float32)
        w_map = data["w_map"].astype(np.float32)
        blend_gamma = float(data["blend_gamma"]) if "blend_gamma" in data else 1.0
        group_key_tag = str(data["group_key_tag"].item()) if "group_key_tag" in data else ""
        trained_thr = float(data["trained_threshold"]) if "trained_threshold" in data else 0.10
        loss_hist = (
            [float(x) for x in data["loss_history"].tolist()]
            if "loss_history" in data
            else []
        )
        dev_str = str(data["device_used"].item()) if "device_used" in data else "disco (.npz)"

        model = WatermarkModel(
            width=width,
            height=height,
            num_images_used=num_images_used,
            detection_score=detection_score,
            optimized_mask=optimized_mask,
            alpha_map=alpha_map,
            w_map=w_map,
            blend_gamma=blend_gamma,
            group_key_tag=group_key_tag,
            trained_threshold=trained_thr,
            loss_history=loss_hist,
            device_used=dev_str,
            active_alpha_scale=float(data["active_alpha_scale"]) if "active_alpha_scale" in data else 1.0,
            active_dark_boost=float(data["active_dark_boost"]) if "active_dark_boost" in data else 1.03,
            active_threshold=float(data["active_threshold"]) if "active_threshold" in data else trained_thr,
            active_feather_px=float(data["active_feather_px"]) if "active_feather_px" in data else 1.5,
            active_use_lama_text=bool(data["active_use_lama_text"]) if "active_use_lama_text" in data else True,
            active_text_dilate_px=int(data["active_text_dilate_px"]) if "active_text_dilate_px" in data else 1,
            active_refine_jpg=bool(data["active_refine_jpg"]) if "active_refine_jpg" in data else True,
            active_auto_tune_alpha=bool(data["active_auto_tune_alpha"]) if "active_auto_tune_alpha" in data else False,
            active_lama_edge_post=bool(data["active_lama_edge_post"]) if "active_lama_edge_post" in data else False,
            active_retouch_threshold=float(data["active_retouch_threshold"]) if "active_retouch_threshold" in data else 0.80,
            active_retouch_dilate_px=int(data["active_retouch_dilate_px"]) if "active_retouch_dilate_px" in data else 1,
            active_include_thin_text=bool(data["active_include_thin_text"]) if "active_include_thin_text" in data else True,
            active_retouch_logo_ghosts=bool(data["active_retouch_logo_ghosts"]) if "active_retouch_logo_ghosts" in data else True,
            saved_filename=p.name,
            schema_version=schema_ver,
        )
    _LOADED_MODELS_CACHE[p.name] = model
    return model


def list_saved_unblend_models(models_dir: Path = MODELS_DIR) -> List[str]:
    """Lista los archivos `.npz` guardados en `models/` ordenados alfabéticamente."""
    if not models_dir.exists():
        return []
    return sorted(
        [p.name for p in models_dir.iterdir() if p.is_file() and p.suffix.lower() == ".npz"],
        key=lambda s: s.lower(),
    )


def load_all_saved_models(models_dir: Path = MODELS_DIR) -> Dict[str, WatermarkModel]:
    """
    Carga automáticamente en memoria todos los modelos `.npz` disponibles en `models/`
    (usado al iniciar la aplicación y al refrescar modelos).
    """
    models_dir.mkdir(parents=True, exist_ok=True)
    loaded: Dict[str, WatermarkModel] = {}
    for fname in list_saved_unblend_models(models_dir):
        fpath = models_dir / fname
        try:
            loaded[fname] = load_watermark_model_npz(fpath)
        except Exception as exc:
            print(f"[Modelos] Aviso: no se pudo cargar models/{fname}: {exc}")
    _LOADED_MODELS_CACHE.clear()
    _LOADED_MODELS_CACHE.update(loaded)
    return dict(_LOADED_MODELS_CACHE)


def get_cached_or_disk_model_by_name(
    filename: str,
    models_dir: Path = MODELS_DIR,
) -> Optional[WatermarkModel]:
    """Obtiene un modelo `.npz` vigente (v2+) desde la caché en memoria o desde `models/`."""
    if filename in _LOADED_MODELS_CACHE:
        cached_m = _LOADED_MODELS_CACHE[filename]
        if getattr(cached_m, "schema_version", 1) >= MODEL_SCHEMA_VERSION:
            return cached_m
        _LOADED_MODELS_CACHE.pop(filename, None)
    fpath = models_dir / filename
    if fpath.exists():
        try:
            return load_watermark_model_npz(fpath)
        except Exception:
            return None
    return None


def find_saved_model_for_resolution(
    width: int,
    height: int,
    models_dir: Path = MODELS_DIR,
    group_key: Optional[str] = None,
) -> Optional[WatermarkModel]:
    """
    Busca automáticamente un modelo vigente (esquema v2+) para `group_key` (ej. `1280x860_m1`)
    o para la resolución exacta `(width, height)`, ignorando cachés antiguas v1 para forzar su mejora.
    """
    if group_key:
        exact_name = f"unblend_{group_key}.npz"
        exact_m = get_cached_or_disk_model_by_name(exact_name, models_dir=models_dir)
        if exact_m is not None:
            return exact_m
        # Si es un sub-cluster específico (_m1, _m2), no devolver por error el modelo de otra marca
        if "_m" in group_key:
            return None

    expected_name = f"unblend_{int(width)}x{int(height)}.npz"
    expected_m = get_cached_or_disk_model_by_name(expected_name, models_dir=models_dir)
    if expected_m is not None:
        return expected_m

    for m in list(_LOADED_MODELS_CACHE.values()):
        if (
            getattr(m, "schema_version", 1) >= MODEL_SCHEMA_VERSION
            and (m.width, m.height) == (int(width), int(height))
            and not m.group_key_tag
        ):
            return m

    for fname in list_saved_unblend_models(models_dir):
        m = get_cached_or_disk_model_by_name(fname, models_dir=models_dir)
        if m is not None and (m.width, m.height) == (int(width), int(height)) and not m.group_key_tag:
            return m
    return None


def _median_gradient_magnitude_from_u8(imgs_u8: np.ndarray) -> np.ndarray:
    """Mapa `(H, W)` de magnitud de gradiente mediano normalizado en [0, 1] para alineación 2D entre hermanos."""
    gray = imgs_u8.astype(np.float32).mean(axis=3) / 255.0
    if gray.shape[0] == 1:
        gx = cv2.Sobel(gray[0], cv2.CV_32F, 1, 0, ksize=3) / 8.0
        gy = cv2.Sobel(gray[0], cv2.CV_32F, 0, 1, ksize=3) / 8.0
    else:
        gx = np.median([cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3) / 8.0 for g in gray], axis=0)
        gy = np.median([cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3) / 8.0 for g in gray], axis=0)
    return np.hypot(gx, gy).astype(np.float32)


def _align_sibling_gradient_maps(
    mag_target: np.ndarray,
    mag_sib: np.ndarray,
    max_shift_px: int = 16,
) -> Tuple[str, int, int, float]:
    """
    Alinea `mag_sib` `(Hs, Ws)` contra `mag_target` `(Ht, Wt)` mediante correlación cruzada normalizada 2D (`matchTemplate`)
    probando tanto traslación pura 1:1 por recorte `(crop_shift)` como reescalado ligero `(resize_shift)`.
    Devuelve `(mode, dx, dy, peak_corr)` donde `(x_target, y_target) = (x_sib + dx, y_sib + dy)`.
    """
    ht, wt = mag_target.shape[:2]
    hs, ws = mag_sib.shape[:2]

    best_mode = "crop_shift"
    best_dx, best_dy = 0, 0
    best_corr = -1.0

    # 1. Traslación 1:1 sin deformar píxeles (ideal para recortes ±1..16 px como 481x720 vs 480x720 o 600x900 vs 600x899)
    margin_x = max(max_shift_px + 4, abs(ws - wt) + 6)
    margin_y = max(max_shift_px + 4, abs(hs - ht) + 6)
    if ws - 2 * margin_x >= 48 and hs - 2 * margin_y >= 48:
        tpl = mag_sib[margin_y : hs - margin_y, margin_x : ws - margin_x]
        th, tw = tpl.shape[:2]
        if th < ht and tw < wt and float(np.std(tpl)) > 1e-4:
            res = cv2.matchTemplate(mag_target, tpl, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, max_loc = cv2.minMaxLoc(res)
            dx = int(max_loc[0]) - margin_x
            dy = int(max_loc[1]) - margin_y
            if abs(dx) <= max_shift_px + abs(ws - wt) and abs(dy) <= max_shift_px + abs(hs - ht):
                best_corr = float(max_val)
                best_dx, best_dy = dx, dy
                best_mode = "crop_shift"

    # 2. Reescalado exacto + micro-ajuste ±4 px
    sib_res = cv2.resize(mag_sib, (wt, ht), interpolation=cv2.INTER_LINEAR)
    m_r = 10
    if wt - 2 * m_r >= 48 and ht - 2 * m_r >= 48:
        tpl_r = sib_res[m_r : ht - m_r, m_r : wt - m_r]
        if float(np.std(tpl_r)) > 1e-4:
            res_r = cv2.matchTemplate(mag_target, tpl_r, cv2.TM_CCOEFF_NORMED)
            _, max_val_r, _, max_loc_r = cv2.minMaxLoc(res_r)
            dx_r = int(max_loc_r[0]) - m_r
            dy_r = int(max_loc_r[1]) - m_r
            if abs(dx_r) <= 6 and abs(dy_r) <= 6 and float(max_val_r) > best_corr + 0.03:
                best_corr = float(max_val_r)
                best_dx, best_dy = dx_r, dy_r
                best_mode = "resize_shift"

    return best_mode, best_dx, best_dy, best_corr


def _warp_array_from_sibling(
    arr: np.ndarray,
    target_w: int,
    target_h: int,
    mode: str,
    dx: int,
    dy: int,
    interp: int = cv2.INTER_LINEAR,
    border_mode: int = cv2.BORDER_CONSTANT,
    border_value: float | Tuple[float, ...] = 0.0,
) -> np.ndarray:
    """Transforma una imagen o mapa `(Hs, Ws[, C])` desde coordenadas del hermano a `(target_h, target_w)`."""
    src = (
        cv2.resize(arr, (target_w, target_h), interpolation=interp)
        if mode == "resize_shift"
        else arr
    )
    mat = np.float32([[1.0, 0.0, float(dx)], [0.0, 1.0, float(dy)]])
    return cv2.warpAffine(
        src,
        mat,
        (target_w, target_h),
        flags=interp,
        borderMode=border_mode,
        borderValue=border_value,
    )


def try_borrow_sibling_model(
    target_w: int,
    target_h: int,
    sample_images: List[np.ndarray],
    models_dir: Path = MODELS_DIR,
    max_px_diff: int = 16,
) -> Optional[WatermarkModel]:
    """
    Si un grupo pequeño (incluso de 1 sola foto) tiene una resolución hermana a ±1..16 px
    en `models/` cuya huella de bordes coincide por correlación cruzada 2D, alinea con precisión
    `(dx, dy)` y adapta ese modelo hermano robusto a `(target_w, target_h)`.
    """
    if not sample_images:
        return None

    candidates: List[WatermarkModel] = []
    for fname in list_saved_unblend_models(models_dir):
        m = get_cached_or_disk_model_by_name(fname, models_dir=models_dir)
        if m is None:
            continue
        if (m.width, m.height) == (target_w, target_h):
            continue
        if abs(m.width - target_w) <= max_px_diff and abs(m.height - target_h) <= max_px_diff:
            candidates.append(m)

    if not candidates:
        return None

    stack_u8 = np.stack(sample_images[:10], axis=0).astype(np.uint8)
    mag_target = _median_gradient_magnitude_from_u8(stack_u8)

    best_model: Optional[WatermarkModel] = None
    best_corr = -1.0
    best_mode = "crop_shift"
    best_shift = (0, 0)

    for cand in candidates:
        gx_w = cv2.Sobel(cand.alpha_map, cv2.CV_32F, 1, 0, ksize=3) / 8.0
        gy_w = cv2.Sobel(cand.alpha_map, cv2.CV_32F, 0, 1, ksize=3) / 8.0
        mag_cand = np.maximum(np.hypot(gx_w, gy_w), cand.detection_score * 0.25).astype(np.float32)
        mode, dx, dy, corr = _align_sibling_gradient_maps(
            mag_target, mag_cand, max_shift_px=max_px_diff
        )
        # Respaldo para N=1 sola foto donde el sujeto domina el fondo global: medir alineación sobre los bordes de la marca
        if len(sample_images) == 1 and corr < 0.55:
            a_sh = _warp_array_from_sibling(cand.alpha_map, target_w, target_h, mode, dx, dy)
            gx_s = cv2.Sobel(stack_u8[0].astype(np.float32).mean(axis=2) / 255.0, cv2.CV_32F, 1, 0, ksize=3) / 8.0
            gy_s = cv2.Sobel(stack_u8[0].astype(np.float32).mean(axis=2) / 255.0, cv2.CV_32F, 0, 1, ksize=3) / 8.0
            gx_a = cv2.Sobel(a_sh, cv2.CV_32F, 1, 0, ksize=3) / 8.0
            gy_a = cv2.Sobel(a_sh, cv2.CV_32F, 0, 1, ksize=3) / 8.0
            mag_a = np.hypot(gx_a, gy_a)
            em = mag_a > 0.02
            if np.count_nonzero(em) >= 40:
                mag_s1 = np.sqrt(gx_s * gx_s + gy_s * gy_s + (0.015 ** 2))
                align = float(
                    np.sum(np.abs(gx_s[em] * gx_a[em] + gy_s[em] * gy_a[em]))
                    / np.maximum(1e-5, np.sum(mag_s1[em] * mag_a[em]))
                )
                corr = max(corr, align * 1.65)

        if corr > best_corr:
            best_corr = corr
            best_model = cand
            best_mode = mode
            best_shift = (dx, dy)

    min_req_corr = 0.40 if len(sample_images) <= 2 else 0.58
    if best_model is None or best_corr < min_req_corr:
        return None

    dx, dy = best_shift
    det_res = _warp_array_from_sibling(
        best_model.detection_score, target_w, target_h, best_mode, dx, dy, interp=cv2.INTER_LINEAR
    )
    mask_res = _warp_array_from_sibling(
        best_model.optimized_mask, target_w, target_h, best_mode, dx, dy, interp=cv2.INTER_NEAREST
    )
    alpha_res = _warp_array_from_sibling(
        best_model.alpha_map, target_w, target_h, best_mode, dx, dy, interp=cv2.INTER_LINEAR
    )
    alpha_res[mask_res == 0] = 0.0
    w_res = _warp_array_from_sibling(
        best_model.w_map,
        target_w,
        target_h,
        best_mode,
        dx,
        dy,
        interp=cv2.INTER_LINEAR,
        border_mode=cv2.BORDER_CONSTANT,
        border_value=(255.0, 255.0, 255.0),
    )

    return WatermarkModel(
        width=target_w,
        height=target_h,
        num_images_used=best_model.num_images_used,
        detection_score=det_res.astype(np.float32),
        optimized_mask=np.where(mask_res > 127, 255, 0).astype(np.uint8),
        alpha_map=alpha_res.astype(np.float32),
        w_map=np.clip(w_res, 0.0, 255.0).astype(np.float32),
        blend_gamma=best_model.blend_gamma,
        trained_threshold=best_model.trained_threshold,
        loss_history=list(best_model.loss_history),
        device_used=f"{best_model.device_used} [alineado de {best_model.width}x{best_model.height} Δ=({dx:+d},{dy:+d}) r={best_corr:.2f}]",
        active_alpha_scale=best_model.active_alpha_scale,
        active_dark_boost=best_model.active_dark_boost,
        active_threshold=best_model.active_threshold,
        active_feather_px=best_model.active_feather_px,
        active_use_lama_text=best_model.active_use_lama_text,
        active_text_dilate_px=best_model.active_text_dilate_px,
        active_refine_jpg=best_model.active_refine_jpg,
        active_auto_tune_alpha=best_model.active_auto_tune_alpha,
        active_retouch_threshold=best_model.active_retouch_threshold,
        active_retouch_dilate_px=best_model.active_retouch_dilate_px,
        active_include_thin_text=best_model.active_include_thin_text,
        active_retouch_logo_ghosts=best_model.active_retouch_logo_ghosts,
        schema_version=MODEL_SCHEMA_VERSION,
    )


def _fast_exif_dimensions(image_path: Path) -> Tuple[int, int]:
    """Obtiene (ancho, alto) reales tras rotación EXIF leyendo cabecera."""
    try:
        with Image.open(image_path) as img:
            w, h = img.size
            exif = img.getexif()
            orientation = exif.get(0x0112, 1) if exif else 1
            if orientation in (5, 6, 7, 8):
                return h, w
            return w, h
    except Exception:
        img = load_image_exif_safe(image_path)
        return img.size


# Caché ligera de descriptores de gradiente 128x128 por (ruta, mtime_ns) para clustering instantáneo
_GRAD_DESC_CACHE: Dict[Tuple[str, int], Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}


def _get_photo_descriptors(image_path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Devuelve `(gx_128, gy_128, thumb_32_rgb)` cacheados por mtime para clustering de agencias
    y muestreo anti-ráfaga de máxima diversidad.
    """
    key = (str(image_path.resolve()), image_path.stat().st_mtime_ns)
    cached = _GRAD_DESC_CACHE.get(key)
    if cached is not None:
        return cached

    img = load_image_exif_safe(image_path)
    arr_32 = np.array(img.resize((32, 32), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    gray_128 = np.array(img.convert("L").resize((128, 128), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    gx = cv2.Sobel(gray_128, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    gy = cv2.Sobel(gray_128, cv2.CV_32F, 0, 1, ksize=3) / 8.0

    if len(_GRAD_DESC_CACHE) > 2048:
        _GRAD_DESC_CACHE.clear()
    _GRAD_DESC_CACHE[key] = (gx, gy, arr_32)
    return gx, gy, arr_32


def select_diverse_subset_indices(
    thumbs: np.ndarray,
    max_count: int = MAX_ESTIMATION_IMAGES,
) -> List[int]:
    """
    Muestreo Anti-Ráfaga (Farthest-Point Background Diversity):
    Recibe `thumbs` de forma `(N, Ht, Wt, 3)` en [0, 1] y elige hasta `max_count` índices
    maximizando la distancia mínima L1 entre fondos para descartar cuadros repetidos de ráfagas.
    """
    n = int(thumbs.shape[0])
    if n <= max_count:
        return list(range(n))

    flat = thumbs.reshape(n, -1).astype(np.float32)
    lums = flat.mean(axis=1)
    med_lum = float(np.median(lums))
    # Empezar por la imagen más cercana a la luminancia mediana del lote
    first_idx = int(np.argmin(np.abs(lums - med_lum)))
    selected = [first_idx]
    min_dists = np.mean(np.abs(flat - flat[first_idx : first_idx + 1]), axis=1)
    min_dists[first_idx] = -1.0

    for _ in range(max_count - 1):
        nxt = int(np.argmax(min_dists))
        if min_dists[nxt] <= 0.0:
            break
        selected.append(nxt)
        d_new = np.mean(np.abs(flat - flat[nxt : nxt + 1]), axis=1)
        min_dists = np.minimum(min_dists, d_new)
        min_dists[nxt] = -1.0

    return sorted(selected)


def _template_alignment_scores(
    gx_stack: np.ndarray,
    gy_stack: np.ndarray,
    gx_tpl: np.ndarray,
    gy_tpl: np.ndarray,
) -> Tuple[np.ndarray, int, float]:
    """
    Evalúa la alineación direccional con signo de cada imagen contra una plantilla candidata `(gx_tpl, gy_tpl)`
    únicamente sobre los píxeles de borde estático fuerte de la plantilla.
    Devuelve `(scores, n_support_pixels, template_peak_snr)`.
    """
    mag_tpl = np.hypot(gx_tpl, gy_tpl)
    med_m = float(np.median(mag_tpl))
    mad_m = float(np.median(np.abs(mag_tpl - med_m))) * 1.4826
    noise_unit = max(mad_m, 0.0025)
    thr_m = max(med_m + 3.2 * noise_unit, 0.018)
    peak_995 = float(np.percentile(mag_tpl, 99.6))
    peak_snr = (peak_995 - med_m) / noise_unit

    support = mag_tpl > thr_m
    n_sup = int(np.count_nonzero(support))
    if n_sup < 16 or peak_snr < 4.2:
        return np.zeros(gx_stack.shape[0], dtype=np.float32), 0, peak_snr

    gx_e = gx_tpl[support][None, :]
    gy_e = gy_tpl[support][None, :]
    mag_e = mag_tpl[support][None, :]

    sx = gx_stack[:, support]
    sy = gy_stack[:, support]
    s_norm = np.sqrt(sx * sx + sy * sy + (0.015 ** 2))

    signed_dot = np.sum(sx * gx_e + sy * gy_e, axis=1)
    abs_dot = np.sum(np.abs(sx * gx_e + sy * gy_e), axis=1)
    denom = np.maximum(1e-5, np.sum(s_norm * mag_e, axis=1))
    scores = 0.78 * np.maximum(0.0, signed_dot / denom) + 0.22 * np.maximum(0.0, (abs_dot / denom) - 0.42)
    return scores.astype(np.float32), n_sup, peak_snr


def _subcluster_by_watermark_signature(
    width: int,
    height: int,
    filenames: List[str],
    input_dir: Path,
) -> List[ResolutionGroup]:
    """
    Separa automáticamente sub-grupos si dentro de la misma resolución `(width, height)`
    coexisten varias plantillas de marca distintas (ej. 2 agencias mezcladas) o fotos limpias sin marca.
    Si todas las fotos comparten una única marca, devuelve 1 solo `ResolutionGroup` con clave `WxH`.
    """
    n = len(filenames)
    if n < 6:
        return [ResolutionGroup(width=width, height=height, filenames=filenames)]

    gx_list, gy_list = [], []
    for fn in filenames:
        gx, gy, _ = _get_photo_descriptors(input_dir / fn)
        gx_list.append(gx)
        gy_list.append(gy)
    gx_stack = np.stack(gx_list, axis=0)  # (N, 128, 128)
    gy_stack = np.stack(gy_list, axis=0)

    # Vía rápida: exigir plantilla global nítida Y que TODAS las fotos alcancen al menos 45% de la mediana
    gx_med_all = np.median(gx_stack, axis=0)
    gy_med_all = np.median(gy_stack, axis=0)
    scores_all, n_sup_all, snr_all = _template_alignment_scores(gx_stack, gy_stack, gx_med_all, gy_med_all)
    med_sc_all = float(np.median(scores_all)) if len(scores_all) else 0.0
    if (
        n_sup_all >= 20
        and snr_all >= 5.5
        and med_sc_all >= 0.22
        and float(np.min(scores_all)) >= max(0.14, 0.45 * med_sc_all)
    ):
        return [ResolutionGroup(width=width, height=height, filenames=filenames)]

    # Descubrimiento iterativo restringiendo la similitud par-a-par a los píxeles con evidencia estática
    # en el percentil 82 (captura la unión de TODAS las marcas presentes en >=20% del lote y descarta el 90% del fondo móvil)
    unassigned = list(range(n))
    clusters_idx: List[List[int]] = []

    while len(unassigned) >= 3:
        best_members: List[int] = []
        best_energy = -1.0

        u_arr = np.array(unassigned, dtype=int)
        mag_u = np.hypot(gx_stack[u_arr], gy_stack[u_arr])
        p82 = np.percentile(mag_u, 82, axis=0)
        p30 = np.percentile(mag_u, 30, axis=0)
        # Píxeles candidatos donde al menos un subgrupo de fotos exhibe borde repetitivo
        cand_score = p82 - 0.5 * p30
        cand_thr = float(np.percentile(cand_score, 88))
        cand_pix = cand_score >= max(cand_thr, 0.015)
        if int(np.count_nonzero(cand_pix)) < 64:
            cand_pix = np.ones_like(p82, dtype=bool)

        gx_b = np.tanh(gx_stack[:, cand_pix] / 0.04)
        gy_b = np.tanh(gy_stack[:, cand_pix] / 0.04)
        norms_f = np.sqrt(np.sum(gx_b ** 2 + gy_b ** 2, axis=1, keepdims=True) + 1e-6)
        ux = gx_b / norms_f
        uy = gy_b / norms_f
        sim_mat = (ux @ ux.T) + (uy @ uy.T)

        m_neigh = min(len(unassigned), 4)
        candidate_subsets: List[np.ndarray] = []
        if len(unassigned) <= 8:
            candidate_subsets.append(u_arr)
        for seed_i in unassigned:
            sims_u = sim_mat[seed_i, u_arr]
            top_order = np.argsort(-sims_u)[:m_neigh]
            candidate_subsets.append(u_arr[top_order])

        for sub_idx in candidate_subsets:
            if len(sub_idx) < 3:
                continue
            gx_c = np.median(gx_stack[sub_idx], axis=0)
            gy_c = np.median(gy_stack[sub_idx], axis=0)
            sc_u, n_sup, snr_c = _template_alignment_scores(gx_stack[u_arr], gy_stack[u_arr], gx_c, gy_c)
            if n_sup < 16 or snr_c < 4.5:
                continue
            peak_sc = float(np.max(sc_u))
            if peak_sc < 0.22:
                continue
            thr_rec = max(0.18, 0.52 * peak_sc)
            recruited = u_arr[sc_u >= thr_rec]
            if len(recruited) < 3:
                continue
            energy = float(np.sum(sc_u[sc_u >= thr_rec])) * float(np.log1p(snr_c))
            if energy > best_energy:
                best_energy = energy
                best_members = recruited.tolist()

        if len(best_members) < 3:
            break

        gx_ref = np.median(gx_stack[best_members], axis=0)
        gy_ref = np.median(gy_stack[best_members], axis=0)
        sc_ref, n_sup_ref, snr_ref = _template_alignment_scores(
            gx_stack[u_arr], gy_stack[u_arr], gx_ref, gy_ref
        )
        if n_sup_ref < 16 or snr_ref < 4.5:
            break
        top_med = float(np.median(sc_ref[np.argsort(-sc_ref)[: len(best_members)]]))
        thr_final = max(0.17, 0.50 * top_med)
        final_members = sorted(u_arr[sc_ref >= thr_final].tolist())
        if len(final_members) < 3:
            break

        clusters_idx.append(final_members)
        member_set = set(final_members)
        unassigned = [idx for idx in unassigned if idx not in member_set]

    if not clusters_idx:
        return [ResolutionGroup(width=width, height=height, filenames=filenames)]

    clean_leftovers = [filenames[i] for i in unassigned]
    clusters_idx.sort(key=lambda lst: -len(lst))

    if len(clusters_idx) == 1:
        return [
            ResolutionGroup(
                width=width,
                height=height,
                filenames=[filenames[i] for i in clusters_idx[0]],
                cluster_suffix="",
                clean_excluded=clean_leftovers,
            )
        ]

    out_groups: List[ResolutionGroup] = []
    for c_i, c_members in enumerate(clusters_idx, start=1):
        out_groups.append(
            ResolutionGroup(
                width=width,
                height=height,
                filenames=[filenames[i] for i in c_members],
                cluster_suffix=f"m{c_i}",
                clean_excluded=clean_leftovers if c_i == 1 else [],
            )
        )
    return out_groups


def scan_resolution_groups(
    input_dir: Path = INPUT_DIR,
    detect_subclusters: bool = True,
) -> Dict[str, ResolutionGroup]:
    """
    Agrupa las imágenes de `input/` por sus dimensiones exactas `(ancho, alto)` (con EXIF aplicado)
    y separa automáticamente sub-grupos si existen múltiples marcas distintas en la misma resolución.
    """
    if not input_dir.exists():
        return {}

    raw_groups: Dict[Tuple[int, int], List[str]] = {}
    files = sorted(
        [
            p
            for p in input_dir.iterdir()
            if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTS
        ],
        key=lambda p: p.name.lower(),
    )

    for p in files:
        try:
            w, h = _fast_exif_dimensions(p)
            raw_groups.setdefault((w, h), []).append(p.name)
        except Exception:
            continue

    all_groups_list: List[ResolutionGroup] = []
    for (w, h), fnames in raw_groups.items():
        if detect_subclusters and len(fnames) >= 6:
            all_groups_list.extend(_subcluster_by_watermark_signature(w, h, fnames, input_dir))
        else:
            all_groups_list.append(ResolutionGroup(width=w, height=h, filenames=fnames))

    all_groups_list.sort(key=lambda g: (-g.count, -(g.width * g.height), g.key))

    groups: Dict[str, ResolutionGroup] = {}
    for grp in all_groups_list:
        groups[grp.key] = grp
    return groups


def _compute_gradient_detection_score(imgs_u8: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Calcula la mediana píxel a píxel de los gradientes espaciales (Gx, Gy) del lote
    y devuelve:
      - detection_score: float32 (H, W) normalizado en [0, 1]
      - gx_med, gy_med: float32 (H, W, 3) en escala [0, 1]
    """
    n_imgs, height, width, _ = imgs_u8.shape
    gx_med = np.zeros((height, width, 3), dtype=np.float32)
    gy_med = np.zeros((height, width, 3), dtype=np.float32)
    contrast_disp = np.zeros((height, width), dtype=np.float32)

    strip_h = 256
    for y0 in range(0, height, strip_h):
        y1 = min(height, y0 + strip_h)
        y1_ext = min(height, y1 + 1)
        slab = imgs_u8[:, y0:y1_ext, :, :].astype(np.float32) / 255.0
        cur = slab[:, : (y1 - y0), :, :]

        gx_s = np.zeros_like(cur, dtype=np.float32)
        gx_s[:, :, :-1, :] = cur[:, :, 1:, :] - cur[:, :, :-1, :]
        # Gradiente simétrico combinando diferencia hacia adelante y hacia atrás para centrar bordes
        gx_b = np.zeros_like(cur, dtype=np.float32)
        gx_b[:, :, 1:, :] = cur[:, :, 1:, :] - cur[:, :, :-1, :]

        gy_s = np.zeros_like(cur, dtype=np.float32)
        if y1 < height:
            gy_s[:] = slab[:, 1 : (y1 - y0 + 1), :, :] - cur
        else:
            gy_s[:, :-1, :, :] = cur[:, 1:, :, :] - cur[:, :-1, :]

        gx_m = np.median(gx_s, axis=0)
        gy_m = np.median(gy_s, axis=0)
        gx_mb = np.median(gx_b, axis=0)
        gx_med[y0:y1] = gx_m
        gy_med[y0:y1] = gy_m

        # Diferencia robusta (acotada por winsorización/mediana) entre fotos oscuras y claras:
        # evita que un único borde fuerte del sujeto (ej. dorsal en 1 de 10 fotos) contamine la media!
        lum = np.mean(cur, axis=3)
        med_lum = np.median(lum, axis=0, keepdims=True)
        d_mask = lum <= med_lum
        b_mask = ~d_mask
        # Acotar gradientes individuales a [-0.22, 0.22] antes de promediar mitades para suprimir bordes aislados de sujetos
        gx_l = np.clip(np.mean(gx_s, axis=3), -0.22, 0.22)
        gy_l = np.clip(np.mean(gy_s, axis=3), -0.22, 0.22)
        # Además exigir que al menos el percentil 35 de magnitud exista en el píxel (consistencia real entre fotos)
        g_mag_p35 = np.percentile(np.hypot(gx_l, gy_l), 35, axis=0)
        dx = np.sum(gx_l * d_mask, axis=0) / np.maximum(1, np.sum(d_mask, axis=0)) - (
            np.sum(gx_l * b_mask, axis=0) / np.maximum(1, np.sum(b_mask, axis=0))
        )
        dy = np.sum(gy_l * d_mask, axis=0) / np.maximum(1, np.sum(d_mask, axis=0)) - (
            np.sum(gy_l * b_mask, axis=0) / np.maximum(1, np.sum(b_mask, axis=0))
        )
        contrast_disp[y0:y1] = np.minimum(np.hypot(dx, dy), 2.5 * g_mag_p35)

        # Usar también magnitud centrada en el borde para que ambos lados del escalón entren en la semilla
        gx_med[y0:y1] = np.where(np.abs(gx_m) >= np.abs(gx_mb), gx_m, gx_mb)

    # Magnitud combinada sobre canales RGB (sensible tanto a texto fino como a logos de color)
    gmag_rgb = np.sqrt(np.max(gx_med ** 2 + gy_med ** 2, axis=2))
    raw_sig = np.maximum(gmag_rgb, 0.55 * contrast_disp)

    # Estimar piso de ruido del fondo mediante MAD
    med_v = float(np.median(raw_sig))
    mad_v = float(np.median(np.abs(raw_sig - med_v))) * 1.4826
    floor_v = med_v + 2.2 * max(mad_v, 0.002)

    clean_sig = np.maximum(0.0, raw_sig - floor_v)
    ref_peak = float(np.percentile(clean_sig, 99.8))
    if ref_peak < 1e-3:
        ref_peak = float(np.max(clean_sig))
    denom = max(ref_peak, 0.015)

    score = np.clip(clean_sig / denom, 0.0, 1.0).astype(np.float32)
    return score, gx_med, gy_med


def _anisotropic_clean_ref_np(field_3c: np.ndarray, clean_w_2d: np.ndarray, sf: float) -> np.ndarray:
    """
    Interpola estadísticas del fondo limpio exterior respetando líneas de horizonte horizontales
    (prioriza muestras limpias a la misma altura `y` con `sigma_x >> sigma_y`, con respaldo isotrópico
    suave solo si una banda horizontal completa está ocupada por la marca).
    """
    sig_x = 34.0 * sf
    sig_y = 5.5 * sf
    den_a = cv2.GaussianBlur(clean_w_2d, (0, 0), sigmaX=sig_x, sigmaY=sig_y)
    num_a = cv2.GaussianBlur(field_3c * clean_w_2d[:, :, None], (0, 0), sigmaX=sig_x, sigmaY=sig_y)

    den_i = cv2.GaussianBlur(clean_w_2d, (0, 0), sigmaX=36.0 * sf, sigmaY=26.0 * sf)
    num_i = cv2.GaussianBlur(
        field_3c * clean_w_2d[:, :, None], (0, 0), sigmaX=36.0 * sf, sigmaY=26.0 * sf
    )

    out_a = num_a / np.maximum(den_a[:, :, None], 1e-4)
    out_i = num_i / np.maximum(den_i[:, :, None], 1e-4)
    blend_a = np.clip((den_a - 0.02) / 0.08, 0.0, 1.0)[:, :, None]
    return blend_a * out_a + (1.0 - blend_a) * out_i


def _init_mask_from_gradient_score(
    detection_score: np.ndarray,
    imgs_u8: np.ndarray,
    threshold: float = 0.08,
    dilate_px: int = 3,
) -> np.ndarray:
    """
    Inicializa la máscara binaria automática universal:
      1. Umbraliza la magnitud de la mediana de gradientes del lote y descarta motas débiles.
      2. Rellena interiores tanto de letras gruesas como de figuras/polígonos translúcidos anchos
         (15 a 400+ px) y sellos 100% opacos verificando compresión fotométrica del rango dinámico
         `(p90 - p10)` y desplazamiento de techo/piso frente al contexto exterior limpio de esa altura,
         evitando cerrar falsamente espacios abiertos entre palabras o huecos reales.
      3. Dilata ligeramente (escalado por resolución) para cubrir bordes antialiasing y halos finos.
    """
    thr = float(np.clip(threshold, 0.005, 0.90))
    seed = (detection_score >= thr).astype(np.uint8) * 255

    if not np.any(seed):
        return seed

    # Filtrar componentes débiles o motas aisladas de textura del fondo antes de cerrar/dilatar
    ker_grp = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    grouped = cv2.dilate(seed, ker_grp, iterations=1)
    num_g, labels_g, _, _ = cv2.connectedComponentsWithStats(grouped, connectivity=8)
    strong_seed = np.zeros_like(seed)
    if num_g > 1:
        keep_g = np.zeros(num_g, dtype=bool)
        keep_strong = np.zeros(num_g, dtype=bool)
        for lbl in range(1, num_g):
            pts = (labels_g == lbl) & (seed > 0)
            area = int(np.count_nonzero(pts))
            if area == 0:
                continue
            peak = float(np.max(detection_score[pts]))
            if (area >= 12 and peak >= max(thr * 1.45, 0.11)) or (
                area >= 5 and peak >= min(0.95, max(thr * 2.4, 0.18))
            ):
                keep_g[lbl] = True
            if area >= 20 and peak >= max(thr * 2.0, 0.20):
                keep_strong[lbl] = True
        seed = np.where(keep_g[labels_g] & (seed > 0), 255, 0).astype(np.uint8)
        strong_seed = np.where(keep_strong[labels_g] & (seed > 0), 255, 0).astype(np.uint8)

    if not np.any(seed):
        return seed

    h_img, w_img = detection_score.shape[:2]
    sf = _resolution_scale_factor(w_img, h_img)
    n_imgs = int(imgs_u8.shape[0])

    tight_rad = max(3, int(round(3.2 * sf)))
    ker_tight = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * tight_rad + 1, 2 * tight_rad + 1))
    tight_closed = cv2.morphologyEx(strong_seed, cv2.MORPH_CLOSE, ker_tight)

    if n_imgs < 5:
        filled = np.where((seed > 0) | (tight_closed > 0), 255, 0).astype(np.uint8)
    else:
        # Generar candidatos de cavidades e interiores anchos (polígonos/triángulos translúcidos de 15-40+ px
        # y sellos cerrados de cualquier tamaño) y validar cada píxel interior fotométricamente.
        wide_rad = max(18, int(round(20.0 * sf)))
        ker_wide = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * wide_rad + 1, 2 * wide_rad + 1))
        wide_bridged = cv2.morphologyEx(
            np.where((seed > 0) | (tight_closed > 0), 255, 0).astype(np.uint8),
            cv2.MORPH_CLOSE,
            ker_wide,
        )

        padded = np.zeros((h_img + 2, w_img + 2), dtype=np.uint8)
        padded[1:-1, 1:-1] = wide_bridged
        cv2.floodFill(padded, None, (0, 0), 255)
        enclosed_wide_u8 = (padded[1:-1, 1:-1] == 0).astype(np.uint8) * 255

        cand_interior = ((wide_bridged > 0) | (enclosed_wide_u8 > 0)) & (seed == 0)
        if not np.any(cand_interior):
            filled = seed.copy()
        else:
            p_lo_q = 10 if n_imgs >= 8 else 8
            p_hi_q = 90 if n_imgs >= 8 else 92
            p_lo = np.percentile(imgs_u8, p_lo_q, axis=0).astype(np.float32) / 255.0
            p_md = np.percentile(imgs_u8, 50, axis=0).astype(np.float32) / 255.0
            p_hi = np.percentile(imgs_u8, p_hi_q, axis=0).astype(np.float32) / 255.0

            excl_rad = max(6, int(round(7.0 * sf)))
            ker_excl = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (2 * excl_rad + 1, 2 * excl_rad + 1)
            )
            excl_zone = cv2.dilate(
                np.where((seed > 0) | cand_interior, 255, 0).astype(np.uint8),
                ker_excl,
                iterations=1,
            )
            clean_w = (excl_zone == 0).astype(np.float32)
            if float(np.mean(clean_w)) < 0.03:
                clean_w = ((seed == 0) & (~cand_interior)).astype(np.float32)

            p_lo_ext = _anisotropic_clean_ref_np(p_lo, clean_w, sf)
            p_md_ext = _anisotropic_clean_ref_np(p_md, clean_w, sf)
            p_hi_ext = _anisotropic_clean_ref_np(p_hi, clean_w, sf)

            max_ch_span = np.max(p_hi - p_lo, axis=2)
            span_mean = cv2.GaussianBlur(np.mean(p_hi - p_lo, axis=2), (3, 3), sigmaX=0.8)
            span_ext = np.maximum(
                cv2.GaussianBlur(np.mean(p_hi_ext - p_lo_ext, axis=2), (3, 3), sigmaX=0.8),
                0.09,
            )
            span_ratio = span_mean / span_ext

            ceil_drop = cv2.GaussianBlur(np.max(p_hi_ext - p_hi, axis=2), (3, 3), sigmaX=0.8)
            floor_lift = cv2.GaussianBlur(np.max(p_lo - p_lo_ext, axis=2), (3, 3), sigmaX=0.8)
            med_shift = cv2.GaussianBlur(np.max(np.abs(p_md - p_md_ext), axis=2), (3, 3), sigmaX=0.8)

            is_opaque_interior = (max_ch_span < (18.5 / 255.0)) & (span_ext > 0.08)
            is_wide_translucent = (span_ratio < 0.79) & (
                (ceil_drop > 0.080) | (floor_lift > 0.080) | (med_shift > 0.095)
            )
            is_tight_stroke_core = (
                (tight_closed > 0)
                & (span_ratio < 0.87)
                & ((ceil_drop > 0.042) | (floor_lift > 0.042) | (med_shift > 0.055))
            )

            valid_int_u8 = (
                (cand_interior & (is_opaque_interior | is_wide_translucent | is_tight_stroke_core)).astype(
                    np.uint8
                )
                * 255
            )
            if np.any(valid_int_u8):
                ker3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
                valid_int_u8 = cv2.morphologyEx(valid_int_u8, cv2.MORPH_CLOSE, ker3)
                valid_int_u8 = np.where(cand_interior & (valid_int_u8 > 0), 255, 0).astype(np.uint8)
                seed_touch_zone = cv2.dilate(seed, ker3, iterations=1) > 0
                num_c, lbl_c, st_c, _ = cv2.connectedComponentsWithStats(valid_int_u8, connectivity=8)
                if num_c > 1:
                    keep_c = np.zeros(num_c, dtype=bool)
                    for c_idx in range(1, num_c):
                        comp_m = lbl_c == c_idx
                        if int(st_c[c_idx, cv2.CC_STAT_AREA]) >= 4 and np.any(comp_m & seed_touch_zone):
                            keep_c[c_idx] = True
                    valid_int_u8 = np.where(keep_c[lbl_c], 255, 0).astype(np.uint8)

            filled = np.where((seed > 0) | (valid_int_u8 > 0), 255, 0).astype(np.uint8)

    # Dilatar ligeramente (escalado por resolución) para cubrir bordes suaves antialiasing y sombras finas
    r = max(1, int(round(dilate_px * sf)))
    ker_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    mask = cv2.dilate(filled, ker_dil, iterations=1)
    return mask


def _spatial_gradients_torch(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Calcula gradientes hacia adelante (gx, gy) para tensor (..., H, W)."""
    gx = x[..., :, 1:] - x[..., :, :-1]
    gy = x[..., 1:, :] - x[..., :-1, :]
    return gx, gy


def _normalized_local_bg_torch(
    mean_img: torch.Tensor,
    ring_or_outside_mask: torch.Tensor,
    kernel_size: int = 31,
    sigma: float = 9.0,
    kernel_size_y: Optional[int] = None,
    sigma_y: Optional[float] = None,
) -> torch.Tensor:
    """
    Interpola suavemente estadísticas del exterior limpio hacia el interior de la máscara
    usando convolución gaussiana separable 2D ultrarrápida en PyTorch (1, C, H, W).
    Soporta kernels anisotrópicos (`sigma_x != sigma_y`) para no cruzar horizontes cielo/tierra.
    """
    device = mean_img.device
    kx = int(kernel_size)
    ky = int(kernel_size_y) if kernel_size_y is not None else kx
    sx = float(sigma)
    sy = float(sigma_y) if sigma_y is not None else sx

    coords_x = torch.arange(kx, dtype=torch.float32, device=device) - (kx - 1) / 2.0
    gx1d = torch.exp(-(coords_x ** 2) / (2.0 * sx * sx))
    gx1d = gx1d / gx1d.sum()
    gh = gx1d.view(1, 1, 1, kx)

    coords_y = torch.arange(ky, dtype=torch.float32, device=device) - (ky - 1) / 2.0
    gy1d = torch.exp(-(coords_y ** 2) / (2.0 * sy * sy))
    gy1d = gy1d / gy1d.sum()
    gv = gy1d.view(1, 1, ky, 1)

    pad_x = kx // 2
    pad_y = ky // 2
    w_map = ring_or_outside_mask
    w_h = F.conv2d(F.pad(w_map, (pad_x, pad_x, 0, 0), mode="reflect"), gh)
    w_blur = F.conv2d(F.pad(w_h, (0, 0, pad_y, pad_y), mode="reflect"), gv)

    c = mean_img.shape[1]
    gh_c = gh.expand(c, 1, 1, kx)
    gv_c = gv.expand(c, 1, ky, 1)
    num_h = F.conv2d(F.pad(mean_img * w_map, (pad_x, pad_x, 0, 0), mode="reflect"), gh_c, groups=c)
    weighted = F.conv2d(F.pad(num_h, (0, 0, pad_y, pad_y), mode="reflect"), gv_c, groups=c)
    return weighted / torch.clamp(w_blur, min=1e-4)


def _horizon_aware_bg_torch(
    field_t: torch.Tensor,
    clean_mask_t: torch.Tensor,
    sf: float,
) -> torch.Tensor:
    """
    Interpola el fondo limpio priorizando muestras en la misma franja horizontal (`sigma_x >> sigma_y`)
    para que un cielo brillante nunca contamine árboles/suelo oscuro debajo del horizonte (ni viceversa),
    con respaldo multi-escala piramidal (`4x`) para cubrir sin huecos el interior de polígonos muy anchos
    (`60` a `300+ px` de diámetro donde un kernel local único no alcanza el borde exterior limpio).
    """
    kx_a = 2 * int(round(28 * sf)) + 1
    ky_a = 2 * max(4, int(round(6 * sf))) + 1
    sx_a = 18.0 * sf
    sy_a = 3.8 * sf

    device = field_t.device
    cx = torch.arange(kx_a, dtype=torch.float32, device=device) - (kx_a - 1) / 2.0
    gx1d = torch.exp(-(cx ** 2) / (2.0 * sx_a * sx_a))
    gx1d = (gx1d / gx1d.sum()).view(1, 1, 1, kx_a)
    cy = torch.arange(ky_a, dtype=torch.float32, device=device) - (ky_a - 1) / 2.0
    gy1d = torch.exp(-(cy ** 2) / (2.0 * sy_a * sy_a))
    gy1d = (gy1d / gy1d.sum()).view(1, 1, ky_a, 1)

    px, py = kx_a // 2, ky_a // 2
    wh = F.conv2d(F.pad(clean_mask_t, (px, px, 0, 0), mode="reflect"), gx1d)
    w_aniso = F.conv2d(F.pad(wh, (0, 0, py, py), mode="reflect"), gy1d)

    out_aniso = _normalized_local_bg_torch(
        field_t, clean_mask_t, kernel_size=kx_a, sigma=sx_a, kernel_size_y=ky_a, sigma_y=sy_a
    )

    k_iso = 2 * int(round(26 * sf)) + 1
    s_iso = 16.0 * sf
    ci = torch.arange(k_iso, dtype=torch.float32, device=device) - (k_iso - 1) / 2.0
    gi1d = torch.exp(-(ci ** 2) / (2.0 * s_iso * s_iso))
    gi1d = gi1d / gi1d.sum()
    pi = k_iso // 2
    wh_i = F.conv2d(F.pad(clean_mask_t, (pi, pi, 0, 0), mode="reflect"), gi1d.view(1, 1, 1, k_iso))
    w_iso = F.conv2d(F.pad(wh_i, (0, 0, pi, pi), mode="reflect"), gi1d.view(1, 1, k_iso, 1))
    out_iso = _normalized_local_bg_torch(field_t, clean_mask_t, kernel_size=k_iso, sigma=s_iso)

    # Respaldo piramidal 4x para interiores profundos de figuras muy anchas (> 60 px)
    h_t, w_t = field_t.shape[-2], field_t.shape[-1]
    if min(h_t, w_t) >= 32 and float(w_iso.min().item()) < 0.03:
        f_low = F.avg_pool2d(field_t * clean_mask_t, kernel_size=4, stride=4, ceil_mode=True)
        m_low = F.avg_pool2d(clean_mask_t, kernel_size=4, stride=4, ceil_mode=True)
        k_low = min(2 * max(5, int(round(12 * sf))) + 1, 2 * (min(f_low.shape[-2], f_low.shape[-1]) // 2) - 1)
        if k_low >= 3:
            c_l = torch.arange(k_low, dtype=torch.float32, device=device) - (k_low - 1) / 2.0
            gl = torch.exp(-(c_l ** 2) / (2.0 * ((8.0 * sf) ** 2)))
            gl = gl / gl.sum()
            pl = k_low // 2
            c_ch = field_t.shape[1]
            gl_h = gl.view(1, 1, 1, k_low)
            gl_v = gl.view(1, 1, k_low, 1)
            den_lh = F.conv2d(F.pad(m_low, (pl, pl, 0, 0), mode="reflect"), gl_h)
            den_l = F.conv2d(F.pad(den_lh, (0, 0, pl, pl), mode="reflect"), gl_v)
            num_lh = F.conv2d(
                F.pad(f_low, (pl, pl, 0, 0), mode="reflect"), gl_h.expand(c_ch, 1, 1, k_low), groups=c_ch
            )
            num_l = F.conv2d(
                F.pad(num_lh, (0, 0, pl, pl), mode="reflect"), gl_v.expand(c_ch, 1, k_low, 1), groups=c_ch
            )
            coarse_low = num_l / torch.clamp(den_l, min=1e-4)
            out_coarse = F.interpolate(coarse_low, size=(h_t, w_t), mode="bilinear", align_corners=False)
            blend_iso = torch.clamp((w_iso - 0.005) / 0.035, 0.0, 1.0)
            out_iso = blend_iso * out_iso + (1.0 - blend_iso) * out_coarse

    blend_w = torch.clamp((w_aniso - 0.02) / 0.08, 0.0, 1.0)
    return blend_w * out_aniso + (1.0 - blend_w) * out_iso


def _build_color_component_labels(
    sub_mask_u8: np.ndarray,
    sub_score: np.ndarray,
    gx_med_sub: np.ndarray,
    gy_med_sub: np.ndarray,
    threshold: float,
    sf: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Segmenta `sub_mask_u8` en componentes coherentes de color para regularizar la crominancia de `W`
    sin permitir que colores persistentes del sujeto/escena (ej. poleras azules o senderos fijos) se filtren en `W`:
      - Devuelve `(comp_labels_i32, comp_is_achromatic_bool_per_label)`.
      - Si una misma componente conexa contiene una pieza genuinamente coloreada (evidenciada por gradiente
        mediano cromático RGB consistente en el lote) tocando letras neutras, las separa en sub-etiquetas.
    """
    active_u8 = (sub_mask_u8 > 0).astype(np.uint8)
    num_c, labels = cv2.connectedComponents(active_u8, connectivity=8)
    if num_c <= 1:
        return labels.astype(np.int32), np.ones(max(1, num_c), dtype=bool)

    gx_chr = gx_med_sub - gx_med_sub.mean(axis=2, keepdims=True)
    gy_chr = gy_med_sub - gy_med_sub.mean(axis=2, keepdims=True)
    chr_gmag = np.sqrt(np.max(gx_chr ** 2 + gy_chr ** 2, axis=2))
    tot_gmag = np.sqrt(np.max(gx_med_sub ** 2 + gy_med_sub ** 2, axis=2))
    chr_ratio = chr_gmag / np.maximum(tot_gmag, 1e-4)

    strong_edge = sub_score >= max(float(threshold) * 0.85, 0.065)
    chromatic_edge_seed = (
        (active_u8 > 0) & strong_edge & (chr_gmag >= 0.018) & (chr_ratio >= 0.32)
    ).astype(np.uint8) * 255
    r_split = max(3, int(round(3.5 * sf)))
    ker_split = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_split + 1, 2 * r_split + 1))
    chromatic_zone = cv2.dilate(chromatic_edge_seed, ker_split, iterations=1) > 0

    out_labels = np.zeros_like(labels, dtype=np.int32)
    is_achrom_list: List[bool] = [True]  # label 0 = fondo
    next_lbl = 1
    min_sub_area = max(16, int(round(16 * sf)))

    for c_id in range(1, num_c):
        comp = labels == c_id
        comp_chr = comp & chromatic_zone
        comp_neu = comp & (~chromatic_zone)
        n_chr = int(np.count_nonzero(comp_chr))
        n_neu = int(np.count_nonzero(comp_neu))

        # Si una componente mezcla una pieza coloreada real (ej. ícono amarillo) y texto neutro, dividirla
        if n_chr >= min_sub_area and n_neu >= min_sub_area:
            sub_regions = [(comp_chr, False), (comp_neu, True)]
        else:
            edge_pts = comp & strong_edge
            if int(np.count_nonzero(edge_pts)) >= 6:
                p85_chr_g = float(np.percentile(chr_gmag[edge_pts], 85))
                p85_ratio = float(np.percentile(chr_ratio[edge_pts], 85))
                achrom = not (p85_chr_g >= 0.018 and p85_ratio >= 0.30)
            else:
                achrom = True
            sub_regions = [(comp, achrom)]

        for reg_mask, reg_achrom in sub_regions:
            out_labels[reg_mask] = next_lbl
            is_achrom_list.append(bool(reg_achrom))
            next_lbl += 1

    return out_labels, np.array(is_achrom_list, dtype=bool)


def estimate_watermark_model_from_arrays(
    imgs_arr: np.ndarray,
    threshold: float = 0.10,
    num_iterations: int = 220,
    group_key_tag: str = "",
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> WatermarkModel:
    """
    Motor Universal Paso 1 (compartido por Lotes de Fotos y por Videos):
    Recibe `imgs_arr` uint8 `(N, H, W, 3)` y optimiza conjuntamente con PyTorch Adam:
      - `alpha` (opacidad en `[0, 0.955]`, estrictamente `0` fuera de la máscara)
      - `W` (color RGB en `[0, 255]`, agnóstico a blanco, negro o color)
      - `blend_gamma` (exponente escalar auto-calibrado en `[0.96, 2.30]` para cubrir composiciones
        lineales `gamma 2.2` y `sRGB` sin halos blancos en cielo ni sombras en fondos oscuros).
    """
    if imgs_arr.ndim != 4 or imgs_arr.shape[0] < 2:
        raise ValueError("Se requieren al menos 2 imágenes/frames RGB para estimar el modelo matemático.")

    if imgs_arr.shape[0] > MAX_ESTIMATION_IMAGES:
        thumbs = np.stack(
            [cv2.resize(im, (32, 32), interpolation=cv2.INTER_AREA) for im in imgs_arr],
            axis=0,
        ).astype(np.float32) / 255.0
        sel_idx = select_diverse_subset_indices(thumbs, max_count=MAX_ESTIMATION_IMAGES)
        imgs_arr = imgs_arr[sel_idx]

    n_imgs, height, width, _ = imgs_arr.shape
    sf = _resolution_scale_factor(width, height)

    if progress_cb is not None:
        progress_cb(0.22, "Calculando mediana de gradientes e inicializando máscara...")

    detection_score, gx_med_full, gy_med_full = _compute_gradient_detection_score(imgs_arr)
    init_mask_u8 = _init_mask_from_gradient_score(
        detection_score,
        imgs_arr,
        threshold=threshold,
        dilate_px=2,
    )

    device = get_compute_device()
    device_label = (
        f"cuda ({torch.cuda.get_device_name(0)})"
        if device.type == "cuda"
        else "cpu"
    )

    if not np.any(init_mask_u8):
        return WatermarkModel(
            width=width,
            height=height,
            num_images_used=n_imgs,
            detection_score=detection_score,
            optimized_mask=init_mask_u8,
            alpha_map=np.zeros((height, width), dtype=np.float32),
            w_map=np.full((height, width, 3), 255.0, dtype=np.float32),
            blend_gamma=1.0,
            group_key_tag=group_key_tag,
            trained_threshold=float(threshold),
            loss_history=[],
            device_used=device_label,
        )

    ys_m, xs_m = np.nonzero(init_mask_u8)
    pad_box = max(24, int(round(24 * sf)))
    y0 = max(0, int(ys_m.min()) - pad_box)
    y1 = min(height, int(ys_m.max()) + pad_box + 1)
    x0 = max(0, int(xs_m.min()) - pad_box)
    x1 = min(width, int(xs_m.max()) + pad_box + 1)

    sub_imgs_np = imgs_arr[:, y0:y1, x0:x1, :].astype(np.float32) / 255.0  # (N, Hs, Ws, 3)
    sub_mask_u8 = init_mask_u8[y0:y1, x0:x1]

    ring_rad = max(3, int(round(3 * sf)))
    eval_rad = max(4, int(round(4 * sf)))
    ker_ring = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * ring_rad + 1, 2 * ring_rad + 1))
    outer_ring_u8 = cv2.dilate(sub_mask_u8, ker_ring, iterations=1) - sub_mask_u8
    outside_clean_u8 = (sub_mask_u8 == 0).astype(np.float32)

    ker_eval = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * eval_rad + 1, 2 * eval_rad + 1))
    eval_zone_u8 = cv2.dilate(sub_mask_u8, ker_eval, iterations=1)

    I_tensor = torch.from_numpy(np.transpose(sub_imgs_np, (0, 3, 1, 2))).to(device)
    M_tensor = torch.from_numpy((sub_mask_u8 > 0).astype(np.float32))[None, None, :, :].to(device)
    ring_tensor = torch.from_numpy((outer_ring_u8 > 0).astype(np.float32))[None, None, :, :].to(device)
    outside_tensor = torch.from_numpy(outside_clean_u8)[None, None, :, :].to(device)
    eval_tensor = torch.from_numpy((eval_zone_u8 > 0).astype(np.float32))[None, None, :, :].to(device)

    eval_x = torch.maximum(eval_tensor[..., :, 1:], eval_tensor[..., :, :-1])
    eval_y = torch.maximum(eval_tensor[..., 1:, :], eval_tensor[..., :-1, :])
    mask_x = M_tensor[..., :, 1:] * M_tensor[..., :, :-1]
    mask_y = M_tensor[..., 1:, :] * M_tensor[..., :-1, :]

    sub_score = detection_score[y0:y1, x0:x1]
    comp_labels_np, comp_is_achrom_np = _build_color_component_labels(
        sub_mask_u8=sub_mask_u8,
        sub_score=sub_score,
        gx_med_sub=gx_med_full[y0:y1, x0:x1],
        gy_med_sub=gy_med_full[y0:y1, x0:x1],
        threshold=float(threshold),
        sf=sf,
    )
    comp_labels_t = torch.from_numpy(comp_labels_np).to(device)
    num_color_comps = int(len(comp_is_achrom_np))
    achrom_mask_np = comp_is_achrom_np[comp_labels_np] & (sub_mask_u8 > 0)
    achrom_tensor = torch.from_numpy(achrom_mask_np.astype(np.float32))[None, None, :, :].to(device)

    dist_in_mask = cv2.distanceTransform((sub_mask_u8 > 0).astype(np.uint8), cv2.DIST_L2, 3)
    # Penalizar esparsidad SOLO en la falda exterior dilatada (dist <= 2.3*sf), NUNCA en el interior plano de letras gruesas
    halo_only_np = (
        (sub_mask_u8 > 0) & (sub_score < float(threshold)) & (dist_in_mask <= (2.3 * sf))
    ).astype(np.float32)
    halo_tensor = torch.from_numpy(halo_only_np)[None, None, :, :].to(device)

    k_ring_bg = 2 * int(round(12 * sf)) + 1
    sig_ring_bg = 7.0 * sf

    with torch.no_grad():
        I_lum = I_tensor.mean(dim=1, keepdim=True)
        bg_proxy_all = [
            _horizon_aware_bg_torch(I_lum[k : k + 1], outside_tensor, sf)
            for k in range(n_imgs)
        ]
        bg_proxy = torch.cat(bg_proxy_all, dim=0)
        med_bg = torch.median(bg_proxy, dim=0, keepdim=True).values
        dark_w = (bg_proxy <= med_bg).float()
        bright_w = (bg_proxy > med_bg).float()
        dark_norm = torch.clamp(dark_w.sum(dim=0, keepdim=True), min=1.0)
        bright_norm = torch.clamp(bright_w.sum(dim=0, keepdim=True), min=1.0)
        has_bright_split = (bright_w.sum(dim=0, keepdim=True) >= 1.0).float()

        I_mean_clean = I_tensor.mean(dim=0, keepdim=True)
        target_bg_mean = _horizon_aware_bg_torch(I_mean_clean, outside_tensor, sf)
        ring_ref_bg = _normalized_local_bg_torch(
            I_mean_clean,
            torch.clamp(ring_tensor + 0.15 * outside_tensor, max=1.0),
            kernel_size=k_ring_bg,
            sigma=sig_ring_bg,
            kernel_size_y=2 * max(3, int(round(5 * sf))) + 1,
            sigma_y=3.2 * sf,
        )
        continuity_target = 0.62 * target_bg_mean + 0.38 * ring_ref_bg

        q08 = torch.quantile(I_tensor, 0.08, dim=0, keepdim=True)
        q92 = torch.quantile(I_tensor, 0.92, dim=0, keepdim=True)
        I_med = torch.median(I_tensor, dim=0, keepdim=True).values
        span_rgb = (q92 - q08).mean(dim=1, keepdim=True)
        local_ref_span = _horizon_aware_bg_torch(span_rgb, outside_tensor, sf)
        local_ref_span = torch.clamp(local_ref_span, min=0.14)
        q08_ext = _horizon_aware_bg_torch(q08, outside_tensor, sf)
        q92_ext = _horizon_aware_bg_torch(q92, outside_tensor, sf)

        local_alpha_span = torch.clamp(1.0 - (span_rgb / local_ref_span), 0.0, 0.94) * M_tensor
        diff_init = I_mean_clean - continuity_target
        color_dev = diff_init.abs().max(dim=1, keepdim=True).values

        # Captura cualquier sello muy opaco (blanco, negro o de color): compresión extrema de rango dinámico
        confident_dense = ((local_alpha_span > 0.62) & (color_dev > 0.12)) | (local_alpha_span > 0.85)
        # Piso físico para sellos y logos altamente opacos (alpha >= 0.86, donde <14% del fondo sobrevive)
        opaque_floor_tensor = torch.where(
            (local_alpha_span >= 0.86) & (color_dev > 0.10),
            torch.clamp(local_alpha_span, 0.86, 0.945),
            torch.zeros_like(local_alpha_span),
        ) * M_tensor

        # Estimación analítica cerrada por regresión de cuantiles (B_lo, I_lo) vs (B_hi, I_hi):
        B_rgb_list = [
            _horizon_aware_bg_torch(I_tensor[k : k + 1], outside_tensor, sf)
            for k in range(n_imgs)
        ]
        B_rgb = torch.cat(B_rgb_list, dim=0)  # (N, 3, Hs, Ws)
        order_idx = torch.argsort(B_rgb.mean(dim=1, keepdim=True), dim=0)
        ord_3 = order_idx.expand(-1, 3, -1, -1)
        B_sorted = torch.gather(B_rgb, 0, ord_3)
        I_sorted = torch.gather(I_tensor, 0, ord_3)

        k_q = max(1, n_imgs // 4)
        B_qlo = B_sorted[:k_q].mean(dim=0, keepdim=True)
        B_qhi = B_sorted[-k_q:].mean(dim=0, keepdim=True)
        I_qlo = I_sorted[:k_q].mean(dim=0, keepdim=True)
        I_qhi = I_sorted[-k_q:].mean(dim=0, keepdim=True)

        dB_q = (B_qhi - B_qlo).mean(dim=1, keepdim=True)
        dI_q = (I_qhi - I_qlo).mean(dim=1, keepdim=True)
        has_bg_var = dB_q > 0.14
        alpha_reg = torch.clamp(1.0 - dI_q / torch.clamp(dB_q, min=0.10), 0.05, 0.93) * M_tensor

        # Cotas fotométricas complementarias por abatimiento de techo (marca oscura) o elevación de piso (marca clara)
        # útiles en interiores anchos donde la mayoría de cuadros comparten iluminación similar
        diff_lum_init = diff_init.mean(dim=1, keepdim=True)
        alpha_ceil_dark = (
            torch.clamp(
                1.0 - (q92.mean(dim=1, keepdim=True) / torch.clamp(q92_ext.mean(dim=1, keepdim=True), min=0.16)),
                0.05,
                0.91,
            )
            * M_tensor
        )
        alpha_floor_bright = (
            torch.clamp(
                (q08.mean(dim=1, keepdim=True) - q08_ext.mean(dim=1, keepdim=True))
                / torch.clamp(1.0 - q08_ext.mean(dim=1, keepdim=True), min=0.16),
                0.05,
                0.91,
            )
            * M_tensor
        )
        alpha_stat = torch.where(
            (diff_lum_init < -0.055) & (q92_ext.mean(dim=1, keepdim=True) > 0.20),
            torch.maximum(alpha_reg, 0.90 * alpha_ceil_dark),
            torch.where(
                (diff_lum_init > 0.055) & (q08_ext.mean(dim=1, keepdim=True) < 0.80),
                torch.maximum(alpha_reg, 0.90 * alpha_floor_bright),
                alpha_reg,
            ),
        )

        a_reg_safe = torch.clamp(alpha_stat, min=0.08)
        w_reg = (
            0.5 * ((I_qlo + I_qhi) - (1.0 - a_reg_safe) * (B_qlo + B_qhi)) / a_reg_safe
        )
        w_reg = torch.clamp(w_reg, 0.015, 0.985)

        has_stat_evidence = has_bg_var | (alpha_stat >= 0.20)
        init_a_raw = torch.where(
            confident_dense,
            torch.clamp(local_alpha_span, 0.25, 0.93),
            torch.where(
                has_stat_evidence,
                torch.clamp(alpha_stat, 0.14, 0.90),
                torch.full_like(local_alpha_span, 0.25),
            ),
        )
        # Propagación suave hacia interiores profundos (evita islas deprimidas en triángulos o cruces gruesos 'E'/'M')
        dist_in_t = torch.from_numpy(dist_in_mask)[None, None, :, :].to(device)
        score_init_t = torch.from_numpy(sub_score)[None, None, :, :].to(device)
        rim_conf = ((M_tensor > 0.5) & ((score_init_t >= float(threshold)) | has_stat_evidence)).float()
        inward_a = _normalized_local_bg_torch(
            init_a_raw,
            torch.clamp(rim_conf, min=0.05) * M_tensor,
            kernel_size=2 * max(4, int(round(6 * sf))) + 1,
            sigma=3.8 * sf,
        )
        deep_flat_interior = (M_tensor > 0.5) & (dist_in_t > (1.6 * sf)) & (score_init_t < float(threshold))
        init_a = torch.where(
            deep_flat_interior,
            torch.maximum(init_a_raw, 0.88 * inward_a),
            init_a_raw,
        )
        w_fallback = torch.where(
            diff_init >= 0.0,
            torch.clamp(q92 + 0.12, 0.5, 0.985),
            torch.clamp(q08 - 0.04, 0.015, 0.5),
        )
        w_init = torch.where(confident_dense, I_med, torch.where(has_bg_var.expand(-1, 3, -1, -1), w_reg, w_fallback))
        # Neutralizar crominancia espuria inicial en componentes verificadas como acromáticas (letras blancas/grises/negras)
        w_init_lum = w_init.mean(dim=1, keepdim=True)
        w_init = torch.where(achrom_tensor > 0.5, w_init_lum.expand_as(w_init), w_init)
        w_init = torch.clamp(w_init, 0.015, 0.985)
        theta_w_init = torch.logit(w_init)

        ratio_t = torch.clamp(init_a / MAX_ALPHA_CAP, 0.02, 0.97)
        theta_a_init = torch.logit(ratio_t)

        # Auto-calibración física cerrada de `blend_gamma` en [1.0, 2.25] por colinealidad de 3 cuantiles:
        learned_gamma = 1.0
        if n_imgs >= 6:
            k_th = max(2, n_imgs // 3)
            B_lo = B_sorted[:k_th].mean(dim=0)
            B_md = B_sorted[k_th : 2 * k_th].mean(dim=0)
            B_hi = B_sorted[2 * k_th :].mean(dim=0)
            I_lo = I_sorted[:k_th].mean(dim=0)
            I_md = I_sorted[k_th : 2 * k_th].mean(dim=0)
            I_hi = I_sorted[2 * k_th :].mean(dim=0)

            # Evaluar POR CANAL solo en el interior de trazos genuinamente translúcidos (lejos de sellos opacos
            # cuyos bordes antialiasing tienen mezcla geométrica no lineal) y donde ese canal específico tiene W_c > 0.55:
            # Cuando un canal tiene W_c ~ 0 (ej. canal azul en marca naranja o canal rojo en sello turquesa),
            # I_c = (1-a)*B_c es degenerado con gamma y sesgaría falsamente gamma -> 2.25.
            core_span_u8 = (local_alpha_span[0, 0].detach().cpu().numpy() > 0.15).astype(np.uint8)
            dist_core_np = cv2.distanceTransform(core_span_u8, cv2.DIST_L2, 3)
            dist_core_t = torch.from_numpy(dist_core_np)[None, :, :].to(device)

            # Distinguir sellos verdaderamente ~100% opacos (span_rgb < 18/255) de marcas luminosas mezcladas en gamma=2.2
            # (donde la compresión tonal en sRGB eleva local_alpha_span a ~0.78-0.84 pero conserva span_rgb >= 0.09)
            opaque_zone_u8 = (span_rgb[0, 0].detach().cpu().numpy() < (18.0 / 255.0)).astype(np.uint8) * 255
            if np.any(opaque_zone_u8):
                near_opaque_np = (
                    cv2.dilate(
                        opaque_zone_u8,
                        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)),
                        iterations=1,
                    )
                    > 0
                )
            else:
                near_opaque_np = np.zeros_like(core_span_u8, dtype=bool)
            not_near_opaque_t = torch.from_numpy(~near_opaque_np)[None, :, :].to(device)
            w_min_ch = w_init[0].min(dim=0, keepdim=True).values

            spatial_valid = (
                (M_tensor[0] > 0.5)
                & (dist_core_t >= 0.90)
                & not_near_opaque_t
                & (w_min_ch > 0.28)
                & (local_alpha_span[0] > 0.15)
                & (local_alpha_span[0] < 0.88)
            )
            valid_g_pts = spatial_valid.expand(3, -1, -1) & (w_init[0] > 0.55) & ((B_hi - B_lo) > 0.22)

            if int(valid_g_pts.sum().item()) >= 120:
                blo_v = torch.clamp(B_lo[valid_g_pts], min=1e-3)
                bmd_v = torch.clamp(B_md[valid_g_pts], min=1e-3)
                bhi_v = torch.clamp(B_hi[valid_g_pts], min=1e-3)
                ilo_v = torch.clamp(I_lo[valid_g_pts], min=1e-3)
                imd_v = torch.clamp(I_md[valid_g_pts], min=1e-3)
                ihi_v = torch.clamp(I_hi[valid_g_pts], min=1e-3)

                best_g = 1.0
                best_err = float("inf")
                err_at_1 = float("inf")
                for g_cand in np.linspace(1.0, 2.25, 26):
                    gf = float(g_cand)
                    bx1, bx2, bx3 = blo_v.pow(gf), bmd_v.pow(gf), bhi_v.pow(gf)
                    iy1, iy2, iy3 = ilo_v.pow(gf), imd_v.pow(gf), ihi_v.pow(gf)
                    t_interp = (bx2 - bx1) / torch.clamp(bx3 - bx1, min=1e-3)
                    iy2_pred = iy1 + t_interp * (iy3 - iy1)
                    rel_err = ((iy2 - iy2_pred).abs() / torch.clamp((iy3 - iy1).abs(), min=0.04)).median().item()
                    if abs(gf - 1.0) < 1e-4:
                        err_at_1 = rel_err
                    if rel_err < best_err:
                        best_err = rel_err
                        best_g = gf
                # Adoptar gamma > 1.0 solo si reduce de forma clara y robusta la curvatura de los 3 cuantiles
                if best_err < err_at_1 * 0.88 and (err_at_1 - best_err) > 0.006:
                    learned_gamma = best_g

        score_t = torch.from_numpy(sub_score)[None, None, :, :].to(device)
        sc_x = torch.maximum(score_t[..., :, 1:], score_t[..., :, :-1])
        sc_y = torch.maximum(score_t[..., 1:, :], score_t[..., :-1, :])
        tv_wx = eval_x * (1.0 + 20.0 * torch.exp(-sc_x / 0.055) * mask_x)
        tv_wy = eval_y * (1.0 + 20.0 * torch.exp(-sc_y / 0.055) * mask_y)
        w_tv_x = mask_x * (1.0 + 10.0 * torch.exp(-sc_x / 0.055))
        w_tv_y = mask_y * (1.0 + 10.0 * torch.exp(-sc_y / 0.055))

        # En interiores planos profundos (dist > 2.2*sf y sin gradiente de marca sc < 0.65*thr), grad(I_k) = (1-a)*grad(B_k)
        # no contiene escalón de marca y minimizar |mean(grad(O_k))| = |eps|/(1-a) sesgaría alpha -> 0!
        # Anular el peso de gradiente allí permite que el perímetro fije la altura exacta del escalón y TV la propague al 100%.
        dist_x = torch.minimum(dist_in_t[..., :, 1:], dist_in_t[..., :, :-1])
        dist_y = torch.minimum(dist_in_t[..., 1:, :], dist_in_t[..., :-1, :])
        flat_int_x = (dist_x > (2.2 * sf)) & (sc_x < max(float(threshold) * 0.65, 0.055))
        flat_int_y = (dist_y > (2.2 * sf)) & (sc_y < max(float(threshold) * 0.65, 0.055))
        grad_wx = eval_x * torch.where(flat_int_x, torch.zeros_like(eval_x), torch.ones_like(eval_x))
        grad_wy = eval_y * torch.where(flat_int_y, torch.zeros_like(eval_y), torch.ones_like(eval_y))

        boundary_cont_w = torch.exp(-F.relu(dist_in_t - (2.5 * sf)) / (3.0 * sf)) * M_tensor
        denom_boundary = torch.clamp(boundary_cont_w.sum() * 3.0, min=1.0)
        if abs(learned_gamma - 1.0) > 0.03:
            I_gamma_fixed = torch.pow(torch.clamp(I_tensor, min=1e-4), learned_gamma)
        else:
            I_gamma_fixed = I_tensor

    theta_alpha = torch.nn.Parameter(theta_a_init)
    theta_w = torch.nn.Parameter(theta_w_init)

    optimizer = torch.optim.Adam(
        [
            {"params": [theta_alpha], "lr": 0.085},
            {"params": [theta_w], "lr": 0.085},
        ]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=num_iterations, eta_min=0.012
    )

    loss_history: List[float] = []
    denom_grad_x = torch.clamp(grad_wx.sum() * 3.0, min=1.0)
    denom_grad_y = torch.clamp(grad_wy.sum() * 3.0, min=1.0)
    denom_mask = torch.clamp(M_tensor.sum() * 3.0, min=1.0)
    target_w_chr = torch.zeros_like(theta_w)

    for step in range(num_iterations):
        optimizer.zero_grad()

        raw_alpha = (MAX_ALPHA_CAP * torch.sigmoid(theta_alpha)) * M_tensor
        alpha = torch.maximum(raw_alpha, opaque_floor_tensor)
        W = torch.sigmoid(theta_w)
        W_chr = W - W.mean(dim=1, keepdim=True)

        if step % 15 == 0:
            with torch.no_grad():
                target_w_chr.zero_()
                w_weight = (alpha.detach() + 0.15) * (score_t + 0.10)
                for c_lbl in range(1, num_color_comps):
                    if comp_is_achrom_np[c_lbl]:
                        continue
                    c_m = comp_labels_t == c_lbl
                    if not bool(c_m.any()):
                        continue
                    # Usar la mitad de mayor confianza de la componente coloreada para anclar su matiz uniforme
                    w_pts_c = w_weight[0, 0][c_m]
                    q_w = torch.quantile(w_pts_c, 0.50)
                    top_m = c_m & (w_weight[0, 0] >= q_w)
                    sel_m = top_m if bool(top_m.any()) else c_m
                    for ch_i in range(3):
                        med_ch = torch.median(W_chr[0, ch_i][sel_m])
                        target_w_chr[0, ch_i][c_m] = med_ch

        if abs(learned_gamma - 1.0) <= 0.03:
            O_k = (I_gamma_fixed - alpha * W) / (1.0 - alpha)
        else:
            W_g = torch.pow(torch.clamp(W, min=1e-4), learned_gamma)
            O_lin = (I_gamma_fixed - alpha * W_g) / (1.0 - alpha)
            O_k = torch.where(
                O_lin > 1e-5,
                torch.pow(torch.clamp(O_lin, min=1e-5), 1.0 / learned_gamma),
                O_lin,
            )

        gx_all, gy_all = _spatial_gradients_torch(O_k)

        gx_mean = gx_all.mean(dim=0, keepdim=True)
        gy_mean = gy_all.mean(dim=0, keepdim=True)
        loss_grad_mean = (
            (gx_mean.abs() * grad_wx).sum() / denom_grad_x
            + (gy_mean.abs() * grad_wy).sum() / denom_grad_y
        )

        gx_med_t = torch.median(gx_all, dim=0, keepdim=True).values
        gy_med_t = torch.median(gy_all, dim=0, keepdim=True).values
        loss_grad_median = (
            (gx_med_t.abs() * grad_wx).sum() / denom_grad_x
            + (gy_med_t.abs() * grad_wy).sum() / denom_grad_y
        )

        O_dark = (O_k * dark_w).sum(dim=0, keepdim=True) / dark_norm
        O_bright = (O_k * bright_w).sum(dim=0, keepdim=True) / bright_norm
        gx_d, gy_d = _spatial_gradients_torch(O_dark)
        gx_b, gy_b = _spatial_gradients_torch(O_bright)
        split_x = grad_wx * torch.minimum(has_bright_split[..., :, 1:], has_bright_split[..., :, :-1])
        split_y = grad_wy * torch.minimum(has_bright_split[..., 1:, :], has_bright_split[..., :-1, :])
        loss_grad_stratified = 0.5 * (
            ((gx_d.abs() + gx_b.abs()) * split_x).sum() / denom_grad_x
            + ((gy_d.abs() + gy_b.abs()) * split_y).sum() / denom_grad_y
        )

        O_mean = O_k.mean(dim=0, keepdim=True)
        O_ring_interp = _normalized_local_bg_torch(
            O_mean,
            torch.clamp(ring_tensor + 0.2 * outside_tensor, max=1.0),
            kernel_size=k_ring_bg,
            sigma=sig_ring_bg,
            kernel_size_y=2 * max(3, int(round(5 * sf))) + 1,
            sigma_y=3.2 * sf,
        )
        loss_continuity = (
            ((O_mean - continuity_target).abs() * boundary_cont_w).sum() / denom_boundary
            + ((O_mean - O_ring_interp).abs() * boundary_cont_w).sum() / denom_boundary
        ) * 0.5

        out_of_bounds = 1.4 * F.relu(-O_k - 0.008) + 1.3 * F.relu(O_k - 1.012)
        loss_bounds = (out_of_bounds.mean(dim=0, keepdim=True) * M_tensor).sum() / denom_mask

        agx, agy = _spatial_gradients_torch(alpha)
        wgx, wgy = _spatial_gradients_torch(W)
        wcgx, wcgy = _spatial_gradients_torch(W_chr)
        loss_tv_alpha = (
            (agx.abs() * tv_wx).sum() / torch.clamp(eval_x.sum(), min=1.0)
            + (agy.abs() * tv_wy).sum() / torch.clamp(eval_y.sum(), min=1.0)
        )
        loss_tv_w = (
            (wgx.abs() * w_tv_x).sum() / torch.clamp(mask_x.sum() * 3.0, min=1.0)
            + (wgy.abs() * w_tv_y).sum() / torch.clamp(mask_y.sum() * 3.0, min=1.0)
        )
        loss_tv_w_chroma = (
            (wcgx.abs() * mask_x).sum() / torch.clamp(mask_x.sum() * 3.0, min=1.0)
            + (wcgy.abs() * mask_y).sum() / torch.clamp(mask_y.sum() * 3.0, min=1.0)
        )
        loss_w_chroma_coh = (((W_chr - target_w_chr).abs()) * M_tensor).sum() / denom_mask
        loss_sparse_alpha = (alpha * halo_tensor).sum() / torch.clamp(halo_tensor.sum(), min=1.0)

        total_loss = (
            1.00 * loss_grad_mean
            + 1.00 * loss_grad_median
            + 0.95 * loss_grad_stratified
            + 0.50 * loss_continuity
            + 0.75 * loss_bounds
            + 0.016 * loss_tv_alpha
            + 0.030 * loss_tv_w
            + 0.065 * loss_tv_w_chroma
            + 0.300 * loss_w_chroma_coh
            + 0.028 * loss_sparse_alpha
        )

        total_loss.backward()
        optimizer.step()
        scheduler.step()

        loss_val = float(total_loss.detach().item())
        loss_history.append(loss_val)

        if progress_cb is not None and (step % 15 == 0 or step == num_iterations - 1):
            frac = 0.28 + 0.70 * ((step + 1) / num_iterations)
            progress_cb(
                frac,
                f"Adam ({device.type.upper()}) — Iter {step + 1}/{num_iterations} | γ={learned_gamma:.2f} | Loss: {loss_val:.5f}",
            )

    with torch.no_grad():
        raw_a_end = (MAX_ALPHA_CAP * torch.sigmoid(theta_alpha)) * M_tensor
        alpha_sub = (
            torch.maximum(raw_a_end, opaque_floor_tensor)[0, 0]
            .detach()
            .cpu()
            .numpy()
            .astype(np.float32)
        )
        w_sub = (
            (torch.sigmoid(theta_w)[0].permute(1, 2, 0) * 255.0)
            .detach()
            .cpu()
            .numpy()
            .astype(np.float32)
        )

    if device.type == "cuda":
        del I_tensor, I_gamma_fixed, M_tensor, theta_alpha, theta_w
        torch.cuda.empty_cache()

    alpha_full = np.zeros((height, width), dtype=np.float32)
    w_full = np.full((height, width, 3), 255.0, dtype=np.float32)
    alpha_full[y0:y1, x0:x1] = alpha_sub
    w_full[y0:y1, x0:x1] = np.clip(w_sub, 0.0, 255.0)
    alpha_full[init_mask_u8 == 0] = 0.0

    if progress_cb is not None:
        progress_cb(1.0, f"Optimización finalizada (γ={learned_gamma:.2f}).")

    return WatermarkModel(
        width=width,
        height=height,
        num_images_used=n_imgs,
        detection_score=detection_score,
        optimized_mask=init_mask_u8,
        alpha_map=alpha_full,
        w_map=w_full,
        blend_gamma=learned_gamma,
        group_key_tag=group_key_tag,
        trained_threshold=float(threshold),
        loss_history=loss_history,
        device_used=device_label,
    )


def _pool_aligned_sibling_images(
    target_w: int,
    target_h: int,
    base_imgs_u8: np.ndarray,
    own_filenames: List[str],
    input_dir: Path,
    max_px_diff: int = 16,
) -> Tuple[np.ndarray, str]:
    """
    Para grupos pequeños (`N < MIN_STANDALONE_GROUP_IMAGES`, ej. `481x720` con 4 fotos o `600x900` con 7 fotos),
    busca en `input_dir` grupos hermanos mayores (`|dw|, |dh| <= 16 px`), verifica por correlación cruzada 2D
    (`matchTemplate`) que comparten exactamente la misma plantilla de marca y fusiona muestras diversas alineadas
    con desplazamiento exacto `(dx, dy)` para evitar sobreajuste por muestra pequeña.
    """
    n_own = int(base_imgs_u8.shape[0])
    needed = MAX_ESTIMATION_IMAGES - n_own
    if needed <= 0 or not input_dir.exists():
        return base_imgs_u8, ""

    all_groups = scan_resolution_groups(input_dir, detect_subclusters=True)
    own_set = set(own_filenames)
    sib_candidates: List[ResolutionGroup] = []
    for grp in all_groups.values():
        if (grp.width, grp.height) == (target_w, target_h):
            continue
        if abs(grp.width - target_w) <= max_px_diff and abs(grp.height - target_h) <= max_px_diff:
            if grp.count >= max(6, n_own + 3) and not (own_set & set(grp.filenames)):
                sib_candidates.append(grp)

    if not sib_candidates:
        return base_imgs_u8, ""

    mag_target = _median_gradient_magnitude_from_u8(base_imgs_u8)
    best_grp: Optional[ResolutionGroup] = None
    best_corr = -1.0
    best_mode = "crop_shift"
    best_shift = (0, 0)
    best_sib_stack: Optional[np.ndarray] = None

    for cand_grp in sib_candidates:
        if cand_grp.count > needed:
            thumbs_c = np.stack(
                [_get_photo_descriptors(input_dir / fn)[2] for fn in cand_grp.filenames],
                axis=0,
            )
            sel_c = select_diverse_subset_indices(thumbs_c, max_count=needed)
            cand_files = [cand_grp.filenames[i] for i in sel_c]
        else:
            cand_files = list(cand_grp.filenames)

        sib_imgs = np.stack(
            [np.array(load_image_exif_safe(input_dir / fn), dtype=np.uint8) for fn in cand_files],
            axis=0,
        )
        mag_sib = _median_gradient_magnitude_from_u8(sib_imgs)
        mode, dx, dy, corr = _align_sibling_gradient_maps(
            mag_target, mag_sib, max_shift_px=max_px_diff
        )
        min_corr = 0.45 if n_own <= 2 else 0.65
        if corr >= min_corr and corr > best_corr:
            best_corr = corr
            best_grp = cand_grp
            best_mode = mode
            best_shift = (dx, dy)
            best_sib_stack = sib_imgs

    if best_grp is None or best_sib_stack is None:
        return base_imgs_u8, ""

    dx, dy = best_shift
    warped_list = [
        _warp_array_from_sibling(
            im,
            target_w,
            target_h,
            best_mode,
            dx,
            dy,
            interp=cv2.INTER_LINEAR,
            border_mode=cv2.BORDER_REFLECT_101,
        )
        for im in best_sib_stack
    ]
    pooled = np.concatenate([base_imgs_u8, np.stack(warped_list, axis=0)], axis=0)
    tag_note = (
        f" [+{len(warped_list)} fotos hermanas de {best_grp.key} Δ=({dx:+d},{dy:+d}) r={best_corr:.2f}]"
    )
    return pooled, tag_note


def estimate_watermark_model(
    filenames: List[str],
    input_dir: Path = INPUT_DIR,
    threshold: float = 0.10,
    num_iterations: int = 220,
    group_key_tag: str = "",
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> WatermarkModel:
    """
    Carga hasta `MAX_ESTIMATION_IMAGES` fotografías con muestreo anti-ráfaga (máxima diversidad
    de fondos), fusiona automáticamente muestras alineadas 2D de grupos hermanos cuando `N < 10`,
    y delega al motor universal `estimate_watermark_model_from_arrays`.
    """
    if len(filenames) < 1:
        raise ValueError("La lista de fotografías está vacía.")

    if len(filenames) > MAX_ESTIMATION_IMAGES:
        thumbs_all = np.stack(
            [_get_photo_descriptors(input_dir / fn)[2] for fn in filenames],
            axis=0,
        )
        sel_idx = select_diverse_subset_indices(thumbs_all, max_count=MAX_ESTIMATION_IMAGES)
        selected_files = [filenames[i] for i in sel_idx]
    else:
        selected_files = list(filenames)

    n_imgs = len(selected_files)
    stack_u8: List[np.ndarray] = []
    target_size: Tuple[int, int] | None = None

    for idx, fname in enumerate(selected_files):
        if progress_cb is not None:
            progress_cb(
                0.03 + 0.17 * (idx / n_imgs),
                f"Cargando foto diversa {idx + 1}/{n_imgs}: {fname}",
            )
        img = load_image_exif_safe(input_dir / fname)
        if target_size is None:
            target_size = img.size
        elif img.size != target_size:
            raise ValueError(
                f"Dimensiones inconsistentes en {fname}: {img.size} != {target_size}"
            )
        stack_u8.append(np.array(img, dtype=np.uint8))

    imgs_arr = np.stack(stack_u8, axis=0)
    del stack_u8

    sibling_note = ""
    if len(filenames) < MIN_STANDALONE_GROUP_IMAGES and target_size is not None:
        imgs_arr, sibling_note = _pool_aligned_sibling_images(
            target_w=target_size[0],
            target_h=target_size[1],
            base_imgs_u8=imgs_arr,
            own_filenames=filenames,
            input_dir=input_dir,
            max_px_diff=16,
        )

    if imgs_arr.shape[0] < 2:
        raise ValueError(
            "Se necesitan al menos 2 fotografías de la misma marca/resolución (o un grupo hermano cercano) "
            "para estimar el modelo matemático."
        )

    model = estimate_watermark_model_from_arrays(
        imgs_arr,
        threshold=threshold,
        num_iterations=num_iterations,
        group_key_tag=group_key_tag,
        progress_cb=progress_cb,
    )
    if sibling_note:
        model.device_used = f"{model.device_used}{sibling_note}"
    return model


def build_precision_mask(
    model: WatermarkModel,
    threshold: float = 0.08,
    feather_px: float = 1.5,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Construye la máscara activa y el peso de suavizado (feathering) respetando que
    alpha es estrictamente 0 fuera de `model.optimized_mask`.
    Si el usuario sube el umbral por encima de `trained_threshold`, recorta bordes débiles en vivo.
    """
    thr = float(np.clip(threshold, 0.005, 0.90))
    if abs(thr - model.trained_threshold) <= 1e-4:
        binary = (model.optimized_mask > 0) & (model.alpha_map > 0.004)
        binary_u8 = (binary.astype(np.uint8)) * 255
    elif thr > model.trained_threshold:
        seed = (model.detection_score >= thr).astype(np.uint8) * 255
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        dil = cv2.dilate(seed, ker, iterations=1)
        # Conservar también píxeles interiores sólidos con alpha alto ya optimizados
        keep_solid = model.alpha_map >= min(0.85, max(0.18, thr * 1.6))
        binary_u8 = np.where(
            (model.optimized_mask > 0) & ((dil > 0) | keep_solid) & (model.alpha_map > 0.005),
            255,
            0,
        ).astype(np.uint8)
    else:
        # Si el usuario baja el umbral en el slider, activar todo lo disponible en optimized_mask
        binary_u8 = np.where(
            (model.optimized_mask > 0) & (model.alpha_map > 0.003),
            255,
            0,
        ).astype(np.uint8)

    f_px = float(np.clip(feather_px, 0.0, 5.0))
    if f_px <= 0.05 or not np.any(binary_u8):
        return binary_u8, (binary_u8.astype(np.float32) / 255.0)

    # Dentro de binary_u8 el peso es 1.0 (para no atenuar letras finas ni interiores);
    # el suavizado cae suavemente a 0 en el borde pero restringido donde alpha_map > 0
    dist_out = cv2.distanceTransform((binary_u8 == 0).astype(np.uint8), cv2.DIST_L2, 5)
    t = np.clip(dist_out / max(f_px, 1e-3), 0.0, 1.0)
    weight = (0.5 * (1.0 + np.cos(np.pi * t))).astype(np.float32)
    weight = np.where((dist_out <= f_px) & (model.optimized_mask > 0), weight, 0.0)
    weight = np.where(binary_u8 > 0, 1.0, weight)

    # Si feather_px > 0 y la máscara abarca todo optimized_mask, suavizar ligeramente
    # solo el último píxel interior del contorno donde alpha ya es casi 0
    if f_px >= 0.5:
        dist_in = cv2.distanceTransform((binary_u8 > 0).astype(np.uint8), cv2.DIST_L2, 3)
        boundary_soft = np.clip(dist_in / min(f_px, 1.5), 0.35, 1.0)
        # Solo suavizar el borde exterior donde alpha es pequeño (< 0.12), jamás el trazo real
        weight = np.where((binary_u8 > 0) & (model.alpha_map < 0.10), weight * boundary_soft, weight)

    return binary_u8, np.clip(weight, 0.0, 1.0)


def split_physical_watermark_regimes(
    model: WatermarkModel,
    threshold: float = 0.10,
    fine_dilate_px: int = 1,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Clasificador Universal por Geometría y Régimen Físico de Opacidad (100% agnóstico al color W):
      - `mask_body` (uint8 0/255): cuerpos medianos y gruesos de la marca (diámetro >= ~5*sf px),
        sean logos blancos translúcidos, negros, grises, amarillos o sellos opacos.
      - `mask_fine_stroke` (uint8 0/255): trazos finos (textos blancos, negros o de color, URLs,
        mallas diagonales punteadas de grosor <= ~4*sf px) que sufren artefactos de bloque JPG 8x8/4:2:0.
      - `mask_fine_dilated` (uint8 0/255): `mask_fine_stroke` dilatada proporcionalmente a la escala.
    """
    binary_u8, _ = build_precision_mask(model, threshold=threshold, feather_px=0.0)
    active = binary_u8 > 0
    if not np.any(active):
        empty = np.zeros_like(binary_u8)
        return empty, empty, empty

    sf = _resolution_scale_factor(model.width, model.height)
    thr_eff = float(np.clip(threshold, 0.005, 0.90))

    # Núcleo real de opacidad (sin la falda exterior de gradiente) para medir grosor euclidiano exacto
    core_active_u8 = ((active & (model.alpha_map >= 0.16)).astype(np.uint8)) * 255

    # Transformada de Distancia Euclidiana (100% invariante a rotación 0°/45°/90°):
    # separa cuerpos gruesos (semiancho >= 2.15*sf px -> trazo >= ~4.5*sf px) de trazos finos y mallas diagonales.
    dt_core = cv2.distanceTransform((core_active_u8 > 0).astype(np.uint8), cv2.DIST_L2, 5)
    thick_opened = (dt_core >= (2.15 * sf)).astype(np.uint8) * 255

    # Reconstruir puntas/vértices agudos pertenecientes a letras gruesas ('A', 'M', 'V', esquinas 'L')
    r_rec = max(3, int(round(3.0 * sf)))
    ker_rec = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_rec + 1, 2 * r_rec + 1))
    thick_body_zone = cv2.dilate(thick_opened, ker_rec, iterations=1) > 0

    # Trazos finos universales (cualquier color W): activos con opacidad real que NO pertenecen a un cuerpo grueso
    fine_candidates = (
        active
        & (~thick_body_zone)
        & (model.alpha_map >= 0.14)
        & (model.detection_score >= max(thr_eff * 0.90, 0.075))
    )
    fine_u8 = (fine_candidates.astype(np.uint8)) * 255
    if np.any(fine_u8):
        min_area = max(3, int(round(3 * sf)))
        num_l, labels, stats, _ = cv2.connectedComponentsWithStats(fine_u8, connectivity=8)
        if num_l > 1:
            keep_f = np.zeros(num_l, dtype=bool)
            for lbl in range(1, num_l):
                comp = labels == lbl
                area = int(stats[lbl, cv2.CC_STAT_AREA])
                peak_a = float(np.max(model.alpha_map[comp]))
                peak_sc = float(np.max(model.detection_score[comp]))
                if area >= min_area and peak_a >= 0.18 and peak_sc >= max(thr_eff * 1.0, 0.09):
                    keep_f[lbl] = True
            fine_u8 = np.where(keep_f[labels], 255, 0).astype(np.uint8)

    # Cuerpo principal de la marca (`mask_body`): todo componente con cuerpo grueso o halo asociado
    body_seed = (active & (fine_u8 == 0) & ((thick_body_zone) | (model.alpha_map >= 0.10))).astype(np.uint8) * 255
    if np.any(body_seed):
        min_body_area = max(8, int(round(8 * sf)))
        num_b, labels_b, stats_b, _ = cv2.connectedComponentsWithStats(body_seed, connectivity=8)
        if num_b > 1:
            keep_b = np.zeros(num_b, dtype=bool)
            for lbl in range(1, num_b):
                comp = labels_b == lbl
                area = int(stats_b[lbl, cv2.CC_STAT_AREA])
                peak_a = float(np.max(model.alpha_map[comp]))
                peak_sc = float(np.max(model.detection_score[comp]))
                if area >= min_body_area and peak_a >= 0.12 and peak_sc >= max(thr_eff * 1.0, 0.09):
                    keep_b[lbl] = True
            body_seed = np.where(keep_b[labels_b], 255, 0).astype(np.uint8)
        ker_grow = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        body_grown = cv2.dilate(body_seed, ker_grow, iterations=1) > 0
        body_u8 = np.where(active & (fine_u8 == 0) & ((body_seed > 0) | body_grown), 255, 0).astype(np.uint8)
    else:
        body_u8 = np.zeros_like(binary_u8)

    rad = max(1, int(round(np.clip(fine_dilate_px, 1, 3) * sf)))
    if np.any(fine_u8):
        ker_t = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rad + 1, 2 * rad + 1))
        fine_dil_u8 = cv2.dilate(fine_u8, ker_t, iterations=1)
    else:
        fine_dil_u8 = np.zeros_like(fine_u8)

    return body_u8, fine_u8, fine_dil_u8


def split_dark_and_text_masks(
    model: WatermarkModel,
    threshold: float = 0.10,
    text_dilate_px: int = 1,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Alias retrocompatible hacia el clasificador universal por regímenes físicos y geométricos."""
    return split_physical_watermark_regimes(
        model,
        threshold=threshold,
        fine_dilate_px=text_dilate_px,
    )


def render_submasks_overlay_preview(
    model: WatermarkModel,
    base_image: Optional[Image.Image] = None,
    threshold: float = 0.10,
    text_dilate_px: int = 2,
    use_lama_on_text: bool = True,
) -> Image.Image:
    """
    Visualiza las dos sub-máscaras detectadas superpuestas:
      - Azul: `mask_dark` (logo oscuro, LUMEPIC y esquinas -> Alpha Unblending con Boost)
      - Rojo: `mask_text` (textos claros -> LaMa selectivo si está activo, incluyendo dilatación)
    """
    h, w = model.height, model.width
    dark_u8, text_core_u8, text_dil_u8 = split_dark_and_text_masks(
        model, threshold=threshold, text_dilate_px=text_dilate_px
    )

    if base_image is not None and base_image.size == (w, h):
        gray = np.array(base_image.convert("L"), dtype=np.float32) * 0.30
        canvas = np.repeat(gray[:, :, None], 3, axis=2)
    else:
        canvas = np.full((h, w, 3), 22.0, dtype=np.float32)

    active_text_u8 = text_dil_u8 if use_lama_on_text else text_core_u8
    effective_dark = (dark_u8 > 0) & (active_text_u8 == 0 if use_lama_on_text else True)

    # Azul vivo para mask_dark
    blue_col = np.array([45.0, 140.0, 255.0], dtype=np.float32)
    canvas[effective_dark] = 0.22 * canvas[effective_dark] + 0.78 * blue_col

    # Rojo coral para el anillo dilatado de texto y rojo intenso para el núcleo del texto
    if use_lama_on_text:
        halo_text = (text_dil_u8 > 0) & (text_core_u8 == 0)
        halo_col = np.array([255.0, 110.0, 110.0], dtype=np.float32)
        canvas[halo_text] = 0.35 * canvas[halo_text] + 0.65 * halo_col

    red_col = np.array([255.0, 48.0, 64.0], dtype=np.float32)
    core_m = text_core_u8 > 0
    canvas[core_m] = 0.15 * canvas[core_m] + 0.85 * red_col

    return Image.fromarray(np.clip(np.round(canvas), 0, 255).astype(np.uint8), mode="RGB")


def _soft_clamp_alpha_min_complement(
    alpha_vals: np.ndarray,
    min_one_minus_alpha: float = 0.15,
) -> np.ndarray:
    """
    Aplica un clamp suave C^1 sobre alpha de modo que `1 - alpha >= min_one_minus_alpha` (0.15),
    es decir `alpha <= 0.85`, evitando amplificar ruido de compresión en zonas oscuras.
    """
    max_a = float(1.0 - min_one_minus_alpha)  # 0.85
    knee = max_a - 0.10  # transición suave desde 0.75 hasta 0.85
    above = alpha_vals > knee
    out = np.clip(alpha_vals, 0.0, max_a).astype(np.float32, copy=True)
    if np.any(above):
        out[above] = knee + 0.10 * np.tanh((alpha_vals[above] - knee) / 0.10)
    return np.clip(out, 0.0, max_a)


def render_alpha_grayscale_preview(
    model: WatermarkModel,
    threshold: float = 0.08,
) -> Image.Image:
    """
    Visualiza el mapa `alpha` resultante en escala de grises [0..255]
    ( escalado respecto a 1.0 para apreciar con precisión si el interior de las letras
    gruesas quedó sólido y las sombras finas capturadas ).
    """
    binary_u8, weight = build_precision_mask(model, threshold=threshold, feather_px=1.0)
    eff_a = np.where(binary_u8 > 0, model.alpha_map, model.alpha_map * weight)
    vis_u8 = np.clip(np.round((eff_a / MAX_ALPHA_CAP) * 255.0), 0, 255).astype(np.uint8)
    return Image.fromarray(vis_u8, mode="L")


def render_extracted_watermark_preview(
    model: WatermarkModel,
    threshold: float = 0.08,
) -> Image.Image:
    """Renderiza la marca extraída (alpha * W compuesta sobre damero gris neutro)."""
    h, w = model.height, model.width
    _, feather = build_precision_mask(model, threshold=threshold, feather_px=1.0)

    tile = 24
    yy = (np.arange(h)[:, None] // tile) % 2
    xx = (np.arange(w)[None, :] // tile) % 2
    checker = np.where((yy ^ xx) == 0, 68.0, 106.0).astype(np.float32)[:, :, None]
    canvas = np.repeat(checker, 3, axis=2)

    eff_alpha = np.clip(model.alpha_map * feather, 0.0, 1.0)[:, :, None]
    comp = (1.0 - eff_alpha) * canvas + eff_alpha * model.w_map
    return Image.fromarray(np.clip(np.round(comp), 0, 255).astype(np.uint8), mode="RGB")


def render_loss_curve_image(loss_history: List[float], device_used: str = "") -> Image.Image:
    """Genera una gráfica nítida de la evolución del Loss durante las iteraciones de Adam."""
    W_img, H_img = 560, 220
    img = Image.new("RGB", (W_img, H_img), color=(18, 24, 38))
    draw = ImageDraw.Draw(img)

    pad_l, pad_r, pad_t, pad_b = 58, 20, 34, 34
    plot_w = W_img - pad_l - pad_r
    plot_h = H_img - pad_t - pad_b

    # Marco y cuadrícula
    for i in range(5):
        gy = pad_t + int(round(plot_h * i / 4))
        draw.line([(pad_l, gy), (W_img - pad_r, gy)], fill=(42, 52, 74), width=1)

    draw.rectangle([pad_l, pad_t, W_img - pad_r, H_img - pad_b], outline=(75, 92, 125), width=1)

    if not loss_history:
        draw.text((pad_l + 20, pad_t + 60), "Sin historial de optimización", fill=(200, 210, 230))
        return img

    vals = np.array(loss_history, dtype=np.float64)
    v_min = float(np.min(vals))
    v_max = float(np.max(vals))
    span = max(v_max - v_min, 1e-6)

    pts = []
    n = len(vals)
    for idx, val in enumerate(vals):
        px = pad_l + int(round((idx / max(1, n - 1)) * plot_w))
        py = pad_t + int(round((1.0 - (val - v_min) / span) * plot_h))
        pts.append((px, py))

    if len(pts) >= 2:
        draw.line(pts, fill=(56, 189, 248), width=2)

    reduction_pct = ((vals[0] - vals[-1]) / max(vals[0], 1e-8)) * 100.0
    dev_short = "CUDA GPU" if "cuda" in device_used.lower() else "CPU"
    title = f"Adam Loss ({n} iters, {dev_short}) | {vals[0]:.4f} -> {vals[-1]:.4f} (-{reduction_pct:.1f}%)"
    draw.text((14, 10), title, fill=(226, 232, 240))
    draw.text((6, pad_t - 4), f"{v_max:.3f}", fill=(148, 163, 184))
    draw.text((6, H_img - pad_b - 10), f"{v_min:.3f}", fill=(148, 163, 184))
    draw.text((pad_l, H_img - 22), "Iter 1", fill=(148, 163, 184))
    draw.text((W_img - pad_r - 58, H_img - 22), f"Iter {n}", fill=(148, 163, 184))
    return img


def find_optimal_photo_alpha_scale(
    orig_u8: np.ndarray,
    alpha_map: np.ndarray,
    w_map: np.ndarray,
    binary_mask: np.ndarray,
    base_alpha_scale: float = 1.0,
) -> float:
    """
    Busca para una foto individual el multiplicador escalar óptimo en [0.85, 1.15]
    sobre `base_alpha_scale` que minimiza la energía de gradientes residuales (ponderada
    en los contornos de la marca) sin inducir saturación.
    """
    if not np.any(binary_mask):
        return float(base_alpha_scale)

    ys, xs = np.nonzero(binary_mask)
    y0 = max(0, int(ys.min()) - 2)
    y1 = min(orig_u8.shape[0], int(ys.max()) + 3)
    x0 = max(0, int(xs.min()) - 2)
    x1 = min(orig_u8.shape[1], int(xs.max()) + 3)

    img_box = orig_u8[y0:y1, x0:x1].astype(np.float32)
    a_box = alpha_map[y0:y1, x0:x1, None]
    w_box = w_map[y0:y1, x0:x1]
    m_box = (binary_mask[y0:y1, x0:x1] > 0).astype(np.float32)

    # Peso mayor exactamente sobre las transiciones de alpha (donde cualquier sub/sobre-corrección deja escalón)
    agx = np.abs(a_box[:, 1:, 0] - a_box[:, :-1, 0])
    agy = np.abs(a_box[1:, :, 0] - a_box[:-1, :, 0])
    wx = (4.0 * agx + 0.15 * np.maximum(m_box[:, 1:], m_box[:, :-1]))[:, :, None]
    wy = (4.0 * agy + 0.15 * np.maximum(m_box[1:, :], m_box[:-1, :]))[:, :, None]

    multipliers = np.linspace(0.92, 1.06, 15, dtype=np.float32)
    best_mult = 1.0
    best_score = float("inf")

    for mult in multipliers:
        eff_scale = float(base_alpha_scale) * float(mult)
        a_eff = np.clip(a_box * eff_scale, 0.0, 0.955)
        raw_o = (img_box - a_eff * w_box) / np.maximum(1.0 - a_eff, 0.045)
        clipped_o = np.clip(raw_o, 0.0, 255.0)

        gx = np.abs(clipped_o[:, 1:, :] - clipped_o[:, :-1, :])
        gy = np.abs(clipped_o[1:, :, :] - clipped_o[:-1, :, :])

        grad_energy = float(np.sum(gx * wx) + np.sum(gy * wy))
        clip_penalty = (
            float(np.sum((np.maximum(0.0, 2.0 - raw_o) + np.maximum(0.0, raw_o - 253.0)) * m_box[:, :, None]))
            * 0.40
        )
        reg_prior = float((mult - 1.0) ** 2) * grad_energy * 0.08

        score = grad_energy + clip_penalty + reg_prior
        if score < best_score:
            best_score = score
            best_mult = float(mult)

    return float(base_alpha_scale) * best_mult


def _compute_local_clean_envelope(
    orig_u8: np.ndarray,
    binary_mask: np.ndarray,
    sf: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Estima la envolvente fotométrica local limpia `(clean_min_rgb, clean_max_rgb)` en `[0, 255]`
    a partir exclusivamente de los píxeles fuera de la máscara (`binary_mask == 0`).
    Impide que el desmezclado queme siluetas blancas (`255`) sobre cielos nublados claros o
    manchas negras (`0`) sobre follaje oscuro, sin restringir bordes reales de alto contraste.
    """
    h, w = orig_u8.shape[:2]
    ds = 2 if min(h, w) >= 320 else 1
    if ds > 1:
        sw, sh = max(16, w // ds), max(16, h // ds)
        small_img = cv2.resize(orig_u8, (sw, sh), interpolation=cv2.INTER_AREA)
        small_mask = cv2.resize(binary_mask, (sw, sh), interpolation=cv2.INTER_NEAREST) > 0
    else:
        small_img = orig_u8.copy()
        small_mask = binary_mask > 0

    rad = max(3, int(round((6.5 * sf) / ds)))
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rad + 1, 2 * rad + 1))

    hi_seed = small_img.copy()
    hi_seed[small_mask] = 0
    lo_seed = small_img.copy()
    lo_seed[small_mask] = 255

    clean_max_s = cv2.dilate(hi_seed, ker, iterations=1).astype(np.float32)
    clean_min_s = cv2.erode(lo_seed, ker, iterations=1).astype(np.float32)

    # Si hay un sello ancho cuyo interior queda a > rad píxeles del borde limpio, expandir una segunda pasada allí
    unreached = clean_max_s < clean_min_s
    if np.any(unreached):
        cmax2 = cv2.dilate(clean_max_s.astype(np.uint8), ker, iterations=2).astype(np.float32)
        cmin2 = cv2.erode(clean_min_s.astype(np.uint8), ker, iterations=2).astype(np.float32)
        still_bad = cmax2 < cmin2
        cmax2[still_bad] = 255.0
        cmin2[still_bad] = 0.0
        clean_max_s = np.where(unreached, cmax2, clean_max_s)
        clean_min_s = np.where(unreached, cmin2, clean_min_s)

    clean_max_s = cv2.GaussianBlur(clean_max_s, (5, 5), sigmaX=1.4)
    clean_min_s = cv2.GaussianBlur(clean_min_s, (5, 5), sigmaX=1.4)

    if ds > 1:
        clean_max = cv2.resize(clean_max_s, (w, h), interpolation=cv2.INTER_LINEAR)
        clean_min = cv2.resize(clean_min_s, (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        clean_max, clean_min = clean_max_s, clean_min_s
    return clean_min, clean_max


def _soft_clamp_to_clean_envelope(
    unblended_pts: np.ndarray,
    clean_min_pts: np.ndarray,
    clean_max_pts: np.ndarray,
    alpha_pts: np.ndarray,
) -> np.ndarray:
    """
    Amortigua suavemente (rodilla `tanh`) EXCLUSIVAMENTE cerca de los extremos de saturación del sensor
    (`[0..14]` negro aplastado y `[241..255]` blanco quemado):
      - Elimina siluetas blancas quemadas (`255`) en cielos claros y manchas negras (`0`) en follaje oscuro.
      - Jamás recorta tonos medios/altos legítimos (como un dorsal blanco o rostro oculto tras una marca ancha
        sobre fondo oscuro), porque `allow_hi >= 241` y `allow_lo <= 14`.
    """
    allow_hi = np.clip(np.maximum(241.0, clean_max_pts + 3.5), 241.0, 255.0)
    allow_lo = np.clip(np.minimum(14.0, clean_min_pts - 3.5), 0.0, 14.0)

    knee = 4.0
    out = unblended_pts.copy()

    hi_start = allow_hi - knee
    over = out > hi_start
    if np.any(over):
        out[over] = hi_start[over] + (knee + 1.5) * np.tanh(
            (out[over] - hi_start[over]) / (knee + 1.5)
        )

    lo_start = allow_lo + knee
    under = out < lo_start
    if np.any(under):
        out[under] = lo_start[under] - (knee + 1.5) * np.tanh(
            (lo_start[under] - out[under]) / (knee + 1.5)
        )

    out = np.clip(out, 0.0, 255.0)
    w_env = np.clip((alpha_pts[:, None] - 0.12) / 0.22, 0.0, 1.0)
    return (1.0 - w_env) * unblended_pts + w_env * out


def _refine_chroma_420_artifacts(
    unblended_u8: np.ndarray,
    active_support: np.ndarray,
    w_chroma_full: np.ndarray,
    alpha_map: np.ndarray,
) -> np.ndarray:
    """
    Suavizado cromático guiado exclusivo en `(Cr, Cb)` (espacio `YCrCb`, manteniendo la luminancia
    `Y` 100% intacta) sobre huellas de marcas de color saturado (`w_chroma >= 0.25`, `alpha >= 0.26`).
    Cancela los artefactos de bloques `2x2` del submuestreo JPG `4:2:0` amplificados por `1/(1 - alpha)`.
    """
    chroma_zone = active_support & (w_chroma_full >= 0.25) & (alpha_map >= 0.26)
    if not np.any(chroma_zone):
        return unblended_u8

    ys, xs = np.nonzero(chroma_zone)
    h, w = unblended_u8.shape[:2]
    pad = 8
    y0, y1 = max(0, int(ys.min()) - pad), min(h, int(ys.max()) + pad + 1)
    x0, x1 = max(0, int(xs.min()) - pad), min(w, int(xs.max()) + pad + 1)

    roi_rgb = unblended_u8[y0:y1, x0:x1]
    roi_zone = chroma_zone[y0:y1, x0:x1]
    roi_alpha = alpha_map[y0:y1, x0:x1]

    ycrcb = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2YCrCb)
    y_ch = ycrcb[:, :, 0]
    cr_u8 = ycrcb[:, :, 1]
    cb_u8 = ycrcb[:, :, 2]

    cr_med = cv2.medianBlur(cr_u8, 3)
    cb_med = cv2.medianBlur(cb_u8, 3)
    cr_bil = cv2.bilateralFilter(cr_med, d=5, sigmaColor=28, sigmaSpace=2.6)
    cb_bil = cv2.bilateralFilter(cb_med, d=5, sigmaColor=28, sigmaSpace=2.6)

    w_chr = np.clip((roi_alpha - 0.22) / 0.42, 0.0, 0.88).astype(np.float32)
    cr_new = np.clip(
        np.round((1.0 - w_chr) * cr_u8.astype(np.float32) + w_chr * cr_bil.astype(np.float32)),
        0,
        255,
    ).astype(np.uint8)
    cb_new = np.clip(
        np.round((1.0 - w_chr) * cb_u8.astype(np.float32) + w_chr * cb_bil.astype(np.float32)),
        0,
        255,
    ).astype(np.uint8)

    ycrcb_clean = ycrcb.copy()
    ycrcb_clean[:, :, 0] = y_ch
    ycrcb_clean[:, :, 1] = np.where(roi_zone, cr_new, cr_u8)
    ycrcb_clean[:, :, 2] = np.where(roi_zone, cb_new, cb_u8)

    rgb_clean = cv2.cvtColor(ycrcb_clean, cv2.COLOR_YCrCb2RGB)
    out = unblended_u8.copy()
    out_roi = out[y0:y1, x0:x1]
    out_roi[roi_zone] = rgb_clean[roi_zone]
    return out


def _refine_jpg_border_artifacts(
    unblended_u8: np.ndarray,
    binary_mask: np.ndarray,
    alpha_map: np.ndarray,
) -> np.ndarray:
    """
    Aplica un filtrado bilateral guiado muy sutil EXCLUSIVAMENTE en un borde fino de 1-2 px
    alrededor de los trazos (especialmente letras blancas finas donde la compresión JPG 8x8
    deja halos cromáticos y ringing), sin difuminar el resto de la fotografía.
    """
    if not np.any(binary_mask):
        return unblended_u8

    # Detectar contornos de transición de la marca (anillo de 1-2 px en bordes de letras)
    ker3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    ker5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    # Tanto el borde de la máscara como las crestas de alto gradiente de alpha (letras blancas finas)
    alpha_u8 = np.clip(alpha_map * 255.0, 0, 255).astype(np.uint8)
    alpha_grad = cv2.morphologyEx(alpha_u8, cv2.MORPH_GRADIENT, ker3)
    mask_edge = cv2.morphologyEx(binary_mask, cv2.MORPH_GRADIENT, ker5)

    # Anillo de 1-2 px centrado en bordes de letras finas y contornos
    thin_or_border = ((mask_edge > 0) | (alpha_grad > 22)) & (
        cv2.dilate(binary_mask, ker3, iterations=1) > 0
    )
    if not np.any(thin_or_border):
        return unblended_u8

    # Filtro bilateral de radio pequeño: limpia ruido mosquito/bloques JPG conservando bordes reales de la foto
    bilateral = cv2.bilateralFilter(unblended_u8, d=5, sigmaColor=24, sigmaSpace=2.5)

    out = unblended_u8.copy()
    # Peso de mezcla sutil (75% bilateral en bordes de alto gradiente de alpha, 0% fuera del anillo de 1-2 px)
    blend_w = np.where(thin_or_border, 0.72, 0.0).astype(np.float32)[:, :, None]
    refined = (1.0 - blend_w) * out.astype(np.float32) + blend_w * bilateral.astype(np.float32)
    out[thin_or_border] = np.clip(np.round(refined[thin_or_border]), 0, 255).astype(np.uint8)
    return out


def apply_alpha_unblending(
    image: Image.Image,
    model: WatermarkModel,
    alpha_scale: float = 1.0,
    threshold: float = 0.08,
    feather_px: float = 1.5,
    refine_jpg_edges: bool = False,
    auto_tune_photo_alpha: bool = False,
    lama_edge_postprocess: bool = False,
    dark_boost: float = 1.05,
    use_lama_on_text: bool = True,
    text_dilate_px: int = 2,
) -> Tuple[Image.Image, Image.Image, float]:
    """
    Pipeline Híbrido (Alpha Unblending + LaMa selectivo en textos finos):
      1. Separa automáticamente `mask_dark` (lum(W) < 0.45) y `mask_text` (lum(W) >= 0.45).
      2. Aplica Alpha Unblending sobre `mask_dark` con ganancia `alpha_scale * dark_boost`
         y clamp suave `1 - alpha >= 0.15` para levantar sombras oscuras sin amplificar ruido.
      3. Si `use_lama_on_text=True`, NO aplica unblending en `mask_text` dilatada; en su lugar
         ejecuta `SimpleLama` exclusivamente sobre `mask_text` dilatada y mezcla con feathering
         sutil de 1 px en el borde. Si `use_lama_on_text=False`, desmezcla también `mask_text`.
    """
    rgb_img = image.convert("RGB")
    w, h = rgb_img.size
    if (w, h) != (model.width, model.height):
        raise ValueError(
            f"La imagen ({w}x{h}) no coincide con la resolución del modelo ({model.width}x{model.height})."
        )

    binary_mask, feather_w = build_precision_mask(
        model,
        threshold=threshold,
        feather_px=feather_px,
    )
    dark_u8, text_core_u8, text_dil_u8 = split_dark_and_text_masks(
        model,
        threshold=threshold,
        text_dilate_px=int(text_dilate_px),
    )

    mask_vis_u8 = np.clip(np.round(feather_w * 255.0), 0, 255).astype(np.uint8)
    mask_preview_pil = Image.fromarray(mask_vis_u8, mode="L")

    orig_u8 = np.array(rgb_img, dtype=np.uint8)
    out_u8 = orig_u8.copy()

    # Si LaMa limpiará los textos finos, excluimos mask_text_dilated del unblending
    if use_lama_on_text and np.any(text_dil_u8):
        unblend_binary = np.where((binary_mask > 0) & (text_dil_u8 == 0), 255, 0).astype(np.uint8)
        unblend_feather = np.where(text_dil_u8 > 0, 0.0, feather_w).astype(np.float32)
    else:
        unblend_binary = binary_mask
        unblend_feather = feather_w

    active_support = (unblend_feather > 1e-4) & (model.alpha_map > 1e-4)

    if auto_tune_photo_alpha and np.any(unblend_binary):
        effective_scale = find_optimal_photo_alpha_scale(
            orig_u8,
            model.alpha_map,
            model.w_map,
            unblend_binary,
            base_alpha_scale=float(alpha_scale),
        )
    else:
        effective_scale = float(alpha_scale)

    if np.any(active_support):
        # Compensación tonal universal: `model.blend_gamma` modela exactamente la curva física del lote.
        # Si el usuario ajusta `dark_boost` (!= 1.0), se aplica de forma simétrica solo lejos de saturación [0, 255].
        w_lum_full = (
            0.299 * model.w_map[:, :, 0]
            + 0.587 * model.w_map[:, :, 1]
            + 0.114 * model.w_map[:, :, 2]
        ) / 255.0
        w_chroma_full = (np.max(model.w_map, axis=2) - np.min(model.w_map, axis=2)) / 255.0
        true_dark_mask = (dark_u8 > 0) & (w_lum_full < 0.38) & (w_chroma_full < 0.25)

        orig_lum_norm = cv2.GaussianBlur(orig_u8.mean(axis=2).astype(np.float32) / 255.0, (9, 9), sigmaX=2.5)
        dark_bg_taper = np.clip((0.36 - orig_lum_norm) / 0.14, 0.0, 1.0)
        eff_boost_map = 1.0 + (float(dark_boost) - 1.0) * dark_bg_taper

        is_true_dark_f = true_dark_mask.astype(np.float32)
        gain_map = is_true_dark_f * eff_boost_map + (1.0 - is_true_dark_f) * 1.0
        gain_map = cv2.GaussianBlur(gain_map, (3, 3), sigmaX=0.7)

        ys, xs = np.nonzero(active_support)
        i_pts = orig_u8[ys, xs].astype(np.float32)
        fw_pts = unblend_feather[ys, xs, None]
        raw_alpha_pts = model.alpha_map[ys, xs] * effective_scale * gain_map[ys, xs]

        moderate_translucent_pts = (dark_u8[ys, xs] > 0) & (model.alpha_map[ys, xs] < 0.82) & (w_chroma_full[ys, xs] < 0.25)

        alpha_clamped = np.empty_like(raw_alpha_pts, dtype=np.float32)
        if np.any(moderate_translucent_pts):
            alpha_clamped[moderate_translucent_pts] = _soft_clamp_alpha_min_complement(
                raw_alpha_pts[moderate_translucent_pts], min_one_minus_alpha=0.14
            )
        if np.any(~moderate_translucent_pts):
            alpha_clamped[~moderate_translucent_pts] = np.clip(raw_alpha_pts[~moderate_translucent_pts], 0.0, 0.945)

        a_col = alpha_clamped[:, None]
        w_pts = model.w_map[ys, xs]

        denom = np.where(
            moderate_translucent_pts[:, None],
            np.maximum(1.0 - a_col, 0.14),
            np.maximum(1.0 - a_col, 0.055),
        )

        gamma_m = float(getattr(model, "blend_gamma", 1.0))
        if abs(gamma_m - 1.0) <= 0.025:
            unblended_pts = np.clip((i_pts - a_col * w_pts) / denom, 0.0, 255.0)
        else:
            i_norm = np.maximum(i_pts / 255.0, 1e-5)
            w_norm = np.maximum(w_pts / 255.0, 1e-5)
            o_lin = (np.power(i_norm, gamma_m) - a_col * np.power(w_norm, gamma_m)) / denom
            unblended_pts = np.clip(np.power(np.maximum(o_lin, 0.0), 1.0 / gamma_m) * 255.0, 0.0, 255.0)

        sf_img = _resolution_scale_factor(w, h)
        clean_min_env, clean_max_env = _compute_local_clean_envelope(orig_u8, binary_mask, sf_img)
        unblended_pts = _soft_clamp_to_clean_envelope(
            unblended_pts,
            clean_min_env[ys, xs],
            clean_max_env[ys, xs],
            alpha_clamped,
        )

        blended_pts = (1.0 - fw_pts) * i_pts + fw_pts * unblended_pts
        out_u8[ys, xs] = np.clip(np.round(blended_pts), 0, 255).astype(np.uint8)

        out_u8 = _refine_chroma_420_artifacts(out_u8, active_support, w_chroma_full, model.alpha_map)

        high_opacity_zone = active_support & (model.alpha_map > 0.84)
        if np.any(high_opacity_zone):
            bilat_hi = cv2.bilateralFilter(out_u8, d=5, sigmaColor=32, sigmaSpace=3.0)
            hi_w = np.clip((model.alpha_map - 0.82) / 0.12, 0.0, 0.75)[:, :, None]
            mixed_hi = (1.0 - hi_w) * out_u8.astype(np.float32) + hi_w * bilat_hi.astype(np.float32)
            out_u8[high_opacity_zone] = np.clip(
                np.round(mixed_hi[high_opacity_zone]), 0, 255
            ).astype(np.uint8)

        if refine_jpg_edges:
            out_u8 = _refine_jpg_border_artifacts(out_u8, unblend_binary, model.alpha_map)

    # Paso 3: Limpieza selectiva con LaMa exclusivamente sobre textos finos (mask_text dilatada)
    if use_lama_on_text and np.any(text_dil_u8):
        unblended_dark_pil = Image.fromarray(out_u8, mode="RGB")
        # Expandir 1 px adicional en la llamada a LaMa para que el borde de feathering de 1 px
        # esté completamente reconstruido sin rastro de halo blanco
        ker_1px = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        lama_inpaint_mask = cv2.dilate(text_dil_u8, ker_1px, iterations=1)
        lama_pil = LamaEngine.instance().predict(unblended_dark_pil, lama_inpaint_mask)
        lama_u8 = np.array(lama_pil, dtype=np.uint8)

        # Feathering ligero de 1 px en el borde de mask_text_dilated
        feather_text = cv2.GaussianBlur(
            text_dil_u8.astype(np.float32) / 255.0, (5, 5), sigmaX=0.9, sigmaY=0.9
        )
        # Garantizar peso 1.0 en todo el núcleo del texto para no dejar letras fantasma
        feather_text = np.where(text_core_u8 > 0, 1.0, feather_text)
        feather_text = np.where(lama_inpaint_mask > 0, feather_text, 0.0)

        ft_3 = feather_text[:, :, None]
        mixed = (1.0 - ft_3) * out_u8.astype(np.float32) + ft_3 * lama_u8.astype(np.float32)
        out_u8 = np.clip(np.round(mixed), 0, 255).astype(np.uint8)

    result_pil = Image.fromarray(out_u8, mode="RGB")

    if lama_edge_postprocess and np.any(unblend_binary):
        ker3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        edge_ring = cv2.morphologyEx(unblend_binary, cv2.MORPH_GRADIENT, ker3)
        gray_after = cv2.cvtColor(out_u8, cv2.COLOR_RGB2GRAY).astype(np.float32)
        gx_res = cv2.Sobel(gray_after, cv2.CV_32F, 1, 0, ksize=3)
        gy_res = cv2.Sobel(gray_after, cv2.CV_32F, 0, 1, ksize=3)
        sob_mag = np.hypot(gx_res, gy_res)

        residual_edges = ((edge_ring > 0) & (sob_mag > 38.0)).astype(np.uint8) * 255
        if np.any(residual_edges):
            result_pil = LamaEngine.instance().predict(result_pil, residual_edges)

    return result_pil, mask_preview_pil, effective_scale


def sync_model_active_params(
    model: WatermarkModel,
    alpha_scale: float,
    dark_boost: float,
    threshold: float,
    feather_px: float,
    use_lama_text: bool,
    text_dilate_px: int,
    refine_jpg: bool,
    auto_tune_alpha: bool,
    lama_edge_post: bool,
) -> None:
    """Actualiza en el objeto `WatermarkModel` los parámetros activos ajustados por el usuario."""
    model.active_alpha_scale = float(alpha_scale)
    model.active_dark_boost = float(dark_boost)
    model.active_threshold = float(threshold)
    model.active_feather_px = float(feather_px)
    model.active_use_lama_text = bool(use_lama_text)
    model.active_text_dilate_px = int(text_dilate_px)
    model.active_refine_jpg = bool(refine_jpg)
    model.active_auto_tune_alpha = bool(auto_tune_alpha)
    model.active_lama_edge_post = bool(lama_edge_post)


def apply_saved_model_unblending(
    image: Image.Image,
    model: WatermarkModel,
) -> Tuple[Image.Image, float]:
    """
    Ejecuta Alpha Unblending en memoria usando los mapas y todos los parámetros activos
    guardados dentro del modelo `.npz`.
    """
    restored, _, used_scale = apply_alpha_unblending(
        image,
        model,
        alpha_scale=float(model.active_alpha_scale),
        threshold=float(model.active_threshold),
        feather_px=float(model.active_feather_px),
        refine_jpg_edges=bool(model.active_refine_jpg),
        auto_tune_photo_alpha=bool(model.active_auto_tune_alpha),
        lama_edge_postprocess=bool(model.active_lama_edge_post),
        dark_boost=float(model.active_dark_boost),
        use_lama_on_text=bool(model.active_use_lama_text),
        text_dilate_px=int(model.active_text_dilate_px),
    )
    return restored, used_scale


def run_step1_pure_unblending(
    image: Image.Image,
    model: WatermarkModel,
    alpha_scale: float = 1.0,
    dark_boost: float = 1.03,
    threshold: float = 0.10,
    feather_px: float = 1.5,
    refine_jpg_edges: bool = True,
    auto_tune_photo_alpha: bool = False,
) -> Tuple[Image.Image, np.ndarray, np.ndarray, float]:
    """
    Paso 1 puro (100% matemático, sin IA generativa):
    Ejecuta Alpha Unblending sobre la imagen completa (con `dark_boost` y clamp suave
    `1 - alpha >= 0.15` en `mask_dark`) y devuelve:
      - step1_pil: Imagen desmezclada resultante del Paso 1
      - dark_u8: Sub-máscara binaria del logo oscuro (`mask_dark`)
      - text_u8: Sub-máscara binaria de los textos finos claros (`mask_text`)
      - used_scale: Multiplicador efectivo de `alpha_scale` aplicado
    """
    dark_u8, text_u8, _ = split_dark_and_text_masks(
        model, threshold=float(threshold), text_dilate_px=1
    )
    step1_pil, _, used_scale = apply_alpha_unblending(
        image,
        model,
        alpha_scale=float(alpha_scale),
        threshold=float(threshold),
        feather_px=float(feather_px),
        refine_jpg_edges=bool(refine_jpg_edges),
        auto_tune_photo_alpha=bool(auto_tune_photo_alpha),
        lama_edge_postprocess=False,
        dark_boost=float(dark_boost),
        use_lama_on_text=False,
        text_dilate_px=1,
    )
    return step1_pil, dark_u8, text_u8, used_scale


def compute_cosine_ghost_maps(
    step1_image: Image.Image,
    model: WatermarkModel,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Calcula en escala absoluta [0, 1] (SIN normalizar por el máximo de cada imagen):
      - `norm_O = sqrt(Gx_O^2 + Gy_O^2 + 1e-6)` sobre la imagen resultante del Paso 1 (`O` en [0, 1])
      - `norm_W = sqrt(Gx_W^2 + Gy_W^2 + 1e-6)` sobre el mapa `alpha`
      - `cos_sim`: similitud de coseno coherente a lo largo del contorno de la marca en [0, 1].
        Combina `abs(Gx_O * Gx_W + Gy_O * Gy_W) / (norm_O * norm_W)` con coherencia de signo
        local en vecindad 7x7 sobre el borde de la marca para cancelar textura aleatoria del fondo
        (pasto, follaje, piedras) que cruza la marca con signos alternantes.
    """
    gray_o = (
        cv2.cvtColor(
            np.array(step1_image.convert("RGB"), dtype=np.uint8),
            cv2.COLOR_RGB2GRAY,
        ).astype(np.float32)
        / 255.0
    )
    # Gradientes crudos para medir contraste exacto norm_O (protección de bordes fuertes del sujeto)
    gx_o_raw = cv2.Sobel(gray_o, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    gy_o_raw = cv2.Sobel(gray_o, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    norm_o = np.sqrt(gx_o_raw * gx_o_raw + gy_o_raw * gy_o_raw + 1e-6).astype(np.float32)

    gx_w = cv2.Sobel(model.alpha_map, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    gy_w = cv2.Sobel(model.alpha_map, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    norm_w = np.sqrt(gx_w * gx_w + gy_w * gy_w + 1e-6).astype(np.float32)

    # Suavizado ligero sigma=0.85 solo para dirección de gradiente (atenúa grano JPG de 1 px)
    gray_smooth = cv2.GaussianBlur(gray_o, (3, 3), sigmaX=0.85)
    gx_o = cv2.Sobel(gray_smooth, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    gy_o = cv2.Sobel(gray_smooth, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    norm_o_dir = np.sqrt(gx_o * gx_o + gy_o * gy_o + 1e-6)

    signed_cos = (gx_o * gx_w + gy_o * gy_w) / (norm_o_dir * norm_w)
    raw_abs_cos = np.abs(signed_cos)

    # Coherencia de signo a lo largo del contorno de la marca (ventana 7x7 ponderada por borde de alpha):
    # Un fantasma real (sub-corregido oscuro o sobre-corregido claro) mantiene el MISMO signo a lo largo
    # del trazo; textura natural aleatoria (hojas, pasto, ropa) alterna signos y se cancela.
    edge_weight = np.where((norm_w > 0.02) & (norm_o > 0.010) & (norm_o < 0.18), norm_w, 0.0).astype(
        np.float32
    )
    num_coh = cv2.GaussianBlur(signed_cos.astype(np.float32) * edge_weight, (7, 7), sigmaX=1.8)
    den_coh = cv2.GaussianBlur(edge_weight, (7, 7), sigmaX=1.8)
    coherent_cos = np.where(den_coh > 1e-4, np.abs(num_coh) / np.maximum(den_coh, 1e-4), 0.0)

    cos_sim = np.minimum(raw_abs_cos, coherent_cos).astype(np.float32)
    return cos_sim, norm_o, norm_w


_FACE_CASCADES_CACHE: Optional[Tuple[Optional[cv2.CascadeClassifier], Optional[cv2.CascadeClassifier]]] = None


def _get_face_cascades() -> Tuple[Optional[cv2.CascadeClassifier], Optional[cv2.CascadeClassifier]]:
    """Carga y cachea los clasificadores Haar integrados en OpenCV para el escudo facial Places365."""
    global _FACE_CASCADES_CACHE
    if _FACE_CASCADES_CACHE is not None:
        return _FACE_CASCADES_CACHE
    try:
        haar_dir = Path(cv2.data.haarcascades)
        front_p = haar_dir / "haarcascade_frontalface_default.xml"
        prof_p = haar_dir / "haarcascade_profileface.xml"
        c_front = cv2.CascadeClassifier(str(front_p)) if front_p.exists() else None
        c_prof = cv2.CascadeClassifier(str(prof_p)) if prof_p.exists() else None
        if c_front is not None and c_front.empty():
            c_front = None
        if c_prof is not None and c_prof.empty():
            c_prof = None
        _FACE_CASCADES_CACHE = (c_front, c_prof)
    except Exception:
        _FACE_CASCADES_CACHE = (None, None)
    return _FACE_CASCADES_CACHE


def _detect_face_shield_mask(rgb_u8: np.ndarray) -> np.ndarray:
    """
    Detecta rostros humanos con OpenCV Haar Cascade (< 3 ms, cero descargas externas) y devuelve
    una máscara binaria elíptica para proteger facciones (ojos, nariz, boca) frente al sesgo de
    dominio `Places365` de `big-lama`.
    """
    h, w = rgb_u8.shape[:2]
    shield = np.zeros((h, w), dtype=np.uint8)
    c_front, c_prof = _get_face_cascades()
    if c_front is None and c_prof is None:
        return shield

    gray = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2GRAY)
    min_face = max(16, int(round(min(h, w) * 0.032)))
    max_face = int(round(min(h, w) * 0.60))

    boxes: List[Tuple[int, int, int, int]] = []
    if c_front is not None:
        det_f = c_front.detectMultiScale(
            gray,
            scaleFactor=1.12,
            minNeighbors=5,
            minSize=(min_face, min_face),
            maxSize=(max_face, max_face),
        )
        for (fx, fy, fw, fh) in det_f:
            boxes.append((int(fx), int(fy), int(fw), int(fh)))
    if c_prof is not None:
        det_p = c_prof.detectMultiScale(
            gray,
            scaleFactor=1.12,
            minNeighbors=5,
            minSize=(min_face, min_face),
            maxSize=(max_face, max_face),
        )
        for (fx, fy, fw, fh) in det_p:
            boxes.append((int(fx), int(fy), int(fw), int(fh)))

    for (fx, fy, fw, fh) in boxes:
        cx = fx + fw // 2
        cy = fy + fh // 2
        rx = max(6, int(round(fw * 0.48)))
        ry = max(6, int(round(fh * 0.52)))
        cv2.ellipse(shield, (cx, cy), (rx, ry), 0, 0, 360, 255, -1)

    return shield


def build_auto_brush_retouch_mask(
    step1_image: Image.Image,
    model: WatermarkModel,
    dark_u8: np.ndarray,
    text_u8: np.ndarray,
    cosine_threshold: float = 0.80,
    brush_radius_px: int = 1,
    retouch_thin_text: bool = True,
    retouch_logo_ghosts: bool = True,
    precomputed_maps: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
    protect_faces: bool = True,
) -> np.ndarray:
    """
    Construye la máscara quirúrgica del Paso 2 sin normalización por imagen ni bloques invasivos:
      - Protección estricta del sujeto: construye un halo de seguridad alrededor de bordes fuertes
        (`norm_O >= 0.15`) para no invadir jamás dorsales, gafas, chaleco ni rostros.
      - Si `retouch_thin_text=True`: incluye píxeles de `mask_text` donde aún persiste residuo visible
        tras el Paso 1 (omitiendo cielo plano ya limpio al 100%) con dilatación quirúrgica de 1 px.
      - Si `retouch_logo_ghosts=True`: detecta fantasmas coherentes del logo central exigiendo:
          1. Borde real de la marca: `norm_W > 0.025` y `alpha > 0.06` (dentro de `mask_dark`).
          2. Similitud de coseno coherente: `cos_sim > cosine_threshold` (default 0.82).
          3. Contraste intermedio de fantasma (`0.018 < norm_O < 0.15`) fuera del halo de bordes fuertes.
        Filtra componentes pequeños (< 14 px), dilata `brush_radius_px` (1 a 3 px, default 1 px)
        e intersecta con el contorno de la marca dilatado máximo 2 px y fuera de bordes fuertes.
    """
    h, w = model.height, model.width
    sf = _resolution_scale_factor(w, h)
    final_mask_u8 = np.zeros((h, w), dtype=np.uint8)

    cos_sim, norm_o, norm_w = (
        precomputed_maps
        if precomputed_maps is not None
        else compute_cosine_ghost_maps(step1_image, model)
    )

    r1 = max(1, int(round(1.0 * sf)))
    r2 = max(2, int(round(2.0 * sf)))
    ker_1px = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r1 + 1, 2 * r1 + 1))
    ker_2px = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r2 + 1, 2 * r2 + 1))

    # Halo de protección alrededor de bordes fuertes del sujeto (números del dorsal, gafas, chaleco, rostros)
    strong_subject_u8 = (norm_o >= 0.16).astype(np.uint8) * 255
    strong_shield_ghost = cv2.dilate(strong_subject_u8, ker_2px, iterations=1) > 0
    strong_core_strict = norm_o >= 0.185

    rgb_s1_u8_base = np.array(step1_image.convert("RGB"), dtype=np.uint8)
    face_shield = (_detect_face_shield_mask(rgb_s1_u8_base) > 0) if protect_faces else np.zeros((h, w), dtype=bool)
    has_face_shield = bool(np.any(face_shield))
    if has_face_shield:
        # En rostros humanos (fuera del dominio Places365 de big-lama) bloquear parches anchos/confeti
        strong_shield_ghost = strong_shield_ghost | face_shield
        strong_core_strict = strong_core_strict | face_shield

    # 1. Régimen de Trazos Finos Universales (cualquier color W: blanco, negro o coloreado) donde quede rastro
    if retouch_thin_text and np.any(text_u8):
        rgb_s1 = rgb_s1_u8_base.astype(np.float32) / 255.0
        k_loc = 2 * max(3, int(round(3 * sf))) + 1
        local_med = cv2.GaussianBlur(rgb_s1, (k_loc, k_loc), sigmaX=1.8 * sf)
        high_freq_dev = np.max(np.abs(rgb_s1 - local_med), axis=2)

        s1_lum = 0.299 * rgb_s1[:, :, 0] + 0.587 * rgb_s1[:, :, 1] + 0.114 * rgb_s1[:, :, 2]
        visible_text_remnant = (
            (text_u8 > 0)
            & ((norm_o > 0.014) | (high_freq_dev > 0.016))
            & (~(strong_core_strict & (s1_lum < 0.28) & (high_freq_dev < 0.04)))
        )

        text_seed_u8 = (visible_text_remnant.astype(np.uint8)) * 255
        if np.any(text_seed_u8):
            text_dil_u8 = cv2.dilate(text_seed_u8, ker_1px, iterations=1)
            # Sobre CUALQUIER fondo de alta saturación cromática (polera azul, roja, verde, amarilla),
            # el submuestreo JPG 4:2:0 extiende el halo cromático 2 px: expandir 1 px extra solo allí
            s1_chroma = np.max(rgb_s1, axis=2) - np.min(rgb_s1, axis=2)
            chroma_text_seed = ((visible_text_remnant & (s1_chroma > 0.40)).astype(np.uint8)) * 255
            if np.any(chroma_text_seed):
                text_dil_u8 = np.maximum(text_dil_u8, cv2.dilate(chroma_text_seed, ker_2px, iterations=1))
            text_dil_u8[(norm_o >= 0.18) & (text_u8 == 0)] = 0
            if has_face_shield:
                # Sobre rostros humanos nunca expandir dilatación fuera del trazo fino exacto ni tocar ojos/boca
                text_dil_u8[face_shield & ((text_u8 == 0) | (norm_o >= 0.10))] = 0
            final_mask_u8 = np.maximum(final_mask_u8, text_dil_u8)

    # 2. Régimen de Contornos Residuales (Similitud de Coseno Coherente) + Régimen Opaco (alpha >= 0.85)
    if retouch_logo_ghosts and np.any(dark_u8):
        cos_thr = float(np.clip(cosine_threshold, 0.50, 0.95))

        ghost_cond = (
            (dark_u8 > 0)
            & (norm_w > 0.022)
            & (model.alpha_map > 0.06)
            & (cos_sim > cos_thr)
            & (norm_o > 0.018)
            & (norm_o < 0.16)
            & (~strong_shield_ghost)
        )
        ghost_u8 = (ghost_cond.astype(np.uint8)) * 255

        min_ghost_area = max(12, int(round(12 * sf)))
        if np.any(ghost_u8):
            num_l, labels, stats, _ = cv2.connectedComponentsWithStats(ghost_u8, connectivity=8)
            if num_l > 1:
                keep = np.zeros(num_l, dtype=bool)
                for lbl in range(1, num_l):
                    if int(stats[lbl, cv2.CC_STAT_AREA]) >= min_ghost_area:
                        keep[lbl] = True
                ghost_u8 = np.where(keep[labels], 255, 0).astype(np.uint8)

        if np.any(ghost_u8):
            rad = max(1, int(round(np.clip(brush_radius_px, 1, 3) * sf)))
            ker_brush = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rad + 1, 2 * rad + 1))
            ghost_u8 = cv2.dilate(ghost_u8, ker_brush, iterations=1)

            wm_edge_footprint = ((norm_w > 0.018) & ((model.alpha_map > 0.03) | (dark_u8 > 0))).astype(
                np.uint8
            ) * 255
            max_allowed_zone = cv2.dilate(wm_edge_footprint, ker_2px, iterations=1)
            ghost_u8 = cv2.bitwise_and(ghost_u8, max_allowed_zone)
            ghost_u8[norm_o >= 0.175] = 0

            final_mask_u8 = np.maximum(final_mask_u8, ghost_u8)

        # Régimen Opaco Universal + Detector de Confeti Cromático 4:2:0 (`YCrCb`) + Protección de Bordes Quemados
        rgb_s1_u8 = np.array(step1_image.convert("RGB"), dtype=np.uint8)
        rgb_s1_logo = rgb_s1_u8.astype(np.float32)
        w_chroma_logo = (np.max(model.w_map, axis=2) - np.min(model.w_map, axis=2)) / 255.0
        s1_chroma_logo = (np.max(rgb_s1_logo, axis=2) - np.min(rgb_s1_logo, axis=2)) / 255.0
        color_dist_to_w = np.mean(np.abs(rgb_s1_logo - model.w_map), axis=2) / 255.0
        surviving_dense_core = (
            (dark_u8 > 0)
            & (model.alpha_map >= 0.68)
            & (w_chroma_logo >= 0.45)
            & (s1_chroma_logo >= 0.36)
            & (color_dist_to_w < 0.18)
            & (norm_o > 0.016)
            & (~strong_core_strict)
        )

        # Detector de anomalía cromática YCrCb frente al anillo limpio exterior (captura "confeti" naranja/verde
        # en marcas saturadas con alpha 0.32-0.85 donde RGB2GRAY cancelaba gradientes alternantes)
        colored_wm = ((dark_u8 > 0) | (text_u8 > 0)) & (w_chroma_logo >= 0.26) & (model.alpha_map >= 0.32)
        confetti_u8 = np.zeros((h, w), dtype=np.uint8)
        if np.any(colored_wm):
            ycrcb_s1 = cv2.cvtColor(rgb_s1_u8, cv2.COLOR_RGB2YCrCb).astype(np.float32)
            cr_s1 = ycrcb_s1[:, :, 1]
            cb_s1 = ycrcb_s1[:, :, 2]

            clean_out_w = (model.optimized_mask == 0).astype(np.float32)
            den_c = cv2.GaussianBlur(clean_out_w, (0, 0), sigmaX=8.0 * sf)
            den_c_wide = cv2.GaussianBlur(clean_out_w, (0, 0), sigmaX=20.0 * sf)
            use_local_c = den_c > 0.04

            def _interp_clean_2d(arr2d: np.ndarray) -> np.ndarray:
                num_l = cv2.GaussianBlur(arr2d * clean_out_w, (0, 0), sigmaX=8.0 * sf)
                num_w = cv2.GaussianBlur(arr2d * clean_out_w, (0, 0), sigmaX=20.0 * sf)
                return np.where(
                    use_local_c,
                    num_l / np.maximum(den_c, 1e-4),
                    num_w / np.maximum(den_c_wide, 1e-4),
                )

            cr_bg = _interp_clean_2d(cr_s1)
            cb_bg = _interp_clean_2d(cb_s1)
            chr_dev = np.hypot(cr_s1 - cr_bg, cb_s1 - cb_bg)
            chr_disp_bg = _interp_clean_2d(chr_dev)

            cr_hf = cr_s1 - cv2.GaussianBlur(cr_s1, (0, 0), sigmaX=1.8 * sf)
            cb_hf = cb_s1 - cv2.GaussianBlur(cb_s1, (0, 0), sigmaX=1.8 * sf)
            chr_hf = np.hypot(cr_hf, cb_hf)
            chr_hf_bg = _interp_clean_2d(chr_hf)

            confetti_cond = (
                colored_wm
                & (~strong_shield_ghost)
                & (
                    (
                        (chr_dev > np.maximum(11.5, 2.7 * chr_disp_bg + 4.5))
                        & (chr_hf > np.maximum(3.8, 1.45 * chr_hf_bg + 1.2))
                    )
                    | (chr_hf > np.maximum(7.5, 2.4 * chr_hf_bg + 2.8))
                )
            )
            confetti_raw_u8 = (confetti_cond.astype(np.uint8)) * 255
            if np.any(confetti_raw_u8):
                min_cf_area = max(4, int(round(4 * sf)))
                num_cf, lbl_cf, st_cf, _ = cv2.connectedComponentsWithStats(confetti_raw_u8, connectivity=8)
                if num_cf > 1:
                    keep_cf = np.zeros(num_cf, dtype=bool)
                    for c_i in range(1, num_cf):
                        if int(st_cf[c_i, cv2.CC_STAT_AREA]) >= min_cf_area:
                            keep_cf[c_i] = True
                    confetti_raw_u8 = np.where(keep_cf[lbl_cf], 255, 0).astype(np.uint8)
                if np.any(confetti_raw_u8):
                    allowed_col = cv2.dilate((colored_wm.astype(np.uint8)) * 255, ker_2px, iterations=1)
                    confetti_u8 = cv2.bitwise_and(
                        cv2.dilate(confetti_raw_u8, ker_1px, iterations=1),
                        allowed_col,
                    )
                    confetti_u8[norm_o >= 0.175] = 0

        # Protección de bordes rozando saturación extrema (evita que LaMa lea píxeles aplastados a 0 o 255)
        c_min_env, c_max_env = _compute_local_clean_envelope(rgb_s1_u8, model.optimized_mask, sf)
        burned_core = (
            (dark_u8 > 0)
            & (model.alpha_map >= 0.56)
            & (~strong_core_strict)
            & (
                ((np.min(rgb_s1_logo, axis=2) <= 3.0) & (np.min(c_min_env, axis=2) >= 15.0))
                | ((np.max(rgb_s1_logo, axis=2) >= 252.0) & (np.max(c_max_env, axis=2) <= 240.0))
            )
        )
        burned_u8 = (burned_core.astype(np.uint8)) * 255

        strict_opaque_u8 = (((dark_u8 > 0) & (model.alpha_map >= 0.84)).astype(np.uint8)) * 255
        dense_rim_u8 = (surviving_dense_core.astype(np.uint8)) * 255
        for op_u8, ker_op, min_a_base in (
            (strict_opaque_u8, ker_2px, 6),
            (dense_rim_u8, ker_1px, 6),
            (burned_u8, ker_1px, 4),
        ):
            if np.any(op_u8):
                min_op_area = max(min_a_base, int(round(min_a_base * sf)))
                num_op, lbl_op, st_op, _ = cv2.connectedComponentsWithStats(op_u8, connectivity=8)
                if num_op > 1:
                    keep_op = np.zeros(num_op, dtype=bool)
                    for l_idx in range(1, num_op):
                        if int(st_op[l_idx, cv2.CC_STAT_AREA]) >= min_op_area:
                            keep_op[l_idx] = True
                    op_u8 = np.where(keep_op[lbl_op], 255, 0).astype(np.uint8)
                if np.any(op_u8):
                    final_mask_u8 = np.maximum(final_mask_u8, cv2.dilate(op_u8, ker_op, iterations=1))

        if np.any(confetti_u8):
            final_mask_u8 = np.maximum(final_mask_u8, confetti_u8)

    if has_face_shield:
        # Garantía final de escudo facial: jamás dejar parches de logo sobre facciones humanas
        final_mask_u8[face_shield & (text_u8 == 0)] = 0

    return final_mask_u8


def render_step2_brush_overlay(
    step1_image: Image.Image,
    brush_mask_u8: np.ndarray,
) -> Image.Image:
    """
    Pinta en rojo semitransparente sobre la foto del Paso 1 las zonas exactas a retocar
    y estampa una etiqueta superior con el porcentaje de área cubierta (y alerta visual si supera 8%).
    """
    base_u8 = np.array(step1_image.convert("RGB"), dtype=np.uint8)
    cov_pct = (float(np.count_nonzero(brush_mask_u8)) / max(1, brush_mask_u8.size)) * 100.0

    out = base_u8.astype(np.float32)
    if np.any(brush_mask_u8):
        active = brush_mask_u8 > 0
        red_fill = np.array([255.0, 38.0, 56.0], dtype=np.float32)
        out[active] = 0.50 * out[active] + 0.50 * red_fill

        ker3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        border = (cv2.morphologyEx(brush_mask_u8, cv2.MORPH_GRADIENT, ker3) > 0) & active
        red_edge = np.array([255.0, 15.0, 35.0], dtype=np.float32)
        out[border] = 0.18 * out[border] + 0.82 * red_edge

    pil_out = Image.fromarray(np.clip(np.round(out), 0, 255).astype(np.uint8), mode="RGB")
    draw = ImageDraw.Draw(pil_out)
    w_img, h_img = pil_out.size

    if cov_pct > 8.0:
        badge_bg = (185, 28, 28)
        badge_border = (252, 165, 165)
        label = f"ALERTA (>8%): Area a retocar = {cov_pct:.1f}% (Sensibilidad muy alta)"
        draw.rectangle([0, 0, w_img - 1, h_img - 1], outline=(239, 68, 68), width=4)
    else:
        badge_bg = (15, 23, 42)
        badge_border = (71, 85, 105)
        label = f"Area a retocar: {cov_pct:.2f}% de la imagen"

    box_w = min(w_img - 12, max(230, len(label) * 6 + 20))
    draw.rectangle([6, 6, 6 + box_w, 30], fill=badge_bg, outline=badge_border, width=1)
    draw.text((14, 12), label, fill=(248, 250, 252))
    return pil_out


def apply_step2_surgical_retouch(
    step1_image: Image.Image,
    model: WatermarkModel,
    dark_u8: np.ndarray,
    text_u8: np.ndarray,
    retouch_threshold: float = 0.80,
    retouch_dilate_px: int = 1,
    include_thin_text: bool = True,
    retouch_logo_ghosts: bool = True,
    precomputed_maps: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
    protect_faces: bool = True,
    use_lama_refinement: bool = True,
) -> Tuple[Image.Image, Image.Image, float, bool]:
    """
    Paso 2: Retoque Automático controlado con Big-LaMa (escala adaptativa + Feature Refinement oficial)
    sobre el resultado del Paso 1.
      - Si la máscara residual resulta vacía, NO ejecuta LaMa y devuelve la imagen del Paso 1 intacta.
      - Garantiza `outside_mask_max_diff == 0`.
    """
    rgb_s1 = step1_image.convert("RGB")
    brush_mask_u8 = build_auto_brush_retouch_mask(
        rgb_s1,
        model=model,
        dark_u8=dark_u8,
        text_u8=text_u8,
        cosine_threshold=float(retouch_threshold),
        brush_radius_px=int(retouch_dilate_px),
        retouch_thin_text=bool(include_thin_text),
        retouch_logo_ghosts=bool(retouch_logo_ghosts),
        precomputed_maps=precomputed_maps,
        protect_faces=bool(protect_faces),
    )
    red_overlay_pil = render_step2_brush_overlay(rgb_s1, brush_mask_u8)
    cov_pct = (float(np.count_nonzero(brush_mask_u8)) / max(1, brush_mask_u8.size)) * 100.0

    if not np.any(brush_mask_u8):
        return rgb_s1.copy(), red_overlay_pil, 0.0, False

    final_pil = LamaEngine.instance().predict_roi_upscaled(
        rgb_s1,
        brush_mask_u8,
        use_refinement=bool(use_lama_refinement),
    )
    return final_pil, red_overlay_pil, cov_pct, True
