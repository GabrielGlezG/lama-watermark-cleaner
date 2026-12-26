from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from simple_lama_inpainting import SimpleLama

BASE_DIR = Path(__file__).resolve().parent
INPUT_DIR = BASE_DIR / "input"
MASKS_DIR = BASE_DIR / "masks"
MODELS_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "output"

SUPPORTED_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
SUPPORTED_VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"}


def extract_roi_boxes(
    mask_uint8: np.ndarray,
    merge_radius_px: int = 44,
    context_pad_px: int = 64,
) -> list[tuple[int, int, int, int]]:
    """
    Agrupa componentes cercanas de `mask_uint8` en cajas ROI `(x0, y0, x1, y1)` con margen
    limpio de contexto (`context_pad_px`) y fusiona cajas superpuestas para no inferir dos veces.
    """
    h, w = mask_uint8.shape[:2]
    active = (mask_uint8 > 127).astype(np.uint8) * 255
    if not np.any(active):
        return []

    r = max(8, int(merge_radius_px))
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    merged = cv2.dilate(active, ker, iterations=1)
    num_l, _, stats, _ = cv2.connectedComponentsWithStats(merged, connectivity=8)

    boxes: list[list[int]] = []
    pad = max(24, int(context_pad_px))
    for lbl in range(1, num_l):
        bx = int(stats[lbl, cv2.CC_STAT_LEFT])
        by = int(stats[lbl, cv2.CC_STAT_TOP])
        bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        # Recuperar límites reales sin el radio de fusión + margen de contexto limpio
        sub = active[by : by + bh, bx : bx + bw]
        ys, xs = np.nonzero(sub)
        if len(ys) == 0:
            continue
        x0 = max(0, bx + int(xs.min()) - pad)
        y0 = max(0, by + int(ys.min()) - pad)
        x1 = min(w, bx + int(xs.max()) + 1 + pad)
        y1 = min(h, by + int(ys.max()) + 1 + pad)
        boxes.append([x0, y0, x1, y1])

    # Fusionar cajas cuyo área combinada ahorre cómputo o que se solapen
    changed = True
    while changed and len(boxes) > 1:
        changed = False
        out_b: list[list[int]] = []
        used = [False] * len(boxes)
        for i in range(len(boxes)):
            if used[i]:
                continue
            ax0, ay0, ax1, ay1 = boxes[i]
            for j in range(i + 1, len(boxes)):
                if used[j]:
                    continue
                bx0, by0, bx1, by1 = boxes[j]
                if not (ax1 < bx0 or bx1 < ax0 or ay1 < by0 or by1 < ay0):
                    ax0, ay0 = min(ax0, bx0), min(ay0, by0)
                    ax1, ay1 = max(ax1, bx1), max(ay1, by1)
                    used[j] = True
                    changed = True
            out_b.append([ax0, ay0, ax1, ay1])
        boxes = out_b

    return [(b[0], b[1], b[2], b[3]) for b in boxes]


def ensure_directories() -> None:
    """Garantiza que existan las carpetas base del proyecto."""
    for folder in (INPUT_DIR, MASKS_DIR, MODELS_DIR, OUTPUT_DIR):
        folder.mkdir(parents=True, exist_ok=True)


def get_compute_device() -> torch.device:
    """Detecta automáticamente GPU CUDA; si no está disponible, usa CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def get_device_description() -> str:
    """Devuelve una descripción legible del dispositivo de cómputo."""
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        return f"GPU CUDA ({gpu_name})"
    return "CPU (CUDA no disponible)"


def _pad_tensor_to_modulo(t: torch.Tensor, modulo: int = 8) -> torch.Tensor:
    """Padding por reflexión a múltiplo de 8 idéntico a `pad_tensor_to_modulo` de `advimman/lama`."""
    _, _, h, w = t.shape
    pad_h = (modulo - h % modulo) % modulo
    pad_w = (modulo - w % modulo) % modulo
    if pad_h == 0 and pad_w == 0:
        return t
    # mode="reflect" requiere pad < dim; usar replicate en bordes diminutos
    mode = "reflect" if (pad_h < h and pad_w < w) else "replicate"
    return F.pad(t, (0, pad_w, 0, pad_h), mode=mode)


def _gaussian_blur_5x5_torch(x: torch.Tensor) -> torch.Tensor:
    """Desenfoque gaussiano 5x5 (sigma=1.0) separable en PyTorch puro (reemplaza kornia de advimman/lama)."""
    coords = torch.arange(5, dtype=x.dtype, device=x.device) - 2.0
    g1d = torch.exp(-(coords ** 2) / 2.0)
    g1d = g1d / g1d.sum()
    c = x.shape[1]
    gh = g1d.view(1, 1, 1, 5).expand(c, 1, 1, 5)
    gv = g1d.view(1, 1, 5, 1).expand(c, 1, 5, 1)
    h_out = F.conv2d(F.pad(x, (2, 2, 0, 0), mode="reflect"), gh, groups=c)
    return F.conv2d(F.pad(h_out, (0, 0, 2, 2), mode="reflect"), gv, groups=c)


def _pyrdown_image_torch(im: torch.Tensor, downsize: tuple[int, int] | None = None) -> torch.Tensor:
    if downsize is None:
        downsize = (max(16, im.shape[2] // 2), max(16, im.shape[3] // 2))
    blurred = _gaussian_blur_5x5_torch(im)
    return F.interpolate(blurred, size=downsize, mode="bilinear", align_corners=False)


def _pyrdown_mask_torch(
    mask: torch.Tensor,
    downsize: tuple[int, int] | None = None,
    blur_mask: bool = True,
    round_up: bool = True,
) -> torch.Tensor:
    if downsize is None:
        downsize = (max(16, mask.shape[2] // 2), max(16, mask.shape[3] // 2))
    m = _gaussian_blur_5x5_torch(mask) if blur_mask else mask
    m = F.interpolate(m, size=downsize, mode="bilinear", align_corners=False)
    if round_up:
        return (m >= 1e-4).to(mask.dtype)
    return (m >= 1.0 - 1e-4).to(mask.dtype)


def _erode_mask_torch(mask: torch.Tensor, ksize: int = 7) -> torch.Tensor:
    k = max(3, int(ksize) | 1)
    pad = k // 2
    eroded = -F.max_pool2d(-mask, kernel_size=k, stride=1, padding=pad)
    return (eroded >= 1.0 - 1e-4).to(mask.dtype)


class LamaEngine:
    """
    Singleton thread-safe que mantiene Big-LaMa cargado en memoria y expone:
      - Inferencia rápida directa en tensor GPU (`pad_tensor_to_modulo` por reflexión).
      - Refinamiento Multi-Escala de Características (`refine=True` oficial de `advimman/lama`
        optimizando `(z1, z2)` mediante Adam sobre los bloques `FFCResnetBlock` del TorchScript).
      - Selección adaptativa por grosor de máscara (`2x` para trazos finos `<= 3.5 px`, `1x` nativo
        + refinamiento para parches medianos/anchos).
    """

    _instance: "LamaEngine | None" = None
    _init_lock = threading.Lock()

    def __init__(self) -> None:
        self.device = get_compute_device()
        self._infer_lock = threading.Lock()
        self._model: SimpleLama | None = None
        self._ffc_modules: dict | None = None

    @classmethod
    def instance(cls) -> "LamaEngine":
        if cls._instance is None:
            with cls._init_lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    def _init_ffc_split(self) -> None:
        """Detecta la secuencia interna 0..35 de `big-lama.pt` para habilitar Feature Refinement oficial."""
        self._ffc_modules = None
        if self._model is None:
            return
        try:
            gm = self._model.model.model.generator.model
            mods = dict(gm._modules)
            if all(str(k) in mods for k in range(36)):
                if getattr(mods["5"], "original_name", "") == "FFCResnetBlock":
                    self._ffc_modules = mods
        except Exception:
            self._ffc_modules = None

    def supports_feature_refinement(self) -> bool:
        self.get_model()
        return self._ffc_modules is not None

    def get_model(self) -> SimpleLama:
        if self._model is None:
            with self._infer_lock:
                if self._model is None:
                    print(f"[LaMa] Cargando modelo SimpleLama en {get_device_description()}...")
                    self._model = SimpleLama(device=self.device)
                    self._init_ffc_split()
                    ref_tag = "con Feature Refinement FFC nativo" if self._ffc_modules else "modo estándar"
                    print(f"[LaMa] Modelo cargado y listo en memoria ({ref_tag}).")
        return self._model

    def _forward_front(self, x_4ch: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        assert self._ffc_modules is not None
        gm = self._ffc_modules
        t = gm["2"](gm["1"](gm["0"](x_4ch)))
        z1, z2 = gm["4"](gm["3"](t))
        return z1, z2

    def _forward_rear(self, z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
        assert self._ffc_modules is not None
        gm = self._ffc_modules
        a, b = z1, z2
        for k in range(5, 23):
            a, b = gm[str(k)](a, b)
        y = gm["24"](gm["23"](a, b))
        y = gm["27"](gm["26"](gm["25"](y)))
        y = gm["26"].forward1(gm["28"](y))
        y = gm["26"].forward2(gm["31"](gm["30"](y)))
        return gm["35"](gm["34"](gm["33"](y)))

    def _infer_tensor_fast(self, crop_rgb_u8: np.ndarray, crop_mask_u8: np.ndarray) -> np.ndarray:
        """Pasada directa en tensor GPU `float32` con padding reflectivo `modulo=8` (sin ida y vuelta PIL)."""
        ch, cw = crop_mask_u8.shape[:2]
        model = self.get_model()
        if self._ffc_modules is None:
            res_pil = model(Image.fromarray(crop_rgb_u8, mode="RGB"), Image.fromarray(crop_mask_u8, mode="L"))
            if res_pil.size != (cw, ch):
                res_pil = res_pil.crop((0, 0, cw, ch))
            return np.array(res_pil.convert("RGB"), dtype=np.uint8)

        img_t = (
            torch.from_numpy(crop_rgb_u8.astype(np.float32) / 255.0)
            .permute(2, 0, 1)
            .unsqueeze(0)
            .to(self.device)
        )
        mask_t = (
            torch.from_numpy((crop_mask_u8 > 127).astype(np.float32))
            .unsqueeze(0)
            .unsqueeze(0)
            .to(self.device)
        )
        img_p = _pad_tensor_to_modulo(img_t, 8)
        mask_p = _pad_tensor_to_modulo(mask_t, 8)
        mask_p = (mask_p > 0.5).float()

        with torch.inference_mode():
            x_in = torch.cat([img_p * (1.0 - mask_p), mask_p], dim=1)
            z1, z2 = self._forward_front(x_in)
            pred = self._forward_rear(z1, z2)
            out = pred[0, :, :ch, :cw].permute(1, 2, 0).clamp(0.0, 1.0).cpu().numpy()
        return np.clip(np.round(out * 255.0), 0, 255).astype(np.uint8)

    def _refine_predict_roi(
        self,
        crop_rgb_u8: np.ndarray,
        crop_mask_u8: np.ndarray,
        n_iters: int = 10,
        lr: float = 0.002,
        px_budget: int = 1_800_000,
    ) -> np.ndarray:
        """
        Port fiel del algoritmo oficial `refine_predict` de `advimman/lama` (`saicinpainting/evaluation/refinement.py`):
          - Optimiza los tensores latentes `(z1, z2)` de la entrada a los bloques `FFCResnetBlock`
            minimizando el error L1 en píxeles conocidos (`mask == 0`) y, cuando el ROI es suficientemente
            amplio (`min(H, W) >= 240`), la consistencia multi-escala frente a la predicción a media escala.
        """
        if self._ffc_modules is None:
            return self._infer_tensor_fast(crop_rgb_u8, crop_mask_u8)

        ch, cw = crop_mask_u8.shape[:2]
        work_rgb = crop_rgb_u8
        work_mask = crop_mask_u8
        resized_for_budget = False
        if ch * cw > px_budget:
            ratio = float(np.sqrt(px_budget / float(ch * cw)))
            nw, nh = max(32, int(round(cw * ratio))), max(32, int(round(ch * ratio)))
            work_rgb = cv2.resize(crop_rgb_u8, (nw, nh), interpolation=cv2.INTER_AREA)
            work_mask = cv2.resize(crop_mask_u8, (nw, nh), interpolation=cv2.INTER_NEAREST)
            resized_for_budget = True

        wh, ww = work_mask.shape[:2]
        img_t = (
            torch.from_numpy(work_rgb.astype(np.float32) / 255.0)
            .permute(2, 0, 1)
            .unsqueeze(0)
            .to(self.device)
        )
        mask_t = (
            torch.from_numpy((work_mask > 127).astype(np.float32))
            .unsqueeze(0)
            .unsqueeze(0)
            .to(self.device)
        )

        # Escala gruesa de referencia (solo si el ROI tiene tamaño suficiente para pirámide 2x)
        ref_low: torch.Tensor | None = None
        if min(wh, ww) >= 240:
            low_sz = (max(32, wh // 2), max(32, ww // 2))
            img_low = _pyrdown_image_torch(img_t, downsize=low_sz)
            mask_low = _pyrdown_mask_torch(mask_t, downsize=low_sz, blur_mask=True, round_up=True)
            img_low_p = _pad_tensor_to_modulo(img_low, 8)
            mask_low_p = (_pad_tensor_to_modulo(mask_low, 8) > 0.5).float()
            with torch.no_grad():
                x_low = torch.cat([img_low_p * (1.0 - mask_low_p), mask_low_p], dim=1)
                lz1, lz2 = self._forward_front(x_low)
                pred_low = self._forward_rear(lz1, lz2)
                comp_low = mask_low_p * pred_low + (1.0 - mask_low_p) * img_low_p
                ref_low = comp_low[:, :, : low_sz[0], : low_sz[1]].detach()

        img_p = _pad_tensor_to_modulo(img_t, 8)
        mask_p = (_pad_tensor_to_modulo(mask_t, 8) > 0.5).float()
        known_mask_3 = (mask_p < 0.5).expand(-1, 3, -1, -1)

        with torch.no_grad():
            x_in = torch.cat([img_p * (1.0 - mask_p), mask_p], dim=1)
            z1_0, z2_0 = self._forward_front(x_in)

        z1 = z1_0.detach().clone().requires_grad_(True)
        z2 = z2_0.detach().clone().requires_grad_(True)
        opt = torch.optim.Adam([z1, z2], lr=float(lr))

        mask_down_eroded_3: torch.Tensor | None = None
        if ref_low is not None:
            low_sz = (ref_low.shape[2], ref_low.shape[3])
            m_down = _pyrdown_mask_torch(mask_t, downsize=low_sz, blur_mask=False, round_up=False)
            ek = min(11, max(3, int(round(min(low_sz) * 0.04)) | 1))
            m_er = _erode_mask_torch(m_down, ksize=ek)
            if bool((m_er > 0.5).any()):
                mask_down_eroded_3 = (m_er > 0.5).expand(-1, 3, -1, -1)
            elif bool((m_down > 0.5).any()):
                mask_down_eroded_3 = (m_down > 0.5).expand(-1, 3, -1, -1)

        steps = max(2, int(n_iters))
        pred_final: torch.Tensor | None = None
        for step_i in range(steps):
            opt.zero_grad(set_to_none=True)
            pred = self._forward_rear(z1, z2)
            loss = torch.mean(torch.abs(pred[known_mask_3] - img_p[known_mask_3]))
            if ref_low is not None and mask_down_eroded_3 is not None:
                pred_down = _pyrdown_image_torch(
                    pred[:, :, :wh, :ww], downsize=(ref_low.shape[2], ref_low.shape[3])
                )
                loss = loss + torch.mean(torch.abs(pred_down[mask_down_eroded_3] - ref_low[mask_down_eroded_3]))
            if step_i < steps - 1:
                loss.backward()
                opt.step()
            else:
                pred_final = pred.detach()

        assert pred_final is not None
        out = pred_final[0, :, :wh, :ww].permute(1, 2, 0).clamp(0.0, 1.0).cpu().numpy()
        out_u8 = np.clip(np.round(out * 255.0), 0, 255).astype(np.uint8)
        if resized_for_budget:
            out_u8 = cv2.resize(out_u8, (cw, ch), interpolation=cv2.INTER_CUBIC)
        return out_u8

    def predict(
        self,
        image: Image.Image,
        binary_mask: np.ndarray,
        use_refinement: bool = False,
        refine_iters: int = 10,
    ) -> Image.Image:
        """
        Ejecuta inpainting con LaMa respetando exactamente la resolución original
        y manteniendo intactos bit a bit los píxeles fuera de la máscara.
        """
        rgb_image = image.convert("RGB")
        mask_uint8 = np.where(binary_mask > 127, 255, 0).astype(np.uint8)
        if not np.any(mask_uint8):
            return rgb_image.copy()

        orig_arr = np.array(rgb_image, dtype=np.uint8)
        with self._infer_lock:
            if use_refinement and self.supports_feature_refinement() and self.device.type == "cuda":
                res_arr = self._refine_predict_roi(orig_arr, mask_uint8, n_iters=refine_iters)
            else:
                res_arr = self._infer_tensor_fast(orig_arr, mask_uint8)

        final_arr = np.where(mask_uint8[..., None] > 0, res_arr, orig_arr)
        return Image.fromarray(final_arr, mode="RGB")

    def predict_roi_upscaled(
        self,
        image: Image.Image,
        binary_mask: np.ndarray,
        upscale_below_px: int = 1080,
        use_refinement: bool = True,
        refine_iters: int = 10,
    ) -> Image.Image:
        """
        Ejecuta Big-LaMa por regiones de interés (ROI) con selección adaptativa basada en la
        arquitectura oficial `advimman/lama` (`stride=8` FFC + Feature Refinement `refine=True`):
          - ROIs de trazos finos (`dt_max <= 3.5 px` en fotos `< upscale_below_px`): reescala `2x`
            para evitar que líneas de 1–3 px colapsen en el cuello de botella stride-8.
          - ROIs con parches medianos/anchos (`dt_max > 3.5 px` o fotos >= 1080p): infiere a `1x`
            nativo (sin desenfoque bicúbico artificial) y aplica `Feature Refinement` oficial
            cuando `use_refinement=True` en GPU CUDA.
          - Garantiza estrictamente `outside_mask_max_diff == 0`.
        """
        rgb_image = image.convert("RGB")
        orig_w, orig_h = rgb_image.size
        mask_uint8 = np.where(binary_mask > 127, 255, 0).astype(np.uint8)
        if not np.any(mask_uint8):
            return rgb_image.copy()

        orig_arr = np.array(rgb_image, dtype=np.uint8)
        out_arr = orig_arr.copy()

        sc_pad = max(64, int(round(64 * min(orig_w, orig_h) / 540.0)))
        sc_merge = max(44, int(round(44 * min(orig_w, orig_h) / 540.0)))
        boxes = extract_roi_boxes(mask_uint8, merge_radius_px=sc_merge, context_pad_px=sc_pad)

        self.get_model()
        ker_2x_guard = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        allow_2x = min(orig_w, orig_h) < int(upscale_below_px)
        can_refine = bool(use_refinement) and self.supports_feature_refinement() and self.device.type == "cuda"

        for (x0, y0, x1, y1) in boxes:
            crop_rgb = orig_arr[y0:y1, x0:x1]
            crop_mask = mask_uint8[y0:y1, x0:x1]
            if not np.any(crop_mask):
                continue

            ch, cw = crop_mask.shape[:2]
            dt_max = float(cv2.distanceTransform((crop_mask > 0).astype(np.uint8), cv2.DIST_L2, 5).max())
            # Solo reescalar 2x cuando el trazo es fino (<= 3.5 px de semiancho) para no duplicar huecos anchos
            use_2x = allow_2x and (dt_max <= 3.5) and (max(cw, ch) <= 1280)

            with self._infer_lock:
                if use_2x:
                    up_w, up_h = cw * 2, ch * 2
                    up_rgb = cv2.resize(crop_rgb, (up_w, up_h), interpolation=cv2.INTER_CUBIC)
                    up_mask = cv2.resize(crop_mask, (up_w, up_h), interpolation=cv2.INTER_NEAREST)
                    up_mask = cv2.dilate(up_mask, ker_2x_guard, iterations=1)
                    res_up = self._infer_tensor_fast(up_rgb, up_mask)
                    res_crop = cv2.resize(res_up, (cw, ch), interpolation=cv2.INTER_AREA)
                elif can_refine and dt_max >= 3.2:
                    res_crop = self._refine_predict_roi(
                        crop_rgb, crop_mask, n_iters=refine_iters
                    )
                else:
                    res_crop = self._infer_tensor_fast(crop_rgb, crop_mask)

            active_roi = crop_mask > 0
            out_arr[y0:y1, x0:x1][active_roi] = res_crop[active_roi]

        return Image.fromarray(out_arr, mode="RGB")


def load_image_exif_safe(source: str | Path | Image.Image) -> Image.Image:
    """
    Abre una imagen aplicando siempre ImageOps.exif_transpose() para evitar
    rotaciones incorrectas por metadatos EXIF y la convierte a RGB.
    """
    if isinstance(source, (str, Path)):
        with Image.open(source) as img:
            transposed = ImageOps.exif_transpose(img)
            return transposed.convert("RGB")
    elif isinstance(source, Image.Image):
        transposed = ImageOps.exif_transpose(source)
        return transposed.convert("RGB")
    else:
        raise TypeError(f"Tipo de imagen no soportado: {type(source)}")


def load_mask_file(mask_path: str | Path) -> np.ndarray:
    """Carga una plantilla de máscara desde disco como matriz binaria uint8 (0 o 255)."""
    with Image.open(mask_path) as img:
        transposed = ImageOps.exif_transpose(img)
        gray = transposed.convert("L")
        arr = np.array(gray, dtype=np.uint8)
    return np.where(arr > 127, 255, 0).astype(np.uint8)


def save_mask_file(mask: np.ndarray, mask_path: str | Path) -> Path:
    """Guarda una máscara binaria (0 y 255) en formato PNG sin pérdida."""
    target = Path(mask_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    binary = np.where(mask > 127, 255, 0).astype(np.uint8)
    Image.fromarray(binary, mode="L").save(target, format="PNG")
    return target


def resize_mask_nearest(mask: np.ndarray, target_width: int, target_height: int) -> np.ndarray:
    """Redimensiona una máscara binaria al tamaño exacto de la foto con interpolación NEAREST."""
    h, w = mask.shape[:2]
    if (w, h) == (target_width, target_height):
        return np.where(mask > 127, 255, 0).astype(np.uint8)
    resized = cv2.resize(mask, (target_width, target_height), interpolation=cv2.INTER_NEAREST)
    return np.where(resized > 127, 255, 0).astype(np.uint8)


def dilate_mask(mask: np.ndarray, dilate_px: int) -> np.ndarray:
    """Expande radialmente la máscara binaria entre 0 y 15 píxeles."""
    binary = np.where(mask > 127, 255, 0).astype(np.uint8)
    radius = int(max(0, min(15, dilate_px)))
    if radius == 0 or not np.any(binary):
        return binary
    kernel_size = 2 * radius + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    dilated = cv2.dilate(binary, kernel, iterations=1)
    return np.where(dilated > 127, 255, 0).astype(np.uint8)


def extract_mask_from_editor(
    editor_value: dict | None,
    target_size: Tuple[int, int] | None = None,
) -> np.ndarray | None:
    """
    Extrae la máscara binaria (uint8, 0/255) pintada por el usuario en gr.ImageEditor.
    Si target_size=(ancho, alto) difiere del lienzo del editor, redimensiona con NEAREST.
    """
    if not editor_value or not isinstance(editor_value, dict):
        return None

    layers = editor_value.get("layers") or []
    bg = editor_value.get("background")
    composite = editor_value.get("composite")

    mask_accum: np.ndarray | None = None

    for layer in layers:
        if layer is None:
            continue
        if isinstance(layer, Image.Image):
            rgba = layer.convert("RGBA")
            arr = np.array(rgba, dtype=np.uint8)
        elif isinstance(layer, np.ndarray):
            arr = layer
        else:
            continue

        if arr.ndim == 3 and arr.shape[2] == 4:
            alpha = arr[:, :, 3]
            layer_mask = (alpha > 12).astype(np.uint8) * 255
        elif arr.ndim == 3:
            layer_mask = (np.max(arr, axis=2) > 12).astype(np.uint8) * 255
        else:
            layer_mask = (arr > 12).astype(np.uint8) * 255

        if mask_accum is None:
            mask_accum = layer_mask
        else:
            if layer_mask.shape != mask_accum.shape:
                layer_mask = resize_mask_nearest(
                    layer_mask, mask_accum.shape[1], mask_accum.shape[0]
                )
            mask_accum = np.maximum(mask_accum, layer_mask)

    # Respaldo: comparar composite contra background si no vinieron capas separadas
    if (mask_accum is None or not np.any(mask_accum)) and bg is not None and composite is not None:
        bg_pil = bg.convert("RGB") if isinstance(bg, Image.Image) else Image.fromarray(bg).convert("RGB")
        comp_pil = (
            composite.convert("RGB")
            if isinstance(composite, Image.Image)
            else Image.fromarray(composite).convert("RGB")
        )
        if comp_pil.size != bg_pil.size:
            comp_pil = comp_pil.resize(bg_pil.size, Image.Resampling.NEAREST)
        diff = np.abs(np.array(comp_pil, dtype=np.int16) - np.array(bg_pil, dtype=np.int16))
        mask_accum = (np.max(diff, axis=2) > 15).astype(np.uint8) * 255

    if mask_accum is None:
        return None

    if target_size is not None:
        target_w, target_h = target_size
        mask_accum = resize_mask_nearest(mask_accum, target_w, target_h)

    return mask_accum


def run_inpainting_pipeline(
    image: Image.Image,
    raw_mask: np.ndarray,
    dilate_px: int = 0,
) -> Tuple[Image.Image, np.ndarray]:
    """
    Flujo completo sobre una imagen:
    1. Redimensiona la máscara al tamaño exacto de la foto usando NEAREST si difiere.
    2. Aplica dilatación morfológica (0 a 15 px).
    3. Ejecuta inpainting con el singleton SimpleLama respetando la resolución original.
    """
    orig_w, orig_h = image.size
    aligned_mask = resize_mask_nearest(raw_mask, orig_w, orig_h)
    final_mask = dilate_mask(aligned_mask, dilate_px)
    cleaned = LamaEngine.instance().predict(image, final_mask)
    return cleaned, final_mask


def list_images_in_dir(directory: Path) -> list[str]:
    """Lista nombres de archivos de imagen soportados ordenados alfabéticamente."""
    if not directory.exists():
        return []
    files = [
        p.name
        for p in directory.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTS
    ]
    return sorted(files, key=lambda s: s.lower())


def list_videos_in_dir(directory: Path) -> list[str]:
    """Lista nombres de archivos de video soportados ordenados alfabéticamente."""
    if not directory.exists():
        return []
    files = [
        p.name
        for p in directory.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_VIDEO_EXTS
    ]
    return sorted(files, key=lambda s: s.lower())


def list_masks_in_dir() -> list[str]:
    """Lista plantillas de máscara disponibles en masks/."""
    if not MASKS_DIR.exists():
        return []
    files = [
        p.name
        for p in MASKS_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTS
    ]
    return sorted(files, key=lambda s: s.lower())


def resolve_output_path(input_file: Path, output_dir: Path, fmt_choice: str) -> Path:
    """
    Determina la ruta de salida respetando el nombre original del archivo.
    - Si el formato elegido coincide con la extensión original (.jpg/.jpeg o .png),
      conserva exactamente el nombre y extensión originales.
    - Si cambia de formato, conserva el nombre base (stem) con la nueva extensión.
    """
    is_png = "PNG" in fmt_choice.upper()
    orig_suffix_lower = input_file.suffix.lower()

    if is_png:
        if orig_suffix_lower == ".png":
            return output_dir / input_file.name
        return output_dir / f"{input_file.stem}.png"
    else:
        if orig_suffix_lower in {".jpg", ".jpeg"}:
            return output_dir / input_file.name
        return output_dir / f"{input_file.stem}.jpg"


def is_already_processed(input_file: Path, output_dir: Path, fmt_choice: str) -> Path | None:
    """
    Comprueba si la foto ya fue procesada en output/ (coincidencia exacta de destino
    o mismo nombre base en formato PNG/JPG).
    """
    target_path = resolve_output_path(input_file, output_dir, fmt_choice)
    if target_path.exists():
        return target_path

    stem_lower = input_file.stem.lower()
    if output_dir.exists():
        for existing in output_dir.iterdir():
            if (
                existing.is_file()
                and existing.suffix.lower() in {".png", ".jpg", ".jpeg"}
                and existing.stem.lower() == stem_lower
            ):
                return existing
    return None


def save_output_image(image: Image.Image, output_path: Path, fmt_choice: str | None = None) -> None:
    """
    Guarda la imagen limpia en output/ respetando formato y máxima fidelidad:
    - PNG sin pérdida
    - JPG calidad 95% (subsampling=0 para máxima nitidez en bordes y texto)
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rgb = image.convert("RGB")

    suffix = output_path.suffix.lower()
    if fmt_choice is not None:
        use_png = "PNG" in fmt_choice.upper()
    else:
        use_png = suffix == ".png"

    if use_png or suffix == ".png":
        rgb.save(output_path, format="PNG")
    else:
        rgb.save(output_path, format="JPEG", quality=95, subsampling=0)
