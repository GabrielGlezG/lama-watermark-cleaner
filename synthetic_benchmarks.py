from __future__ import annotations

import io
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image


@dataclass
class SyntheticPhotoCase:
    scenario: str
    width: int
    height: int
    filenames: List[str]
    expected_clusters: int = 1
    clean_filenames: List[str] = None  # Fotos sin marca mezcladas a propósito

    def __post_init__(self) -> None:
        if self.clean_filenames is None:
            self.clean_filenames = []


def _render_natural_test_scene(
    width: int,
    height: int,
    seed: int,
    pan_x: float = 0.0,
    pan_y: float = 0.0,
) -> np.ndarray:
    """
    Genera una escena fotográfica sintética rica en frecuencias y bordes fuertes reales
    (cielo, horizonte montañoso, textura de follaje/suelo, sujeto con ropa saturada y dorsal nítido)
    totalmente libre de marcas de agua para servir como Ground-Truth exacto.
    """
    rng = np.random.default_rng(seed)
    yy = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
    xx = np.linspace(0.0, 1.0, width, dtype=np.float32)[None, :]

    # Variar iluminación global (escenas de cielo quemado, luz media y bosque oscuro)
    lighting_mode = seed % 3
    if lighting_mode == 0:
        sky_top = np.array([228.0, 236.0, 246.0], dtype=np.float32)
        sky_hor = np.array([242.0, 244.0, 245.0], dtype=np.float32)
        ground_col = np.array([118.0, 112.0, 96.0], dtype=np.float32)
    elif lighting_mode == 1:
        sky_top = np.array([34.0, 56.0, 38.0], dtype=np.float32)
        sky_hor = np.array([58.0, 78.0, 52.0], dtype=np.float32)
        ground_col = np.array([62.0, 54.0, 44.0], dtype=np.float32)
    else:
        sky_top = np.array([115.0, 162.0, 218.0], dtype=np.float32)
        sky_hor = np.array([188.0, 206.0, 224.0], dtype=np.float32)
        ground_col = np.array([146.0, 128.0, 102.0], dtype=np.float32)

    horizon_y = 0.36 + 0.14 * np.sin(seed * 1.7 + pan_x * 2.0) + 0.05 * np.sin((xx + pan_x) * 7.0 + seed)
    sky_t = np.clip(yy / np.maximum(horizon_y, 0.1), 0.0, 1.0)[:, :, None]
    sky = (1.0 - sky_t) * sky_top[None, None, :] + sky_t * sky_hor[None, None, :]

    # Textura multi-escala determinista para follaje y terreno
    low_h, low_w = max(16, height // 12), max(16, width // 12)
    coarse_noise = rng.normal(0.0, 18.0, size=(low_h, low_w, 3)).astype(np.float32)
    coarse_tex = cv2.resize(coarse_noise, (width, height), interpolation=cv2.INTER_CUBIC)
    mid_noise = rng.normal(0.0, 9.0, size=(max(32, height // 4), max(32, width // 4), 3)).astype(np.float32)
    mid_tex = cv2.resize(mid_noise, (width, height), interpolation=cv2.INTER_LINEAR)

    ground_t = np.clip((yy - horizon_y) / np.maximum(1.0 - horizon_y, 0.1), 0.0, 1.0)[:, :, None]
    terrain = ground_col[None, None, :] * (0.75 + 0.40 * ground_t) + coarse_tex + 0.7 * mid_tex

    is_ground = (yy >= horizon_y)[:, :, None].astype(np.float32)
    canvas = (1.0 - is_ground) * (sky + 0.18 * coarse_tex) + is_ground * terrain
    canvas = np.clip(canvas, 4.0, 250.0).astype(np.uint8)

    # Dibujar estructuras y sujeto con bordes de alto contraste (ropa saturada + chaleco + dorsal con números)
    shirt_palette = [
        (22, 112, 224),   # Azul intenso
        (218, 42, 48),    # Rojo intenso
        (32, 164, 88),    # Verde esmeralda
        (232, 168, 24),   # Amarillo deportivo
        (142, 54, 196),   # Morado
    ]
    shirt_col = shirt_palette[seed % len(shirt_palette)]

    cx = int(width * (0.30 + 0.40 * ((seed * 0.37 + pan_x) % 1.0)))
    cy = int(height * (0.42 + 0.18 * ((seed * 0.29 + pan_y) % 1.0)))
    sc = min(width, height) / 480.0

    # Torso / polera
    torso_w = int(96 * sc)
    torso_h = int(135 * sc)
    cv2.ellipse(canvas, (cx, cy + int(20 * sc)), (torso_w, torso_h), 0, 0, 360, shirt_col, -1, cv2.LINE_AA)

    # Chaleco oscuro de alto contraste
    vest_w = int(32 * sc)
    cv2.rectangle(
        canvas,
        (cx - int(62 * sc), cy - int(75 * sc)),
        (cx - int(62 * sc) + vest_w, cy + int(55 * sc)),
        (22, 24, 28),
        -1,
    )
    cv2.rectangle(
        canvas,
        (cx + int(62 * sc) - vest_w, cy - int(75 * sc)),
        (cx + int(62 * sc), cy + int(55 * sc)),
        (22, 24, 28),
        -1,
    )

    # Dorsal blanco con números negros nítidos (prueba crítica de no-destrucción de sujeto)
    bib_x0, bib_y0 = cx - int(44 * sc), cy + int(6 * sc)
    bib_x1, bib_y1 = cx + int(44 * sc), cy + int(64 * sc)
    cv2.rectangle(canvas, (bib_x0, bib_y0), (bib_x1, bib_y1), (242, 243, 240), -1)
    cv2.rectangle(canvas, (bib_x0, bib_y0), (bib_x1, bib_y1), (40, 42, 45), max(1, int(2 * sc)))
    bib_num = f"{100 + (seed * 73) % 899}"
    font_sc = max(0.65, 1.05 * sc)
    thick = max(2, int(round(2.5 * sc)))
    cv2.putText(
        canvas,
        bib_num,
        (bib_x0 + int(8 * sc), bib_y1 - int(14 * sc)),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_sc,
        (24, 24, 26),
        thick,
        cv2.LINE_AA,
    )

    # Rostro / gorra
    head_r = int(34 * sc)
    cv2.circle(canvas, (cx, cy - int(112 * sc)), head_r, (208, 162, 134), -1, cv2.LINE_AA)
    cv2.ellipse(
        canvas,
        (cx, cy - int(128 * sc)),
        (head_r + int(4 * sc), int(20 * sc)),
        0,
        180,
        360,
        (45, 52, 62),
        -1,
        cv2.LINE_AA,
    )
    return canvas


def _composite_watermark(
    clean_u8: np.ndarray,
    alpha_map: np.ndarray,
    w_map_u8: np.ndarray,
    gamma: float = 1.0,
    jpeg_quality: Optional[int] = 93,
) -> np.ndarray:
    """Aplica mezcla física I^gamma = (1 - alpha)*O^gamma + alpha*W^gamma y compresión JPG opcional."""
    o_norm = clean_u8.astype(np.float32) / 255.0
    w_norm = w_map_u8.astype(np.float32) / 255.0
    a = np.clip(alpha_map[:, :, None], 0.0, 1.0).astype(np.float32)

    if abs(gamma - 1.0) < 1e-3:
        comp = (1.0 - a) * o_norm + a * w_norm
    else:
        comp_lin = (1.0 - a) * np.power(np.maximum(o_norm, 1e-6), gamma) + a * np.power(
            np.maximum(w_norm, 1e-6), gamma
        )
        comp = np.power(np.maximum(comp_lin, 0.0), 1.0 / gamma)

    out_u8 = np.clip(np.round(comp * 255.0), 0, 255).astype(np.uint8)
    if jpeg_quality is not None:
        buf = io.BytesIO()
        Image.fromarray(out_u8, mode="RGB").save(buf, format="JPEG", quality=int(jpeg_quality), subsampling=2)
        buf.seek(0)
        with Image.open(buf) as jpg_im:
            out_u8 = np.array(jpg_im.convert("RGB"), dtype=np.uint8)
    return out_u8


def build_unseen_watermark_Layers(
    scenario: str,
    width: int,
    height: int,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Construye (alpha_map float32 [0..1], w_map uint8 [0..255], gamma) para cada familia sintética ciega.
    """
    alpha = np.zeros((height, width), dtype=np.float32)
    w_map = np.zeros((height, width, 3), dtype=np.uint8)
    sc = min(width, height) / 480.0
    gamma = 1.0

    if scenario == "white_large_logo":
        # 1. Logo blanco translúcido grande (estilo Sportograf / Shutterstock)
        mask = np.zeros((height, width), dtype=np.uint8)
        cv2.circle(mask, (int(width * 0.28), int(height * 0.50)), int(52 * sc), 255, int(10 * sc), cv2.LINE_AA)
        cv2.putText(
            mask,
            "SPORTOGRAF",
            (int(width * 0.38), int(height * 0.54)),
            cv2.FONT_HERSHEY_DUPLEX,
            1.35 * sc,
            255,
            max(2, int(4 * sc)),
            cv2.LINE_AA,
        )
        alpha = (mask.astype(np.float32) / 255.0) * 0.42
        w_map[:, :] = (248, 249, 250)

    elif scenario == "dark_and_red_thin_text":
        # 2. Textos finos negros y rojos (1-2 px) + marcos finos
        m_dark = np.zeros((height, width), dtype=np.uint8)
        m_red = np.zeros((height, width), dtype=np.uint8)
        cv2.putText(
            m_dark,
            "COPYRIGHT PROHIBIDA SU REPRODUCCION - ID #99421",
            (int(width * 0.08), int(height * 0.28)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52 * sc,
            255,
            max(1, int(round(1.3 * sc))),
            cv2.LINE_AA,
        )
        cv2.putText(
            m_red,
            "WWW.FOTOCARRERA-OFICIAL.CL / MUESTRA",
            (int(width * 0.14), int(height * 0.72)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.56 * sc,
            255,
            max(1, int(round(1.5 * sc))),
            cv2.LINE_AA,
        )
        a_d = (m_dark.astype(np.float32) / 255.0) * 0.66
        a_r = (m_red.astype(np.float32) / 255.0) * 0.72
        alpha = np.maximum(a_d, a_r)
        w_map[a_d > 0] = (16, 18, 20)
        w_map[a_r >= a_d] = (232, 28, 36)

    elif scenario == "diagonal_shadow_grid":
        # 3. Mosaico diagonal repetitivo claro con sombra negra paralela de 1 px
        m_light = np.zeros((height, width), dtype=np.uint8)
        step = int(130 * sc)
        for offset in range(-height, width + height, step):
            cv2.line(m_light, (offset, 0), (offset + height, height), 255, max(1, int(2 * sc)), cv2.LINE_AA)
            cv2.line(m_light, (offset + height, 0), (offset, height), 255, max(1, int(2 * sc)), cv2.LINE_AA)
        m_shadow = np.zeros_like(m_light)
        s_px = max(1, int(round(1.5 * sc)))
        m_shadow[s_px:, s_px:] = m_light[:-s_px, :-s_px]
        m_shadow[m_light > 128] = 0

        a_l = (m_light.astype(np.float32) / 255.0) * 0.52
        a_s = (m_shadow.astype(np.float32) / 255.0) * 0.40
        alpha = np.maximum(a_l, a_s)
        w_map[a_s > 0] = (18, 18, 20)
        w_map[a_l > 0] = (238, 240, 242)

    elif scenario == "hybrid_opaque_seal":
        # 4. Sello central 100% opaco (turquesa/dorado) + banda translúcida gris
        m_trans = np.zeros((height, width), dtype=np.uint8)
        cv2.putText(
            m_trans,
            "PREVIEW PROOF",
            (int(width * 0.22), int(height * 0.64)),
            cv2.FONT_HERSHEY_DUPLEX,
            1.25 * sc,
            255,
            max(2, int(4 * sc)),
            cv2.LINE_AA,
        )
        m_opaque = np.zeros((height, width), dtype=np.uint8)
        pts = np.array(
            [
                [int(width * 0.46), int(height * 0.36)],
                [int(width * 0.54), int(height * 0.36)],
                [int(width * 0.56), int(height * 0.45)],
                [int(width * 0.44), int(height * 0.45)],
            ],
            dtype=np.int32,
        )
        cv2.fillConvexPoly(m_opaque, pts, 255, cv2.LINE_AA)

        a_t = (m_trans.astype(np.float32) / 255.0) * 0.46
        a_o = m_opaque.astype(np.float32) / 255.0  # 1.00 sólido en el interior!
        alpha = np.maximum(a_t, a_o)
        w_map[a_t > 0] = (30, 34, 40)
        w_map[a_o > 0.05] = (12, 198, 175)

    elif scenario == "gamma22_linear_blend":
        # 5. Marca mezclada en espacio lineal gamma=2.2 (color claro/ámbar donde W^2.2 != 0 produce curvatura real en sRGB)
        gamma = 2.2
        mask = np.zeros((height, width), dtype=np.uint8)
        cv2.putText(
            mask,
            "RAW-LINEAR",
            (int(width * 0.16), int(height * 0.53)),
            cv2.FONT_HERSHEY_DUPLEX,
            1.40 * sc,
            255,
            max(2, int(4 * sc)),
            cv2.LINE_AA,
        )
        cv2.rectangle(
            mask,
            (int(width * 0.08), int(height * 0.10)),
            (int(width * 0.20), int(height * 0.12)),
            255,
            -1,
        )
        alpha = (mask.astype(np.float32) / 255.0) * 0.55
        w_map[:, :] = (232, 210, 175)

    elif scenario == "agency_A_hires":
        mask = np.zeros((height, width), dtype=np.uint8)
        cv2.putText(
            mask,
            "AGENCIA NORTE",
            (int(width * 0.12), int(height * 0.34)),
            cv2.FONT_HERSHEY_DUPLEX,
            1.5 * sc,
            255,
            max(3, int(5 * sc)),
            cv2.LINE_AA,
        )
        alpha = (mask.astype(np.float32) / 255.0) * 0.50
        w_map[:, :] = (242, 244, 246)

    elif scenario == "agency_B_hires":
        mask = np.zeros((height, width), dtype=np.uint8)
        cv2.circle(mask, (int(width * 0.72), int(height * 0.66)), int(56 * sc), 255, max(3, int(7 * sc)), cv2.LINE_AA)
        cv2.putText(
            mask,
            "SUR-FOTO",
            (int(width * 0.36), int(height * 0.70)),
            cv2.FONT_HERSHEY_DUPLEX,
            1.4 * sc,
            255,
            max(3, int(5 * sc)),
            cv2.LINE_AA,
        )
        alpha = (mask.astype(np.float32) / 255.0) * 0.54
        w_map[:, :] = (25, 28, 32)

    elif scenario == "wide_translucent_chroma_badge":
        # 7. Polígono oscuro translúcido ancho (32-38 px de grosor, prueba anti-huecos internos)
        # + emblema naranja saturado con compresión JPG 4:2:0 (prueba anti-confeti cromático)
        m_poly = np.zeros((height, width), dtype=np.uint8)
        tri_pts = np.array(
            [
                [int(width * 0.44), int(height * 0.56)],
                [int(width * 0.52), int(height * 0.34)],
                [int(width * 0.60), int(height * 0.56)],
            ],
            dtype=np.int32,
        )
        cv2.fillConvexPoly(m_poly, tri_pts, 255, cv2.LINE_AA)

        m_orange = np.zeros((height, width), dtype=np.uint8)
        cv2.putText(
            m_orange,
            "CHROMA-PRO",
            (int(width * 0.24), int(height * 0.70)),
            cv2.FONT_HERSHEY_DUPLEX,
            1.15 * sc,
            255,
            max(2, int(4 * sc)),
            cv2.LINE_AA,
        )
        a_poly = (m_poly.astype(np.float32) / 255.0) * 0.58
        a_or = (m_orange.astype(np.float32) / 255.0) * 0.68
        alpha = np.maximum(a_poly, a_or)
        w_map[a_poly > 0] = (20, 22, 26)
        w_map[a_or >= a_poly] = (242, 106, 18)
    else:
        raise ValueError(f"Escenario sintético desconocido: {scenario}")

    return alpha, w_map, gamma


def generate_synthetic_photo_suite(
    root_dir: Path,
) -> Tuple[List[SyntheticPhotoCase], Dict[str, Dict[str, np.ndarray]]]:
    """
    Crea en `root_dir/<scenario>/` las carpetas de entrada con marcas sintéticas ciegas
    y devuelve la lista de casos junto con el diccionario de Ground-Truth `gt_map[scenario][filename]`.
    """
    scenarios_spec = [
        ("white_large_logo", 640, 480, 10),
        ("dark_and_red_thin_text", 640, 480, 10),
        ("diagonal_shadow_grid", 640, 480, 10),
        ("hybrid_opaque_seal", 640, 480, 10),
        ("gamma22_linear_blend", 640, 480, 12),
        ("wide_translucent_chroma_badge", 640, 480, 12),
    ]

    cases: List[SyntheticPhotoCase] = []
    gt_map: Dict[str, Dict[str, np.ndarray]] = {}

    for idx_s, (sc_name, w, h, count) in enumerate(scenarios_spec):
        sc_dir = root_dir / sc_name
        sc_dir.mkdir(parents=True, exist_ok=True)
        alpha, w_map, gamma = build_unseen_watermark_Layers(sc_name, w, h)
        fnames: List[str] = []
        gt_map[sc_name] = {}

        for k in range(count):
            clean = _render_natural_test_scene(w, h, seed=100 * (idx_s + 1) + k * 7)
            watermarked = _composite_watermark(clean, alpha, w_map, gamma=gamma, jpeg_quality=93)
            fname = f"{sc_name}_{k + 1:02d}.jpg"
            Image.fromarray(watermarked, mode="RGB").save(sc_dir / fname, format="JPEG", quality=96)
            fnames.append(fname)
            gt_map[sc_name][fname] = clean

        cases.append(SyntheticPhotoCase(scenario=sc_name, width=w, height=h, filenames=fnames))

    # Escenario 6: Carpeta mixta en alta resolución (1280x860) con 2 agencias distintas + 2 fotos limpias
    mix_name = "mixed_agencies_hires"
    mix_w, mix_h = 1280, 860
    mix_dir = root_dir / mix_name
    mix_dir.mkdir(parents=True, exist_ok=True)
    alpha_a, w_a, _ = build_unseen_watermark_Layers("agency_A_hires", mix_w, mix_h)
    alpha_b, w_b, _ = build_unseen_watermark_Layers("agency_B_hires", mix_w, mix_h)

    mix_files: List[str] = []
    clean_only_files: List[str] = []
    gt_map[mix_name] = {}

    for k in range(7):
        clean = _render_natural_test_scene(mix_w, mix_h, seed=900 + k * 11)
        wm = _composite_watermark(clean, alpha_a, w_a, gamma=1.0, jpeg_quality=94)
        fn = f"mix_agA_{k + 1:02d}.jpg"
        Image.fromarray(wm, mode="RGB").save(mix_dir / fn, format="JPEG", quality=96)
        mix_files.append(fn)
        gt_map[mix_name][fn] = clean

    for k in range(7):
        clean = _render_natural_test_scene(mix_w, mix_h, seed=1100 + k * 13)
        wm = _composite_watermark(clean, alpha_b, w_b, gamma=1.0, jpeg_quality=94)
        fn = f"mix_agB_{k + 1:02d}.jpg"
        Image.fromarray(wm, mode="RGB").save(mix_dir / fn, format="JPEG", quality=96)
        mix_files.append(fn)
        gt_map[mix_name][fn] = clean

    for k in range(2):
        clean = _render_natural_test_scene(mix_w, mix_h, seed=1400 + k * 17)
        fn = f"mix_clean_{k + 1:02d}.jpg"
        Image.fromarray(clean, mode="RGB").save(mix_dir / fn, format="JPEG", quality=96)
        mix_files.append(fn)
        clean_only_files.append(fn)
        gt_map[mix_name][fn] = clean

    cases.append(
        SyntheticPhotoCase(
            scenario=mix_name,
            width=mix_w,
            height=mix_h,
            filenames=mix_files,
            expected_clusters=2,
            clean_filenames=clean_only_files,
        )
    )

    # Escenario 8: Grupo hermano recortado/desplazado ±1 px (640x480 N=14 + 641x480 N=4 con shift dx=+1)
    sib_name = "sibling_crop_offset"
    sib_dir = root_dir / sib_name
    sib_dir.mkdir(parents=True, exist_ok=True)
    alpha_base, w_base, _ = build_unseen_watermark_Layers("white_large_logo", 640, 480)
    alpha_sh = np.zeros((480, 641), dtype=np.float32)
    w_sh = np.full((480, 641, 3), 248, dtype=np.uint8)
    alpha_sh[:, 1:] = alpha_base
    w_sh[:, 1:] = w_base

    sib_files: List[str] = []
    gt_map[sib_name] = {}
    for k in range(14):
        clean = _render_natural_test_scene(640, 480, seed=1700 + k * 9)
        wm = _composite_watermark(clean, alpha_base, w_base, gamma=1.0, jpeg_quality=93)
        fn = f"sib_main_{k + 1:02d}.jpg"
        Image.fromarray(wm, mode="RGB").save(sib_dir / fn, format="JPEG", quality=96)
        sib_files.append(fn)
        gt_map[sib_name][fn] = clean

    for k in range(4):
        clean = _render_natural_test_scene(641, 480, seed=1900 + k * 11)
        wm = _composite_watermark(clean, alpha_sh, w_sh, gamma=1.0, jpeg_quality=93)
        fn = f"sib_small_{k + 1:02d}.jpg"
        Image.fromarray(wm, mode="RGB").save(sib_dir / fn, format="JPEG", quality=96)
        sib_files.append(fn)
        gt_map[sib_name][fn] = clean

    cases.append(
        SyntheticPhotoCase(
            scenario=sib_name,
            width=641,
            height=480,
            filenames=sib_files,
            expected_clusters=2,
            clean_filenames=[],
        )
    )
    return cases, gt_map


def generate_synthetic_video_case(
    out_video_path: Path,
    width: int = 640,
    height: int = 360,
    num_frames: int = 54,
    fps: int = 24,
) -> Tuple[List[np.ndarray], np.ndarray]:
    """
    Genera un video `.mp4` en movimiento con pista de audio AAC real usando `ffmpeg`
    y una marca híbrida fija (logo translúcido + sello opaco + texto fino).
    Devuelve `(clean_gt_frames, true_watermark_mask_u8)`.
    """
    out_video_path.parent.mkdir(parents=True, exist_ok=True)
    alpha, w_map, _ = build_unseen_watermark_Layers("hybrid_opaque_seal", width, height)
    # Añadir también una línea fina de texto URL en la parte superior del video
    m_url = np.zeros((height, width), dtype=np.uint8)
    cv2.putText(
        m_url,
        "VIDEO-AGENCY-HD.COM // PREVIEW CLIP",
        (int(width * 0.16), int(height * 0.18)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        255,
        1,
        cv2.LINE_AA,
    )
    a_url = (m_url.astype(np.float32) / 255.0) * 0.62
    w_map[a_url > alpha] = (246, 246, 248)
    alpha = np.maximum(alpha, a_url)
    true_mask_u8 = (alpha > 0.01).astype(np.uint8) * 255

    # Escena panorámica ancha por la que la cámara hace paneo suave + segundo plano tras corte suave
    pano_w, pano_h = width * 2, int(height * 1.35)
    pano_scene_1 = _render_natural_test_scene(pano_w, pano_h, seed=2026)
    pano_scene_2 = _render_natural_test_scene(pano_w, pano_h, seed=2029)

    clean_frames: List[np.ndarray] = []
    wm_frames: List[np.ndarray] = []
    for t in range(num_frames):
        if t < 34:
            frac = t / 33.0
            x0 = int(round(frac * (pano_w - width)))
            y0 = int(round(0.5 * (1.0 + np.sin(frac * 3.14)) * (pano_h - height)))
            clean_f = pano_scene_1[y0 : y0 + height, x0 : x0 + width].copy()
        else:
            frac = (t - 34) / max(1, num_frames - 35)
            x0 = int(round((1.0 - frac) * (pano_w - width)))
            y0 = int(round(frac * (pano_h - height)))
            clean_f = pano_scene_2[y0 : y0 + height, x0 : x0 + width].copy()

        wm_f = _composite_watermark(clean_f, alpha, w_map, gamma=1.0, jpeg_quality=None)
        clean_frames.append(clean_f)
        wm_frames.append(wm_f)

    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None:
        raise RuntimeError("Se requiere ffmpeg en PATH para generar el video sintético con audio.")

    duration_s = num_frames / float(fps)
    cmd = [
        ffmpeg_bin,
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{height}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-f",
        "lavfi",
        "-i",
        f"sine=frequency=440:duration={duration_s:.3f}:sample_rate=44100",
        "-c:v",
        "libx264",
        "-crf",
        "16",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "128k",
        "-shortest",
        str(out_video_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    raw_payload = b"".join(frame.tobytes() for frame in wm_frames)
    _, stderr_bytes = proc.communicate(input=raw_payload, timeout=30)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg falló al crear video sintético: {stderr_bytes.decode('utf-8', errors='ignore')}")

    return clean_frames, true_mask_u8
