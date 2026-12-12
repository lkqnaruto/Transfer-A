"""Document perturbation pipeline for robustness testing of document-extraction models.

Input : one document as bytes. PDF, or image (PNG, JPEG, TIFF incl. multi-page, BMP, WEBP).
Output: perturbed copies as PDF or image bytes, one per (perturbation, level, variant),
        each with a manifest row.

Perturbations and levels follow the test-plan table:

    resolution           L1 200 DPI       | L2 150 DPI        | L3 75 DPI
    skew_rotation        L1 +/-2 deg      | L2 +/-5 deg       | L3 +/-10 deg; page turned 90 and 180
    perspective          L1 slight        | L2 moderate       | L3 strong keystone, background visible
    brightness_contrast  L1 +/-15%        | L2 +/-30%         | L3 uneven shadow, random shape
    color_depth          L1 grayscale     | L2 black-and-white| L3 fax-style 1-bit with line artifacts
    watermark            L1 faint diagonal| L2 medium diagonal| L3 heavy, tiled   (levels proposed here)

Every perturbation is applied alone to the clean source. Edit SPEC to change a level.
Each document also gets a control copy (perturbation "control", level 0): rasterised and written
the same way, with no perturbation. Score perturbed copies against the control, so the effect of
the perturbation is not mixed with the effect of rasterising the source.

The module has no Foundry dependency, so it runs and tests locally:

    python doc_perturb.py claim.pdf out_dir --perturbations skew_rotation watermark --levels 1 3

Dependencies: numpy, opencv (the headless build is enough), pillow, and one PDF renderer:
pypdfium2 (preferred), PyMuPDF, or pdf2image with poppler. PDF writing needs no extra library.

Output PDFs hold one page image per page. Any text layer in a digital-born source PDF is gone,
so the model under test reads perturbed PDFs through its OCR / vision path.
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import os
import zlib
from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps, ImageSequence

Image.MAX_IMAGE_PIXELS = 400_000_000      # large scans are expected input

# --------------------------------------------------------------------------- level specification

# perturbation -> level -> [(variant name, parameters)]
SPEC: Dict[str, Dict[int, List[Tuple[str, Dict[str, Any]]]]] = {
    "resolution": {
        1: [("200dpi", {"target_dpi": 200})],
        2: [("150dpi", {"target_dpi": 150})],
        3: [("75dpi", {"target_dpi": 75})],
    },
    "skew_rotation": {                      # positive angle = counter-clockwise
        1: [("ccw2", {"angle": 2}), ("cw2", {"angle": -2})],
        2: [("ccw5", {"angle": 5}), ("cw5", {"angle": -5})],
        3: [("ccw10", {"angle": 10}), ("cw10", {"angle": -10}),
            ("turn90", {"turn": 90}), ("turn180", {"turn": 180})],
    },
    "perspective": {                        # keystone = share by which the top edge is narrowed
        1: [("slight", {"keystone": 0.05})],
        2: [("moderate", {"keystone": 0.14})],
        3: [("strong_background", {"keystone": 0.36, "background": True})],
    },
    "brightness_contrast": {                # one factor at a time
        1: [("brightness_m15", {"brightness": -0.15}), ("brightness_p15", {"brightness": 0.15}),
            ("contrast_m15", {"contrast": -0.15}), ("contrast_p15", {"contrast": 0.15})],
        2: [("brightness_m30", {"brightness": -0.30}), ("brightness_p30", {"brightness": 0.30}),
            ("contrast_m30", {"contrast": -0.30}), ("contrast_p30", {"contrast": 0.30})],
        3: [("shadow", {"shadow": True, "shape": "random"})],     # or edge | band | ellipse | polygon | blob
    },
    "color_depth": {
        1: [("gray", {"mode": "gray"})],
        2: [("bw", {"mode": "bw"})],
        3: [("fax", {"mode": "fax"})],
    },
    "watermark": {
        1: [("faint", {"opacity": 0.10})],
        2: [("medium", {"opacity": 0.25})],
        3: [("heavy_tiled", {"opacity": 0.40, "tiled": True})],
    },
}


@dataclass(frozen=True)
class Config:
    seed: int = 0
    # --- reading
    pdf_render_dpi: int = 300                 # PDF pages are rasterised at this DPI; it becomes the source DPI
    image_dpi: Optional[float] = None         # force the source DPI of image inputs; None = metadata, else estimate
    assumed_long_side_in: float = 11.0        # page size used to estimate DPI when an image carries none (Letter)
    max_pages: Optional[int] = None           # perturb only the first N pages of long documents
    include_control: bool = True              # also write an unperturbed rasterised copy (perturbation = control, level 0)
    # --- writing
    out_format: str = "auto"                  # auto: PDF->PDF, image->PNG | same | pdf | png | jpg | tiff
    pdf_codec: str = "flate"                  # flate = lossless page images; jpeg = smaller files, adds JPEG loss
    jpeg_quality: int = 95
    # --- perturbation settings shared across levels
    border_gray: int = 225                    # fill behind a skewed or warped page (scanner bed)
    bw_threshold: int = 128                   # Level 2 colour depth: fixed global threshold
    fax_dpi: int = 200                        # fax grid, close to fine mode (204 x 196)
    watermark_text: str = "CONFIDENTIAL"
    watermark_gray: int = 120                 # 0 black .. 255 white
    watermark_blend: str = "over"             # over = stamped on top of the print | multiply = printed underneath
    watermark_font: Optional[str] = None      # path to a .ttf; None = Pillow's built-in scalable font


MANIFEST_COLUMNS = ["source_path", "output_path", "perturbation", "level", "variant", "params", "pages",
                    "source_dpi", "source_dpi_origin", "output_dpi", "output_format", "seed", "status"]


class Skip(Exception):
    """A case that does not apply to this document, e.g. the source is already below the target DPI."""


# A page is one of: uint8 HxWx3 (BGR colour), uint8 HxW (grayscale), bool HxW (1-bit, True = white).
Page = np.ndarray


def _u8(img: Page) -> np.ndarray:
    return img.astype(np.uint8) * 255 if img.dtype == bool else img


def _gray(img: Page) -> np.ndarray:
    img = _u8(img)
    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def _rng(*parts: Any) -> np.random.Generator:
    """Deterministic generator from a key. Stable across processes, unlike hash()."""
    digest = hashlib.sha256("|".join(str(p) for p in parts).encode("utf-8")).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "big"))


# --------------------------------------------------------------------------- perturbations

def p_resolution(img: Page, dpi: float, rng, cfg: Config, target_dpi: float) -> Tuple[Page, float]:
    if dpi <= target_dpi * 1.02:
        raise Skip(f"source is {dpi:.0f} DPI, not above the {target_dpi:.0f} DPI target")
    s = target_dpi / dpi
    h, w = img.shape[:2]
    out = cv2.resize(_u8(img), (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
    return out, float(target_dpi)


def p_skew_rotation(img: Page, dpi: float, rng, cfg: Config, angle: float = 0.0, turn: int = 0) -> Tuple[Page, float]:
    img = _u8(img)
    if turn:
        img = cv2.rotate(img, {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180,
                               270: cv2.ROTATE_90_COUNTERCLOCKWISE}[int(turn)])
    if angle:
        h, w = img.shape[:2]
        m = cv2.getRotationMatrix2D((w / 2, h / 2), float(angle), 1.0)
        c, s = abs(m[0, 0]), abs(m[0, 1])
        nw, nh = int(math.ceil(h * s + w * c)), int(math.ceil(h * c + w * s))   # canvas grows: nothing is clipped
        m[0, 2] += nw / 2 - w / 2
        m[1, 2] += nh / 2 - h / 2
        fill = cfg.border_gray if img.ndim == 2 else (cfg.border_gray,) * 3
        img = cv2.warpAffine(img, m, (nw, nh), flags=cv2.INTER_CUBIC, borderValue=fill)
    return img, dpi


def _desk(h: int, w: int, rng) -> np.ndarray:
    """Procedural wood-grain surface, BGR."""
    sh, sw = max(4, h // 4), max(4, w // 4)
    grain = cv2.GaussianBlur(np.repeat(rng.random((sh, 1), dtype=np.float32), sw, axis=1), (0, 0), 1.2)
    fine = cv2.GaussianBlur(rng.random((sh, sw), dtype=np.float32), (0, 0), 0.8)
    v = 0.62 + 0.55 * (grain - 0.5) + 0.10 * (fine - 0.5)
    wood = np.dstack([v * 52, v * 92, v * 138]).clip(0, 255).astype(np.uint8)
    return cv2.resize(wood, (w, h), interpolation=cv2.INTER_CUBIC)


def p_perspective(img: Page, dpi: float, rng, cfg: Config, keystone: float, background: bool = False) -> Tuple[Page, float]:
    img = _u8(img)
    h, w = img.shape[:2]
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    k = float(keystone)
    if not background:
        # top edge narrowed by k and pulled down a little, as when the camera tilts toward the reader
        dst = np.float32([[k / 2 * w, k * 0.45 * h], [w - k / 2 * w, k * 0.45 * h], [w, h], [0, h]])
        fill = cfg.border_gray if img.ndim == 2 else (cfg.border_gray,) * 3
        out = cv2.warpPerspective(img, cv2.getPerspectiveTransform(src, dst), (w, h),
                                  flags=cv2.INTER_CUBIC, borderValue=fill)
        return out, dpi
    # page photographed on a desk: it fills most of the frame, with small seeded variation per page
    j = lambda a: float(rng.uniform(-a, a))
    bl = [(0.060 + j(0.01)) * w, (0.955 + j(0.008)) * h]
    br = [(0.945 + j(0.01)) * w, (0.935 + j(0.008)) * h]
    bottom = br[0] - bl[0]
    cx = (bl[0] + br[0]) / 2 + j(0.02) * w
    top = bottom * (1 - k)
    tl = [cx - top / 2, (0.130 + j(0.01)) * h]
    tr = [cx + top / 2, (0.106 + j(0.01)) * h]
    dst = np.float32([tl, tr, br, bl])
    out = _desk(h, w, rng)
    shadow = np.zeros((max(1, h // 4), max(1, w // 4)), np.uint8)             # soft drop shadow under the page
    cv2.fillPoly(shadow, [np.int32(dst / 4 + [6, 8])], 255)
    shadow = cv2.resize(cv2.GaussianBlur(shadow, (0, 0), 7), (w, h), interpolation=cv2.INTER_LINEAR)
    keep = 255 - (shadow * 0.55).astype(np.uint8)
    out = cv2.multiply(out, cv2.merge([keep] * 3), scale=1 / 255)
    if img.ndim == 2:
        out = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
    cv2.warpPerspective(img, cv2.getPerspectiveTransform(src, dst), (w, h), dst=out,
                        flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_TRANSPARENT)
    return out, dpi


SHADOW_SHAPES = ("edge", "band", "ellipse", "polygon", "blob")


def _shadow_shape(shape: str, sh: int, sw: int, cx: float, cy: float, rng, ink: np.ndarray,
                  spread: float = 0.15) -> np.ndarray:
    """One shadow of the given kind as a soft mask, 0 = lit .. 1 = full shadow, at low resolution."""
    size = float(max(sw, sh))
    yy, xx = np.mgrid[0:sh, 0:sw].astype(np.float32)
    theta = float(rng.uniform(0, 2 * math.pi))
    ox = cx + float(rng.uniform(-spread, spread)) * size           # the shape sits near the content, not on its centre
    oy = cy + float(rng.uniform(-spread, spread)) * size
    u = (xx - ox) * math.cos(theta) + (yy - oy) * math.sin(theta)
    v = -(xx - ox) * math.sin(theta) + (yy - oy) * math.cos(theta)
    wobble = 0.04 * size * np.sin(v / (0.18 * size) + float(rng.uniform(0, 6.28)))
    # d = signed distance to the shadow outline in pixels, positive inside the shadow
    if shape == "edge":                                              # one side of the page, e.g. a wall or a book
        d = u + wobble
    elif shape == "band":                                            # a strip, e.g. an arm or a window bar
        d = float(rng.uniform(0.07, 0.16)) * size - np.abs(u + wobble)
    elif shape == "ellipse":                                         # a rounded patch, e.g. a head or a phone
        ea, eb = float(rng.uniform(0.22, 0.45)) * size, float(rng.uniform(0.12, 0.28)) * size
        d = (1.0 - np.sqrt((u / ea) ** 2 + (v / eb) ** 2)) * min(ea, eb)
    elif shape == "polygon":                                         # an irregular outline with 4 to 8 corners
        n = int(rng.integers(4, 9))
        ang = np.sort(rng.uniform(0, 2 * math.pi, n))
        rad = rng.uniform(0.15, 0.48, n) * size
        pts = np.stack([ox + rad * np.cos(ang), oy + rad * np.sin(ang)], axis=1)
        poly = np.zeros((sh, sw), np.uint8)
        cv2.fillPoly(poly, [np.int32(pts)], 255)
        d = cv2.distanceTransform(poly, cv2.DIST_L2, 3) - cv2.distanceTransform(255 - poly, cv2.DIST_L2, 3)
    elif shape == "blob":                                            # free-form patches from smooth random noise
        coarse = rng.normal(0, 1, (max(3, round(5 * sh / size)), max(3, round(5 * sw / size)))).astype(np.float32)
        field = cv2.resize(coarse, (sw, sh), interpolation=cv2.INTER_CUBIC)
        level = float(np.quantile(field[ink], rng.uniform(0.35, 0.65))) if ink.any() else 0.0
        d = (field - level) / max(1e-6, float(field.std())) * (0.2 * size)
    else:
        raise ValueError(f"unknown shadow shape '{shape}'. Known: random, {', '.join(SHADOW_SHAPES)}")
    return 1.0 / (1.0 + np.exp(-np.clip(d / (0.035 * size), -30, 30)))


def _shadow(img: np.ndarray, rng, center: Optional[Tuple[float, float]], shape: str = "random",
            strength: float = 0.50, falloff: float = 0.20) -> np.ndarray:
    """Soft-edged cast shadow of a random shape, plus a light gradient across the page.

    The shadow always covers part of the printed content and leaves part of it lit: a draw is
    kept only when 25% to 75% of the ink falls inside it.
    """
    h, w = img.shape[:2]
    sh, sw = max(8, h // 8), max(8, w // 8)
    ink = cv2.resize(_gray(img), (sw, sh), interpolation=cv2.INTER_AREA) < 160
    if center is not None:
        cx, cy = center[0] * sw, center[1] * sh
    elif ink.any():                                        # centre of the ink = middle of the field regions
        ys, xs = np.nonzero(ink)
        cx, cy = float(xs.mean()), float(ys.mean())
    else:
        cx, cy = sw / 2, sh / 2
    mask = None
    for _ in range(25):
        kind = SHADOW_SHAPES[int(rng.integers(len(SHADOW_SHAPES)))] if shape == "random" else shape
        cand = _shadow_shape(kind, sh, sw, cx, cy, rng, ink)
        cover = float(cand[ink].mean()) if ink.any() else float(cand.mean())
        if 0.25 <= cover <= 0.75:
            mask = cand
            break
    if mask is None:                                       # rare: fall back to an edge through the content centre
        mask = _shadow_shape("edge", sh, sw, cx, cy, rng, ink, spread=0.0)
    yy, xx = np.mgrid[0:sh, 0:sw].astype(np.float32)
    g = float(rng.uniform(0, 2 * math.pi))                 # the light also falls off in one direction
    ramp = ((xx - sw / 2) * math.cos(g) + (yy - sh / 2) * math.sin(g)) / float(max(sw, sh)) + 0.5
    light = (1.0 - falloff * np.clip(ramp, 0, 1)) * (1.0 - strength * mask)
    light = cv2.resize((light * 255).clip(0, 255).astype(np.uint8), (w, h), interpolation=cv2.INTER_LINEAR)
    return cv2.multiply(img, light if img.ndim == 2 else cv2.merge([light] * 3), scale=1 / 255)


def p_brightness_contrast(img: Page, dpi: float, rng, cfg: Config, brightness: float = 0.0, contrast: float = 0.0,
                          shadow: bool = False, shape: str = "random",
                          center: Optional[Tuple[float, float]] = None) -> Tuple[Page, float]:
    """brightness shifts every pixel by a share of the 0-255 range; contrast scales the distance from mid-gray.
    shape is "random" or one of SHADOW_SHAPES. center (x, y as page fractions) places the shadow near a known
    field location instead of the centre of the ink."""
    img = _u8(img)
    if shadow:
        return _shadow(img, rng, center, shape), dpi
    v = np.arange(256, dtype=np.float32)
    lut = np.clip((v - 127.5) * (1 + contrast) + 127.5 + 255 * brightness, 0, 255).astype(np.uint8)
    return cv2.LUT(img, lut), dpi


def _fax(gray: np.ndarray, dpi: float, rng, cfg: Config) -> Tuple[np.ndarray, float]:
    if dpi > cfg.fax_dpi * 1.02:
        s = cfg.fax_dpi / dpi
        gray = cv2.resize(gray, (max(1, round(gray.shape[1] * s)), max(1, round(gray.shape[0] * s))),
                          interpolation=cv2.INTER_AREA)
        dpi = float(cfg.fax_dpi)
    h, w = gray.shape
    noisy = gray.astype(np.int16) + rng.normal(0, 14, gray.shape).astype(np.int16)   # ragged edges after thresholding
    f = np.where(noisy >= cfg.bw_threshold, 255, 0).astype(np.uint8)
    per_page = (h / dpi) / 11.0                                   # artifact counts scale with page length
    px = max(1.0, dpi / 200.0)                                    # artifact sizes scale with resolution
    n = lambda base: max(1, int(round(base * per_page)))
    lo, hi = int(0.03 * h), max(int(0.03 * h) + 1, int(0.97 * h))
    for y in rng.integers(lo, hi, n(7)):                          # black scan lines
        f[y:y + int(rng.integers(1, 3) * px), :] = 0
    for y in rng.integers(lo, hi, n(5)):                          # white dropout lines
        f[y:y + int(rng.integers(2, 5) * px), :] = 255
    for y in rng.integers(lo, hi, n(3)):                          # one row repeated: line smear
        f[y:y + int(rng.integers(6, 12) * px), :] = f[y, :]
    for y in rng.integers(lo, hi, n(4)):                          # sync slip: a band shifted sideways
        k = int(rng.integers(8, 20) * px)
        f[y:y + k, :] = np.roll(f[y:y + k, :], int(rng.integers(4, 12) * px), axis=1)
    x = int(rng.uniform(0.15, 0.85) * w)                          # dirt on the scanner glass
    f[:, x:x + max(1, int(2 * px))] = 0
    f[rng.random(f.shape, dtype=np.float32) < 0.0015] = 0         # speckle
    return f > 127, dpi


def p_color_depth(img: Page, dpi: float, rng, cfg: Config, mode: str) -> Tuple[Page, float]:
    g = _gray(img)
    if mode == "gray":
        return g, dpi
    if mode == "bw":
        return g >= cfg.bw_threshold, dpi
    if mode == "fax":
        return _fax(g, dpi, rng, cfg)
    raise ValueError(f"unknown color_depth mode: {mode}")


def _text_mask(text: str, width_px: float, max_height_px: float, font_path: Optional[str]) -> np.ndarray:
    """uint8 mask of the text, about width_px wide. Uses Pillow's built-in scalable font unless a .ttf is given."""
    def load(size: int):
        return ImageFont.truetype(font_path, size) if font_path else ImageFont.load_default(size=size)
    try:
        l, t, r, b = load(200).getbbox(text)
        size = max(8, int(200 * min(width_px / max(1, r - l), max_height_px / max(1, b - t))))
        font = load(size)
        l, t, r, b = font.getbbox(text)
        im = Image.new("L", (r - l + 8, b - t + 8), 0)
        ImageDraw.Draw(im).text((4 - l, 4 - t), text, fill=255, font=font)
        mask = np.asarray(im)
        bold = max(1, size // 28)                                  # thicken the strokes a little
        return cv2.dilate(mask, np.ones((bold, bold), np.uint8))
    except (TypeError, OSError, AttributeError):
        # Pillow older than 10.1 has no scalable built-in font: fall back to OpenCV's stroke font
        face = cv2.FONT_HERSHEY_DUPLEX
        (tw, th), _ = cv2.getTextSize(text, face, 1.0, 2)
        fs = min(width_px / tw, max_height_px / th)
        thick = max(2, int(fs * 2.2))
        (tw, th), base = cv2.getTextSize(text, face, fs, thick)
        mask = np.zeros((th + base + 8, tw + 8), np.uint8)
        cv2.putText(mask, text, (4, th + 4), face, fs, 255, thick, cv2.LINE_AA)
        return mask


def p_watermark(img: Page, dpi: float, rng, cfg: Config, opacity: float, tiled: bool = False,
                text: Optional[str] = None) -> Tuple[Page, float]:
    img = _u8(img)
    h, w = img.shape[:2]
    text = text or cfg.watermark_text
    if not tiled:
        # one line along the page diagonal, reading upward to the right
        angle = math.degrees(math.atan2(h, w))
        tm = _text_mask(text, 0.72 * math.hypot(w, h), 0.16 * min(w, h), cfg.watermark_font)
        th, tw = tm.shape
        bh, bw = max(h, th), max(w, tw)                              # the unrotated line can be wider than the page
        big = np.zeros((bh, bw), np.uint8)
        oy, ox = (bh - th) // 2, (bw - tw) // 2
        big[oy:oy + th, ox:ox + tw] = tm
        m = cv2.getRotationMatrix2D((bw / 2, bh / 2), angle, 1.0)
        m[0, 2] += w / 2 - bw / 2
        m[1, 2] += h / 2 - bh / 2
        layer = cv2.warpAffine(big, m, (w, h), flags=cv2.INTER_LINEAR)
    else:
        # the text repeated in staggered rows across the whole page, tilted 30 degrees
        tm = _text_mask(text, 0.34 * w, 0.05 * min(w, h), cfg.watermark_font)
        th, tw = tm.shape
        px, py = int(tw * 1.45), int(max(th * 4.0, 0.085 * h))
        cell = np.zeros((2 * py, px), np.uint8)
        cell[(py - th) // 2:(py - th) // 2 + th, (px - tw) // 2:(px - tw) // 2 + tw] = tm
        row2 = np.roll(cell[:py], px // 2, axis=1)
        cell[py:] = row2
        d = int(math.hypot(w, h)) + 2
        canvas = np.tile(cell, (d // (2 * py) + 1, d // px + 1))[:d, :d]
        m = cv2.getRotationMatrix2D((d / 2, d / 2), 30.0, 1.0)
        m[0, 2] += w / 2 - d / 2
        m[1, 2] += h / 2 - d / 2
        layer = cv2.warpAffine(canvas, m, (w, h), flags=cv2.INTER_LINEAR)
    a = cv2.convertScaleAbs(layer, alpha=float(opacity))            # per-pixel alpha, 0..255
    ink = float(cfg.watermark_gray)
    if img.ndim == 3:
        a = cv2.merge([a] * 3)
    if cfg.watermark_blend == "multiply":                           # darkens the paper, leaves dark print as it is
        keep = 255 - cv2.convertScaleAbs(a, alpha=1 - ink / 255)
        return cv2.multiply(img, keep, scale=1 / 255), dpi
    out = cv2.multiply(img, 255 - a, scale=1 / 255)                 # alpha-over: the mark sits on top of the print
    return cv2.add(out, cv2.convertScaleAbs(a, alpha=ink / 255)), dpi


def p_control(img: Page, dpi: float, rng, cfg: Config) -> Tuple[Page, float]:
    return img, dpi


PERTURBATIONS = {
    "control": p_control,
    "resolution": p_resolution,
    "skew_rotation": p_skew_rotation,
    "perspective": p_perspective,
    "brightness_contrast": p_brightness_contrast,
    "color_depth": p_color_depth,
    "watermark": p_watermark,
}


def iter_cases(perturbations: Optional[Sequence[str]] = None, levels: Optional[Sequence[int]] = None,
               variants: Optional[Sequence[str]] = None) -> Iterator[Tuple[str, int, str, Dict[str, Any]]]:
    """Yield (perturbation, level, variant, params) for the selected part of SPEC."""
    for name in (perturbations or SPEC.keys()):
        if name not in SPEC:
            raise KeyError(f"unknown perturbation '{name}'. Known: {', '.join(SPEC)}")
        for level in sorted(SPEC[name]):
            if levels and level not in levels:
                continue
            for variant, params in SPEC[name][level]:
                if variants and variant not in variants:
                    continue
                yield name, level, variant, params


# --------------------------------------------------------------------------- reading

def _pil_to_page(im: Image.Image) -> np.ndarray:
    """Any Pillow image -> BGR uint8, transparency flattened onto white."""
    if im.mode in ("I;16", "I;16L", "I;16B", "I", "F"):
        a = np.asarray(im).astype(np.float32)
        im = Image.fromarray((a / max(1.0, float(a.max())) * 255).astype(np.uint8))
    if im.mode in ("RGBA", "LA", "PA") or (im.mode == "P" and "transparency" in im.info):
        rgba = im.convert("RGBA")
        white = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        im = Image.alpha_composite(white, rgba)
    return cv2.cvtColor(np.asarray(im.convert("RGB")), cv2.COLOR_RGB2BGR)


def _rasterize_pdf(data: bytes, dpi: int, max_pages: Optional[int]) -> List[np.ndarray]:
    try:
        import pypdfium2 as pdfium
        pdf = pdfium.PdfDocument(data)
        try:
            n = len(pdf) if max_pages is None else min(len(pdf), max_pages)
            scale = dpi / 72 * (1 - 1e-9)        # pdfium rounds the bitmap size up; avoids a stray extra pixel row
            return [_pil_to_page(pdf[i].render(scale=scale).to_pil()) for i in range(n)]
        finally:
            pdf.close()
    except ImportError:
        pass
    try:
        try:
            import pymupdf
        except ImportError:
            import fitz as pymupdf
        doc = pymupdf.open(stream=data, filetype="pdf")
        try:
            n = doc.page_count if max_pages is None else min(doc.page_count, max_pages)
            pages = []
            for i in range(n):
                pix = doc[i].get_pixmap(dpi=dpi, alpha=False)
                arr = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, pix.n)
                pages.append(cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR if pix.n == 1 else cv2.COLOR_RGB2BGR))
            return pages
        finally:
            doc.close()
    except ImportError:
        pass
    try:
        from pdf2image import convert_from_bytes
    except ImportError:
        raise ImportError("PDF input needs one of: pypdfium2, PyMuPDF, or pdf2image (with poppler)")
    return [_pil_to_page(p) for p in convert_from_bytes(data, dpi=dpi, last_page=max_pages)]


@dataclass
class Document:
    pages: List[np.ndarray]     # BGR uint8
    dpi: float
    dpi_origin: str             # render | metadata | estimated | config
    kind: str                   # pdf | image
    ext: str                    # source extension without the dot, lower case


def load_document(data: bytes, filename: str, cfg: Config = Config()) -> Document:
    ext = os.path.splitext(filename)[1].lower().lstrip(".")
    if data[:1024].lstrip().startswith(b"%PDF") or ext == "pdf":
        return Document(_rasterize_pdf(data, cfg.pdf_render_dpi, cfg.max_pages), float(cfg.pdf_render_dpi),
                        "render", "pdf", "pdf")
    im = Image.open(io.BytesIO(data))
    dpi_meta = im.info.get("dpi")
    pages = []
    for i, frame in enumerate(ImageSequence.Iterator(im)):
        if cfg.max_pages is not None and i >= cfg.max_pages:
            break
        pages.append(_pil_to_page(ImageOps.exif_transpose(frame)))       # honour the camera orientation tag
    h, w = pages[0].shape[:2]
    if cfg.image_dpi:
        dpi, origin = float(cfg.image_dpi), "config"
    else:
        try:
            meta = float(dpi_meta[0]) if dpi_meta else 0.0
        except (TypeError, ValueError, ZeroDivisionError):
            meta = 0.0
        if 100 <= meta <= 2400:                      # 72 and 96 are placeholders far more often than scan settings
            dpi, origin = meta, "metadata"
        else:
            dpi, origin = max(w, h) / cfg.assumed_long_side_in, "estimated"
    return Document(pages, dpi, origin, "image", ext or "png")


# --------------------------------------------------------------------------- writing

class _PdfWriter:
    """Minimal PDF 1.4 writer: one full-page image per page, pages added one at a time."""

    def __init__(self, codec: str = "flate", jpeg_quality: int = 95):
        self.codec, self.q = codec, jpeg_quality
        self.objs: List[bytes] = []           # objects 3.. ; 1 = catalog, 2 = page tree
        self.page_ids: List[int] = []

    def _add(self, body: bytes) -> int:
        self.objs.append(body)
        return len(self.objs) + 2

    def add_page(self, img: Page, dpi: float) -> None:
        h, w = img.shape[:2]
        wpt, hpt = w * 72.0 / dpi, h * 72.0 / dpi
        if img.dtype == bool:                                         # 1-bit: 0 = black, 1 = white, rows byte-aligned
            cs, bpc, flt = b"/DeviceGray", 1, b"/FlateDecode"
            payload = zlib.compress(np.packbits(img, axis=1).tobytes(), 6)
        else:
            cs, bpc = (b"/DeviceGray" if img.ndim == 2 else b"/DeviceRGB"), 8
            if self.codec == "jpeg":
                ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(self.q)])
                if not ok:
                    raise RuntimeError("JPEG encoding failed")
                flt, payload = b"/DCTDecode", buf.tobytes()
            else:
                raw = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                flt, payload = b"/FlateDecode", zlib.compress(np.ascontiguousarray(raw).tobytes(), 6)
        image_id = self._add(b"<< /Type /XObject /Subtype /Image /Width %d /Height %d /ColorSpace %s "
                             b"/BitsPerComponent %d /Filter %s /Length %d >>\nstream\n" % (w, h, cs, bpc, flt, len(payload))
                             + payload + b"\nendstream")
        content = b"q %.4f 0 0 %.4f 0 0 cm /Im0 Do Q" % (wpt, hpt)
        content_id = self._add(b"<< /Length %d >>\nstream\n" % len(content) + content + b"\nendstream")
        self.page_ids.append(self._add(
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 %.4f %.4f] /Resources << /XObject << /Im0 %d 0 R >> >> "
            b"/Contents %d 0 R >>" % (wpt, hpt, image_id, content_id)))

    def finish(self) -> bytes:
        kids = b" ".join(b"%d 0 R" % i for i in self.page_ids)
        objs = [b"<< /Type /Catalog /Pages 2 0 R >>",
                b"<< /Type /Pages /Kids [%s] /Count %d >>" % (kids, len(self.page_ids))] + self.objs
        out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
        offsets = []
        for i, body in enumerate(objs, 1):
            offsets.append(len(out))
            out += b"%d 0 obj\n" % i + body + b"\nendobj\n"
        xref = len(out)
        out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1)
        out += b"".join(b"%010d 00000 n \n" % o for o in offsets)
        out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objs) + 1, xref)
        return bytes(out)


def _to_pil(img: Page) -> Image.Image:
    if img.dtype == bool:
        return Image.fromarray(img)                                    # mode "1"
    return Image.fromarray(img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2RGB))


def _encode_image(img: Page, dpi: float, fmt: str, cfg: Config) -> Tuple[str, bytes]:
    """One page -> (extension, bytes). A 1-bit page headed for JPEG is written as PNG, since JPEG cannot hold 1-bit."""
    buf = io.BytesIO()
    d = (float(dpi), float(dpi))
    if fmt == "jpg" and img.dtype != bool:
        _to_pil(img).save(buf, "JPEG", quality=cfg.jpeg_quality, subsampling=0, dpi=d)
        return "jpg", buf.getvalue()
    _to_pil(img).save(buf, "PNG", compress_level=3, dpi=d)
    return "png", buf.getvalue()


def resolve_format(kind: str, ext: str, cfg: Config) -> str:
    fmt = cfg.out_format.lower().lstrip(".")
    fmt = {"jpeg": "jpg", "tif": "tiff"}.get(fmt, fmt)
    if fmt == "auto":
        return "pdf" if kind == "pdf" else "png"
    if fmt == "same":
        if kind == "pdf":
            return "pdf"
        return {"jpg": "jpg", "jpeg": "jpg", "tif": "tiff", "tiff": "tiff"}.get(ext, "png")
    if fmt not in ("pdf", "png", "jpg", "tiff"):
        raise ValueError(f"out_format must be auto, same, pdf, png, jpg or tiff, not '{cfg.out_format}'")
    return fmt


# --------------------------------------------------------------------------- pipeline

@dataclass
class Result:
    output_path: Optional[str]      # None for skipped or failed cases
    data: Optional[bytes]
    meta: Dict[str, Any]            # one manifest row, keys = MANIFEST_COLUMNS


def perturb_document(data: bytes, source_path: str, cfg: Config = Config(),
                     perturbations: Optional[Sequence[str]] = None, levels: Optional[Sequence[int]] = None,
                     variants: Optional[Sequence[str]] = None) -> Iterator[Result]:
    """Yield every selected perturbed copy of one document.

    A multi-page output in PNG or JPEG becomes one file per page (suffix _p001, _p002, ...);
    PDF and TIFF keep all pages in one file.
    """
    doc = load_document(data, source_path, cfg)
    fmt = resolve_format(doc.kind, doc.ext, cfg)
    folder, base = os.path.split(source_path)
    stem = os.path.splitext(base)[0]

    cases = list(iter_cases(perturbations, levels, variants))
    if cfg.include_control:
        cases.insert(0, ("control", 0, "rasterized", {}))
    for name, level, variant, params in cases:
        meta = {"source_path": source_path, "output_path": "", "perturbation": name, "level": int(level),
                "variant": variant, "params": json.dumps(params, sort_keys=True), "pages": len(doc.pages),
                "source_dpi": round(doc.dpi, 1), "source_dpi_origin": doc.dpi_origin, "output_dpi": float("nan"),
                "output_format": fmt, "seed": int(cfg.seed), "status": "ok"}
        out_stem = os.path.join(folder, f"{stem}__{name}_L{level}_{variant}")
        try:
            fn = PERTURBATIONS[name]
            pdf = _PdfWriter(cfg.pdf_codec, cfg.jpeg_quality) if fmt == "pdf" else None
            encoded: List[Tuple[str, bytes]] = []
            frames: List[Image.Image] = []
            out_dpi = doc.dpi
            for i, page in enumerate(doc.pages):
                rng = _rng(cfg.seed, source_path, name, level, variant, i)
                img, out_dpi = fn(page, doc.dpi, rng, cfg, **params)
                if pdf is not None:
                    pdf.add_page(img, out_dpi)             # compressed at once, so memory stays near one page
                elif fmt == "tiff":
                    frames.append(_to_pil(img))
                else:
                    encoded.append(_encode_image(img, out_dpi, fmt, cfg))
            meta["output_dpi"] = round(float(out_dpi), 1)
            if pdf is not None:
                outputs = [(out_stem + ".pdf", pdf.finish())]
            elif fmt == "tiff":
                buf = io.BytesIO()
                frames[0].save(buf, "TIFF", save_all=True, append_images=frames[1:], compression="tiff_lzw",
                               dpi=(float(out_dpi), float(out_dpi)))
                outputs = [(out_stem + ".tiff", buf.getvalue())]
            elif len(encoded) == 1:
                outputs = [(f"{out_stem}.{encoded[0][0]}", encoded[0][1])]
            else:
                outputs = [(f"{out_stem}_p{i + 1:03d}.{e}", b) for i, (e, b) in enumerate(encoded)]
        except Skip as why:
            yield Result(None, None, dict(meta, status=f"skipped: {why}"))
            continue
        except Exception as err:                          # one failing case must not stop the other cases
            yield Result(None, None, dict(meta, status=f"error: {type(err).__name__}: {err}"))
            continue
        for path, blob in outputs:
            yield Result(path, blob, dict(meta, output_path=path, output_format=os.path.splitext(path)[1].lstrip(".")))


def failure_row(source_path: str, cfg: Config, err: Exception) -> Dict[str, Any]:
    """Manifest row for a document that could not be read at all."""
    return {"source_path": source_path, "output_path": "", "perturbation": "", "level": 0, "variant": "",
            "params": "{}", "pages": 0, "source_dpi": float("nan"), "source_dpi_origin": "",
            "output_dpi": float("nan"), "output_format": "", "seed": int(cfg.seed),
            "status": f"error: {type(err).__name__}: {err}"}


def _main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description="Write perturbed copies of one document into a folder.")
    ap.add_argument("source")
    ap.add_argument("out_dir")
    ap.add_argument("--perturbations", nargs="*", choices=list(SPEC))
    ap.add_argument("--levels", nargs="*", type=int, choices=[1, 2, 3])
    ap.add_argument("--out-format", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    cfg = Config(seed=args.seed, out_format=args.out_format)
    with open(args.source, "rb") as fh:
        data = fh.read()
    rows = []
    for res in perturb_document(data, os.path.basename(args.source), cfg, args.perturbations, args.levels):
        if res.data is not None:
            with open(os.path.join(args.out_dir, res.output_path), "wb") as fh:
                fh.write(res.data)
        rows.append(res.meta)
        print(f"{res.meta['status']:<8} {res.meta['perturbation']} L{res.meta['level']} {res.meta['variant']}"
              f" -> {res.output_path or '-'}")
    with open(os.path.join(args.out_dir, "manifest.json"), "w") as fh:
        json.dump(rows, fh, indent=1)


if __name__ == "__main__":
    _main()
