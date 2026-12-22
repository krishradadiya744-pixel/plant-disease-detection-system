"""
feature_extractor.py
--------------------
Computer-vision feature extraction and diagnostic visualization module for
LeafGuard AI (Plant Disease Detection System).

Uses only Pillow + NumPy (+ optional SciPy for fast morphological hole-filling
and connected-component labeling), avoiding OpenCV DLL/platform issues.

Pipeline for every input leaf image:
1. Normalize & resize to 256 x 256 RGB.
2. Two-stage leaf segmentation (border-background distance + vegetation cue + hole filling).
3. Color-space conversion (RGB -> HSV) & agronomic vegetation indices (ExG, ExR, NGRDI, VARI).
4. Pathology pixel-ratio profiling (healthy green, chlorotic yellow, necrotic brown,
   dark/black blight, powdery white, rust orange-red, gray spot centers).
5. Lesion / spot morphology analysis (severity %, connected spot count, mean/max area,
   aspect ratio / elongation).
6. Texture & edge features (Sobel gradient magnitude, Laplacian roughness, entropy,
   local block contrast).
7. Diagnostic visual overlays for the Streamlit UI.
"""

from __future__ import annotations

from collections import deque
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image, ImageFilter

try:
    from scipy import ndimage as _ndi  # type: ignore

    HAS_SCIPY = True
except Exception:
    _ndi = None
    HAS_SCIPY = False


IMAGE_SIZE = 256


# ---------------------------------------------------------------------------
# 1. Image Preprocessing & Color-Space Helpers
# ---------------------------------------------------------------------------

def preprocess_image(image: Image.Image, size: int = IMAGE_SIZE) -> np.ndarray:
    """Convert any PIL image (RGB, RGBA, L, P) into a normalized float32 RGB array in [0, 1]."""
    rgb = image.convert("RGB")
    if rgb.size != (size, size):
        rgb = rgb.resize((size, size), Image.Resampling.BICUBIC)
    arr = np.asarray(rgb, dtype=np.float32) / 255.0
    return arr


def rgb_to_hsv(rgb: np.ndarray) -> np.ndarray:
    """
    Vectorized RGB -> HSV conversion.
    Returns float32 array with:
      H in [0, 360) degrees
      S in [0, 1]
      V in [0, 1]
    """
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    delta = cmax - cmin

    # Hue calculation
    hue = np.zeros_like(cmax, dtype=np.float32)
    nonzero = delta > 1e-6
    r_mask = nonzero & (cmax == r)
    g_mask = nonzero & (cmax == g)
    b_mask = nonzero & (cmax == b)

    hue[r_mask] = 60.0 * (((g[r_mask] - b[r_mask]) / delta[r_mask]) % 6.0)
    hue[g_mask] = 60.0 * (((b[g_mask] - r[g_mask]) / delta[g_mask]) + 2.0)
    hue[b_mask] = 60.0 * (((r[b_mask] - g[b_mask]) / delta[b_mask]) + 4.0)

    # Saturation & Value
    sat = np.zeros_like(cmax, dtype=np.float32)
    v_nonzero = cmax > 1e-6
    sat[v_nonzero] = delta[v_nonzero] / cmax[v_nonzero]
    val = cmax

    return np.stack([hue, sat, val], axis=-1)


# ---------------------------------------------------------------------------
# 2. Pure-NumPy Fallback Morphological Helpers (used only if SciPy unavailable)
# ---------------------------------------------------------------------------

def _simple_binary_fill_holes(mask: np.ndarray) -> np.ndarray:
    """Fill enclosed holes inside a binary mask via border flood-fill."""
    if HAS_SCIPY:
        return _ndi.binary_fill_holes(mask)

    h, w = mask.shape
    visited = np.zeros((h, w), dtype=bool)
    queue: deque[Tuple[int, int]] = deque()

    # Seed from border background pixels
    for x in range(w):
        if not mask[0, x] and not visited[0, x]:
            visited[0, x] = True
            queue.append((0, x))
        if not mask[h - 1, x] and not visited[h - 1, x]:
            visited[h - 1, x] = True
            queue.append((h - 1, x))
    for y in range(h):
        if not mask[y, 0] and not visited[y, 0]:
            visited[y, 0] = True
            queue.append((y, 0))
        if not mask[y, w - 1] and not visited[y, w - 1]:
            visited[y, w - 1] = True
            queue.append((y, w - 1))

    while queue:
        cy, cx = queue.popleft()
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            ny, nx = cy + dy, cx + dx
            if 0 <= ny < h and 0 <= nx < w and not visited[ny, nx] and not mask[ny, nx]:
                visited[ny, nx] = True
                queue.append((ny, nx))

    return ~visited


def _label_components(mask: np.ndarray) -> Tuple[np.ndarray, int]:
    """Label 8-connected components in a binary mask."""
    if HAS_SCIPY:
        structure = np.ones((3, 3), dtype=int)
        return _ndi.label(mask, structure=structure)

    h, w = mask.shape
    labels = np.zeros((h, w), dtype=np.int32)
    current = 0
    for y in range(h):
        for x in range(w):
            if mask[y, x] and labels[y, x] == 0:
                current += 1
                queue: deque[Tuple[int, int]] = deque([(y, x)])
                labels[y, x] = current
                while queue:
                    cy, cx = queue.popleft()
                    for dy in (-1, 0, 1):
                        for dx in (-1, 0, 1):
                            if dy == 0 and dx == 0:
                                continue
                            ny, nx = cy + dy, cx + dx
                            if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and labels[ny, nx] == 0:
                                labels[ny, nx] = current
                                queue.append((ny, nx))
    return labels, current


def _keep_largest_component(mask: np.ndarray) -> np.ndarray:
    """Retain the largest connected component(s) to eliminate tiny background speckles."""
    labels, num = _label_components(mask)
    if num <= 1:
        return mask
    counts = np.bincount(labels.ravel())
    counts[0] = 0
    max_count = counts.max()
    # Keep components at least 20% of the main leaf (handles slightly split leaflets)
    keep_ids = np.where(counts >= max(max_count * 0.20, 100))[0]
    return np.isin(labels, keep_ids)


# ---------------------------------------------------------------------------
# 3. Two-Stage Leaf Segmentation
# ---------------------------------------------------------------------------

def segment_leaf(rgb: np.ndarray, hsv: np.ndarray | None = None) -> np.ndarray:
    """
    Segment the plant leaf from its background while preserving diseased regions
    (dark blight, white powdery mildew, yellow chlorosis, orange rust spots).
    """
    if hsv is None:
        hsv = rgb_to_hsv(rgb)

    h, w, _ = rgb.shape
    border = max(8, min(h, w) // 18)

    # Gather outer border pixels to estimate the studio/field background color
    border_pixels = np.concatenate([
        rgb[:border, :, :].reshape(-1, 3),
        rgb[-border:, :, :].reshape(-1, 3),
        rgb[:, :border, :].reshape(-1, 3),
        rgb[:, -border:, :].reshape(-1, 3),
    ], axis=0)
    bg_median = np.median(border_pixels, axis=0)
    bg_std = np.std(border_pixels, axis=0).mean()

    # Stage 1: Color distance from estimated background
    dist_bg = np.linalg.norm(rgb - bg_median[None, None, :], axis=-1)
    dist_thresh = float(np.clip(0.11 + 1.25 * bg_std, 0.11, 0.26))
    fg_dist = dist_bg > dist_thresh

    # Stage 2: Botanical color cue (Excess Green + yellow-green saturation)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    exg = 2.0 * g - r - b
    hue, sat, val = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    fg_plant = ((exg > 0.06) & (sat > 0.14)) | ((hue >= 35) & (hue <= 165) & (sat > 0.22) & (val > 0.12))

    raw_mask = fg_dist | fg_plant

    # Clean noise gently via Pillow morphological filter (max then min = closing)
    pil_mask = Image.fromarray((raw_mask.astype(np.uint8) * 255), mode="L")
    pil_mask = pil_mask.filter(ImageFilter.MaxFilter(5)).filter(ImageFilter.MinFilter(5))
    mask = np.asarray(pil_mask) > 127

    # Keep main leaf and fill interior holes (crucial for white mildew & black rot spots)
    mask = _keep_largest_component(mask)
    mask = _simple_binary_fill_holes(mask)

    # Safety fallback if an extreme close-up fills the whole frame or segmentation is tiny
    leaf_frac = float(mask.mean())
    if leaf_frac < 0.04:
        mask = np.ones((h, w), dtype=bool)

    return mask


# ---------------------------------------------------------------------------
# 4. Pathology Pixel Masks & Lesion Analysis
# ---------------------------------------------------------------------------

def compute_pathology_masks(
    rgb: np.ndarray,
    hsv: np.ndarray,
    leaf_mask: np.ndarray,
    sensitivity: float = 1.0,
) -> Dict[str, np.ndarray]:
    """
    Classify every pixel inside the leaf blade into agronomic health / symptom bands.
    Higher `sensitivity` (> 1.0) detects milder early-stage discoloration.
    """
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    hue, sat, val = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    exg = 2.0 * g - r - b

    s = float(np.clip(sensitivity, 0.6, 1.5))

    # Healthy green foliage
    healthy_green = leaf_mask & (hue >= 74) & (hue <= 162) & (sat >= 0.20) & (val >= 0.16) & (exg >= 0.06 / s)

    # Chlorotic yellow tissue (TYLCV, halos around Early Blight / Bacterial Spot)
    yellow_mask = leaf_mask & (hue >= 36) & (hue < 74) & (sat >= 0.26) & (val >= 0.28)

    # Rust orange-red pustules (Corn Common Rust)
    rust_mask = leaf_mask & (hue >= 6) & (hue < 34) & (sat >= 0.42) & (val >= 0.28) & (r > g * 1.18)

    # Severe dark / black necrotic blotches (Late Blight, Black Rot rims, Apple Scab, Bacterial Spot)
    dark_mask = leaf_mask & (val < 0.26 * min(1.18, s))

    # Chalky white / light gray powdery patches (Powdery Mildew)
    powdery_white_mask = leaf_mask & (sat < 0.22 * min(1.25, s)) & (val > 0.60 / min(1.12, s))

    # Necrotic brown / tan tissue (Early Blight, Northern Leaf Blight, Black Rot centers)
    brown_mask = (
        leaf_mask
        & ~dark_mask
        & ~rust_mask
        & ~yellow_mask
        & (
            ((hue >= 14) & (hue < 48) & (sat >= 0.14) & (val >= 0.18) & (val <= 0.78))
            | ((r >= g * 0.96) & (g >= b * 0.95) & (val >= 0.18) & (val <= 0.72) & (exg < 0.04))
        )
    )

    # Combined diseased / stressed mask inside the leaf
    diseased_mask = leaf_mask & (
        yellow_mask | rust_mask | dark_mask | powdery_white_mask | brown_mask | (~healthy_green & (exg < 0.03))
    )

    # Small pale-gray spot centers surrounded by dark rims (Septoria hallmark)
    gray_center_mask = leaf_mask & (sat < 0.18) & (val >= 0.45) & (val <= 0.88)

    return {
        "healthy_green": healthy_green,
        "yellow": yellow_mask,
        "rust": rust_mask,
        "dark": dark_mask,
        "powdery_white": powdery_white_mask,
        "brown": brown_mask,
        "gray_center": gray_center_mask,
        "diseased": diseased_mask,
    }


def _lesion_morphology_stats(lesion_mask: np.ndarray, leaf_area: float) -> Dict[str, float]:
    """Compute connected-component lesion count, sizes, and average elongation."""
    # Downsample slightly for speed if SciPy is missing
    work = lesion_mask[::2, ::2] if not HAS_SCIPY else lesion_mask
    scale_factor = 4.0 if not HAS_SCIPY else 1.0

    labels, num = _label_components(work)
    if num == 0:
        return {
            "lesion_count": 0.0,
            "mean_lesion_area_pct": 0.0,
            "max_lesion_area_pct": 0.0,
            "mean_lesion_aspect": 1.0,
            "lesion_edge_density": 0.0,
        }

    min_px = 12 if HAS_SCIPY else 4
    areas: List[float] = []
    aspects: List[float] = []

    counts = np.bincount(labels.ravel())
    for cid in range(1, num + 1):
        px = counts[cid]
        if px < min_px:
            continue
        ys, xs = np.where(labels == cid)
        h_box = max(1, int(ys.max() - ys.min() + 1))
        w_box = max(1, int(xs.max() - xs.min() + 1))
        aspect = max(h_box / w_box, w_box / h_box)
        areas.append(float(px) * scale_factor)
        aspects.append(float(aspect))

    if not areas:
        return {
            "lesion_count": 0.0,
            "mean_lesion_area_pct": 0.0,
            "max_lesion_area_pct": 0.0,
            "mean_lesion_aspect": 1.0,
            "lesion_edge_density": 0.0,
        }

    area_pcts = [100.0 * a / max(leaf_area, 1.0) for a in areas]
    # Lesion boundary ratio (high when many small spots like Septoria or Bacterial Spot)
    lm = lesion_mask.astype(np.int8)
    edge_px = (
        np.abs(np.diff(lm, axis=0)).sum()
        + np.abs(np.diff(lm, axis=1)).sum()
    )
    edge_density = float(edge_px) / max(leaf_area, 1.0)

    return {
        "lesion_count": float(len(areas)),
        "mean_lesion_area_pct": float(np.mean(area_pcts)),
        "max_lesion_area_pct": float(np.max(area_pcts)),
        "mean_lesion_aspect": float(np.mean(aspects)),
        "lesion_edge_density": edge_density,
    }


# ---------------------------------------------------------------------------
# 5. Texture & Vegetation-Index Feature Extraction
# ---------------------------------------------------------------------------

def _texture_features(gray: np.ndarray, leaf_mask: np.ndarray) -> Dict[str, float]:
    """Compute Sobel gradient magnitude, Laplacian variance, entropy, and block contrast."""
    # Sobel gradients
    gx = np.zeros_like(gray)
    gy = np.zeros_like(gray)
    gx[1:-1, 1:-1] = (
        (gray[:-2, 2:] + 2 * gray[1:-1, 2:] + gray[2:, 2:])
        - (gray[:-2, :-2] + 2 * gray[1:-1, :-2] + gray[2:, :-2])
    )
    gy[1:-1, 1:-1] = (
        (gray[2:, :-2] + 2 * gray[2:, 1:-1] + gray[2:, 2:])
        - (gray[:-2, :-2] + 2 * gray[:-2, 1:-1] + gray[:-2, 2:])
    )
    grad_mag = np.sqrt(gx * gx + gy * gy)

    # Discrete Laplacian operator (measures sharpness / spotting roughness)
    lap = np.zeros_like(gray)
    lap[1:-1, 1:-1] = (
        gray[:-2, 1:-1] + gray[2:, 1:-1] + gray[1:-1, :-2] + gray[1:-1, 2:] - 4.0 * gray[1:-1, 1:-1]
    )

    leaf_vals = gray[leaf_mask]
    g_vals = grad_mag[leaf_mask]
    l_vals = lap[leaf_mask]

    # Grayscale Shannon entropy on leaf pixels
    hist, _ = np.histogram(leaf_vals, bins=32, range=(0.0, 1.0))
    probs = hist[hist > 0].astype(np.float64)
    probs /= probs.sum()
    entropy = float(-np.sum(probs * np.log2(probs)))

    # Local 8x8 block contrast inside leaf region
    bs = 8
    h, w = gray.shape
    block_stds = []
    for y in range(0, h - bs + 1, bs):
        for x in range(0, w - bs + 1, bs):
            m_blk = leaf_mask[y:y + bs, x:x + bs]
            if m_blk.mean() > 0.6:
                block_stds.append(float(np.std(gray[y:y + bs, x:x + bs][m_blk])))
    local_contrast = float(np.mean(block_stds)) if block_stds else float(np.std(leaf_vals))

    return {
        "gray_mean": float(np.mean(leaf_vals)),
        "gray_std": float(np.std(leaf_vals)),
        "gray_entropy": entropy,
        "sobel_mean": float(np.mean(g_vals)),
        "sobel_std": float(np.std(g_vals)),
        "laplacian_var": float(np.var(l_vals)),
        "local_contrast": local_contrast,
    }


def extract_leaf_features(
    image: Image.Image,
    sensitivity: float = 1.0,
) -> Tuple[Dict[str, float], Dict[str, np.ndarray]]:
    """
    Extract a rich, interpretable feature dictionary from a leaf PIL image.

    Returns
    -------
    features : dict[str, float]
        Flat dictionary of 40 numerical features used for ML training & inference.
    context : dict[str, np.ndarray]
        Intermediate arrays (rgb, hsv, leaf_mask, pathology masks) for visualization.
    """
    rgb = preprocess_image(image, IMAGE_SIZE)
    hsv = rgb_to_hsv(rgb)
    leaf_mask = segment_leaf(rgb, hsv)
    masks = compute_pathology_masks(rgb, hsv, leaf_mask, sensitivity=sensitivity)

    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    hue, sat, val = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    leaf_area = float(max(leaf_mask.sum(), 1))

    # Leaf shape aspect ratio (helps separate narrow Corn blades vs broad Grape/Tomato leaves)
    ys, xs = np.where(leaf_mask)
    bbox_h = float(max(1, ys.max() - ys.min() + 1))
    bbox_w = float(max(1, xs.max() - xs.min() + 1))
    leaf_aspect_ratio = bbox_h / bbox_w
    leaf_solidity = leaf_area / max(bbox_h * bbox_w, 1.0)

    # Agronomic vegetation indices on leaf pixels
    rl, gl, bl = r[leaf_mask], g[leaf_mask], b[leaf_mask]
    denom_ngrdi = np.maximum(gl + rl, 1e-5)
    denom_vari = np.maximum(gl + rl - bl, 1e-5)

    exg_vals = 2.0 * gl - rl - bl
    exr_vals = 1.4 * rl - gl
    ngrdi_vals = (gl - rl) / denom_ngrdi
    vari_vals = np.clip((gl - rl) / denom_vari, -2.0, 2.0)

    # Color ratios inside leaf
    healthy_ratio = float(masks["healthy_green"].sum()) / leaf_area
    yellow_ratio = float(masks["yellow"].sum()) / leaf_area
    rust_ratio = float(masks["rust"].sum()) / leaf_area
    dark_ratio = float(masks["dark"].sum()) / leaf_area
    powdery_ratio = float(masks["powdery_white"].sum()) / leaf_area
    brown_ratio = float(masks["brown"].sum()) / leaf_area
    gray_center_ratio = float(masks["gray_center"].sum()) / leaf_area
    diseased_ratio = float(masks["diseased"].sum()) / leaf_area

    # Spot morphology on distinct necrotic/colored lesions (excludes uniform yellowing)
    spot_mask = masks["brown"] | masks["dark"] | masks["rust"] | masks["gray_center"]
    lesion_stats = _lesion_morphology_stats(spot_mask, leaf_area)

    # Dark-core vs rim count (helps differentiate Black Rot, Septoria, Bacterial Spot)
    dark_stats = _lesion_morphology_stats(masks["dark"], leaf_area)

    # Texture descriptors on luminance channel
    gray = 0.299 * r + 0.587 * g + 0.114 * b
    tex = _texture_features(gray, leaf_mask)

    features: Dict[str, float] = {
        # Color moments (RGB)
        "r_mean": float(np.mean(rl)),
        "g_mean": float(np.mean(gl)),
        "b_mean": float(np.mean(bl)),
        "r_std": float(np.std(rl)),
        "g_std": float(np.std(gl)),
        "b_std": float(np.std(bl)),
        # Color moments (HSV)
        "h_mean": float(np.mean(hue[leaf_mask])),
        "h_std": float(np.std(hue[leaf_mask])),
        "s_mean": float(np.mean(sat[leaf_mask])),
        "s_std": float(np.std(sat[leaf_mask])),
        "v_mean": float(np.mean(val[leaf_mask])),
        "v_std": float(np.std(val[leaf_mask])),
        # Agronomic vegetation indices
        "exg_mean": float(np.mean(exg_vals)),
        "exg_std": float(np.std(exg_vals)),
        "exr_mean": float(np.mean(exr_vals)),
        "ngrdi_mean": float(np.mean(ngrdi_vals)),
        "vari_mean": float(np.mean(vari_vals)),
        # Pathology area ratios (0..1)
        "healthy_green_ratio": healthy_ratio,
        "yellow_ratio": yellow_ratio,
        "rust_ratio": rust_ratio,
        "dark_ratio": dark_ratio,
        "powdery_white_ratio": powdery_ratio,
        "brown_ratio": brown_ratio,
        "gray_center_ratio": gray_center_ratio,
        "diseased_area_ratio": diseased_ratio,
        # Shape & geometry
        "leaf_aspect_ratio": float(leaf_aspect_ratio),
        "leaf_solidity": float(leaf_solidity),
        # Lesion & spot morphology
        "lesion_count": lesion_stats["lesion_count"],
        "mean_lesion_area_pct": lesion_stats["mean_lesion_area_pct"],
        "max_lesion_area_pct": lesion_stats["max_lesion_area_pct"],
        "mean_lesion_aspect": lesion_stats["mean_lesion_aspect"],
        "lesion_edge_density": lesion_stats["lesion_edge_density"],
        "dark_spot_count": dark_stats["lesion_count"],
        # Texture & edge sharpness
        "gray_mean": tex["gray_mean"],
        "gray_std": tex["gray_std"],
        "gray_entropy": tex["gray_entropy"],
        "sobel_mean": tex["sobel_mean"],
        "sobel_std": tex["sobel_std"],
        "laplacian_var": tex["laplacian_var"],
        "local_contrast": tex["local_contrast"],
    }

    context = {
        "rgb": rgb,
        "hsv": hsv,
        "leaf_mask": leaf_mask,
        **masks,
    }
    return features, context


def get_feature_columns() -> List[str]:
    """Return the canonical ordered list of ML feature column names."""
    return [
        "r_mean", "g_mean", "b_mean", "r_std", "g_std", "b_std",
        "h_mean", "h_std", "s_mean", "s_std", "v_mean", "v_std",
        "exg_mean", "exg_std", "exr_mean", "ngrdi_mean", "vari_mean",
        "healthy_green_ratio", "yellow_ratio", "rust_ratio", "dark_ratio",
        "powdery_white_ratio", "brown_ratio", "gray_center_ratio", "diseased_area_ratio",
        "leaf_aspect_ratio", "leaf_solidity",
        "lesion_count", "mean_lesion_area_pct", "max_lesion_area_pct",
        "mean_lesion_aspect", "lesion_edge_density", "dark_spot_count",
        "gray_mean", "gray_std", "gray_entropy",
        "sobel_mean", "sobel_std", "laplacian_var", "local_contrast",
    ]


# ---------------------------------------------------------------------------
# 6. Visual Diagnostic Overlays for Streamlit UI
# ---------------------------------------------------------------------------

def create_diagnostic_overlays(context: Dict[str, np.ndarray]) -> Dict[str, Image.Image]:
    """
    Build four clear visual diagnostic views from the extracted context:
      - segmented: Leaf isolated on clean dark slate background.
      - severity_map: Color-coded symptom overlay (green=healthy, yellow=chlorosis,
                      orange=rust/mildew, red=brown/dark necrosis).
      - lesion_mask: High-contrast highlight isolating detected affected tissue.
      - exg_map: False-color Excess Green vegetation health map.
    """
    rgb = context["rgb"]
    leaf_mask = context["leaf_mask"]
    healthy = context["healthy_green"]
    yellow = context["yellow"]
    rust = context["rust"]
    brown = context["brown"]
    dark = context["dark"]
    powdery = context["powdery_white"]
    diseased = context["diseased"]

    # 1. Segmented Leaf on dark background
    seg = np.full_like(rgb, fill_value=0.09)
    seg[leaf_mask] = rgb[leaf_mask]

    # 2. Color-coded Disease Severity Map blended onto the leaf
    sev = np.full_like(rgb, fill_value=0.09)
    sev[leaf_mask] = rgb[leaf_mask] * 0.45

    def _blend(mask: np.ndarray, color: Tuple[float, float, float], alpha: float = 0.68):
        col = np.array(color, dtype=np.float32)
        sev[mask] = rgb[mask] * (1.0 - alpha) + col * alpha

    _blend(healthy, (0.18, 0.72, 0.34), 0.42)
    _blend(yellow, (0.98, 0.84, 0.14), 0.72)
    _blend(powdery, (0.70, 0.86, 1.00), 0.72)
    _blend(rust, (1.00, 0.45, 0.12), 0.78)
    _blend(brown, (0.92, 0.24, 0.18), 0.78)
    _blend(dark, (0.72, 0.06, 0.22), 0.85)

    # 3. High-contrast Lesion Mask Highlight
    les = np.full_like(rgb, fill_value=0.09)
    les[leaf_mask] = np.array([0.16, 0.26, 0.20], dtype=np.float32)
    les[diseased] = np.array([1.00, 0.26, 0.26], dtype=np.float32)

    # 4. Excess Green (ExG) Vegetation Health Index Map
    exg = 2.0 * rgb[..., 1] - rgb[..., 0] - rgb[..., 2]
    exg_norm = np.clip((exg + 0.20) / 0.75, 0.0, 1.0)
    # Red (stressed/necrotic) -> Yellow (moderate) -> Vibrant Green (healthy)
    exg_rgb = np.zeros_like(rgb)
    exg_rgb[..., 0] = np.clip(1.6 - 2.0 * exg_norm, 0.0, 1.0)
    exg_rgb[..., 1] = np.clip(2.0 * exg_norm, 0.0, 1.0)
    exg_rgb[..., 2] = np.clip(0.18 + 0.15 * (1.0 - np.abs(exg_norm - 0.5) * 2.0), 0.0, 1.0)
    exg_out = np.full_like(rgb, fill_value=0.09)
    exg_out[leaf_mask] = exg_rgb[leaf_mask]

    def _to_pil(arr: np.ndarray) -> Image.Image:
        return Image.fromarray(np.clip(arr * 255.0, 0, 255).astype(np.uint8), mode="RGB")

    return {
        "segmented": _to_pil(seg),
        "severity_map": _to_pil(sev),
        "lesion_mask": _to_pil(les),
        "exg_map": _to_pil(exg_out),
    }


def classify_severity_label(affected_pct: float, is_healthy_class: bool) -> Tuple[str, str]:
    """Return (severity_label, badge_color_hex) from estimated affected leaf percentage."""
    if is_healthy_class or affected_pct < 4.0:
        return "Minimal / Healthy", "#16a34a"
    if affected_pct < 18.0:
        return "Mild", "#ca8a04"
    if affected_pct < 42.0:
        return "Moderate", "#ea580c"
    return "Severe", "#dc2626"
