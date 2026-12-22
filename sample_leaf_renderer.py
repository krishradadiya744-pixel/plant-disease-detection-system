"""
sample_leaf_renderer.py
-----------------------
Pure-Pillow botanical leaf generator that creates realistic synthetic leaf images
for all 12 plant disease & healthy classes.

Why this exists:
1. Provides built-in "Sample Leaf Mode" images so the Streamlit app works
   immediately during a college evaluation without needing external downloads.
2. Generates diverse training variations (lighting, leaf shape, spot density,
   background color, slight rotation) for building `leaf_features_dataset.csv`
   through the exact same computer-vision feature extractor used at inference time.
"""

from __future__ import annotations

import math
import random
from pathlib import Path
from typing import Tuple

from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

# Master list of all 12 supported plant disease classes (kept in sync with CSV)
CLASS_NAMES = [
    "Tomato___Healthy",
    "Tomato___Early_Blight",
    "Tomato___Late_Blight",
    "Tomato___Yellow_Leaf_Curl",
    "Tomato___Septoria_Leaf_Spot",
    "Potato___Healthy",
    "Corn___Common_Rust",
    "Grape___Black_Rot",
    "Apple___Powdery_Mildew",
    "Apple___Apple_Scab",
    "Bell_Pepper___Bacterial_Spot",
    "Corn___Northern_Leaf_Blight",
]

# Leaf shape style per crop species
CROP_SHAPE_MAP = {
    "Tomato": "ovate_serrated",
    "Potato": "broad_ovate",
    "Corn": "lanceolate",
    "Grape": "lobed",
    "Apple": "elliptic",
    "Bell_Pepper": "smooth_ovate",
}


def _jitter_color(rgb: Tuple[int, int, int], rng: random.Random, amt: int = 12) -> Tuple[int, int, int]:
    """Slightly shift an RGB color to create natural organic variation."""
    return tuple(max(0, min(255, int(c + rng.randint(-amt, amt)))) for c in rgb)


def _make_background(size: int, rng: random.Random) -> Image.Image:
    """Create a realistic neutral studio, cloth, wood, or pale-soil background."""
    bg_choices = [
        (232, 230, 224),  # Soft studio off-white
        (218, 215, 206),  # Warm light gray paper
        (196, 189, 178),  # Neutral tabletop
        (162, 146, 128),  # Muted wooden/cardboard surface
        (208, 212, 216),  # Cool lab background
    ]
    base = _jitter_color(rng.choice(bg_choices), rng, 10)
    img = Image.new("RGB", (size, size), base)
    draw = ImageDraw.Draw(img)

    # Add gentle diagonal lighting gradient / subtle blotches
    for _ in range(18):
        r = rng.randint(25, 90)
        x = rng.randint(0, size)
        y = rng.randint(0, size)
        col = _jitter_color(base, rng, 10)
        draw.ellipse((x - r, y - r, x + r, y + r), fill=col)

    return img.filter(ImageFilter.GaussianBlur(radius=8))


def _leaf_polygon(size: int, shape: str, rng: random.Random):
    """Return polygon vertices for a natural botanical leaf centered in the frame."""
    cx, cy = size * 0.5, size * 0.51
    scale = rng.uniform(0.86, 1.02)
    points = []
    steps = 120

    if shape == "lanceolate":
        # Long narrow corn blade
        length = size * 0.44 * scale
        width = size * 0.135 * scale
        curve = rng.uniform(-14, 14)
        for i in range(steps):
            t = 2.0 * math.pi * i / steps
            u = math.cos(t)  # -1 tip to +1 base
            v = math.sin(t)
            profile = (1.0 - u * u) ** 0.72
            x = cx + v * width * profile + curve * (1 - u * u)
            y = cy + u * length
            points.append((x, y))

    elif shape == "lobed":
        # Broad grape-like palmate silhouette with gentle lobes
        rx = size * 0.36 * scale
        ry = size * 0.35 * scale
        for i in range(steps):
            t = 2.0 * math.pi * i / steps
            lobe = 1.0 + 0.16 * math.cos(5 * t - math.pi / 2) + 0.05 * math.sin(15 * t)
            # Slight notch at bottom petiole
            if math.sin(t) > 0.75:
                lobe *= 0.86
            x = cx + math.cos(t) * rx * lobe
            y = cy + math.sin(t) * ry * lobe
            points.append((x, y))

    elif shape == "ovate_serrated":
        # Classic tomato leaflet with subtle toothed edges
        rx = size * 0.29 * scale
        ry = size * 0.39 * scale
        teeth = rng.randint(14, 18)
        for i in range(steps):
            t = 2.0 * math.pi * i / steps
            # Narrower near apex (top: sin(t) = -1)
            taper = 0.72 + 0.36 * math.sin(t)
            serration = 1.0 + 0.055 * math.sin(teeth * t)
            x = cx + math.cos(t) * rx * taper * serration
            y = cy + math.sin(t) * ry * (1.02 - 0.04 * abs(math.cos(t)))
            points.append((x, y))

    elif shape == "broad_ovate":
        # Potato leaflet: fuller, rounder base and softer margins
        rx = size * 0.33 * scale
        ry = size * 0.38 * scale
        for i in range(steps):
            t = 2.0 * math.pi * i / steps
            taper = 0.80 + 0.26 * math.sin(t)
            wave = 1.0 + 0.025 * math.sin(7 * t)
            x = cx + math.cos(t) * rx * taper * wave
            y = cy + math.sin(t) * ry
            points.append((x, y))

    elif shape == "elliptic":
        # Apple leaf: oval with fine gentle serration
        rx = size * 0.28 * scale
        ry = size * 0.38 * scale
        for i in range(steps):
            t = 2.0 * math.pi * i / steps
            taper = 0.90 + 0.14 * math.sin(t)
            serration = 1.0 + 0.028 * math.sin(24 * t)
            x = cx + math.cos(t) * rx * taper * serration
            y = cy + math.sin(t) * ry
            points.append((x, y))

    else:
        # Bell pepper: smooth glossy ovate leaf
        rx = size * 0.29 * scale
        ry = size * 0.39 * scale
        for i in range(steps):
            t = 2.0 * math.pi * i / steps
            taper = 0.78 + 0.28 * math.sin(t)
            x = cx + math.cos(t) * rx * taper
            y = cy + math.sin(t) * ry
            points.append((x, y))

    return points


def _draw_veins(
    draw: ImageDraw.ImageDraw,
    size: int,
    shape: str,
    vein_color: Tuple[int, int, int],
    rng: random.Random,
):
    """Draw a realistic midrib and lateral veins across the leaf blade."""
    cx, cy = size * 0.5, size * 0.51
    midrib_top = (cx + rng.uniform(-3, 3), size * 0.14)
    midrib_bot = (cx, size * 0.92)
    draw.line([midrib_bot, midrib_top], fill=vein_color, width=max(2, size // 95))

    if shape == "lanceolate":
        # Parallel veins characteristic of corn/monocots
        for offset in (-22, -13, -6, 6, 13, 22):
            pts = [
                (cx + offset * 0.35, size * 0.88),
                (cx + offset, size * 0.50),
                (cx + offset * 0.3, size * 0.13),
            ]
            draw.line(pts, fill=vein_color, width=1)
    else:
        # Pinnate lateral veins
        n_pairs = 6 if shape != "lobed" else 5
        for k in range(n_pairs):
            frac = 0.24 + k * (0.56 / max(1, n_pairs - 1))
            y0 = size * (0.86 - frac * 0.68)
            spread = size * (0.14 + 0.16 * math.sin(frac * math.pi))
            for side in (-1, 1):
                x1 = cx + side * spread * rng.uniform(0.82, 1.04)
                y1 = y0 - size * rng.uniform(0.06, 0.11)
                xm = cx + side * spread * 0.52
                ym = y0 - size * 0.045
                draw.line([(cx, y0), (xm, ym), (x1, y1)], fill=vein_color, width=max(1, size // 160))


def _apply_disease_symptoms(
    leaf_img: Image.Image,
    leaf_mask: Image.Image,
    class_name: str,
    rng: random.Random,
) -> Image.Image:
    """Paint realistic pathology lesions, discoloration, and textures onto the leaf."""
    size = leaf_img.width
    overlay = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    odraw = ImageDraw.Draw(overlay)
    mask_px = leaf_mask.load()

    def pick_leaf_point(margin: int = 12) -> Tuple[int, int]:
        for _ in range(120):
            x = rng.randint(margin, size - margin - 1)
            y = rng.randint(margin, size - margin - 1)
            if mask_px[x, y] > 180:
                return x, y
        return size // 2, size // 2

    if class_name == "Tomato___Healthy":
        # Natural minor sheen & subtle leaf shading variation only
        for _ in range(12):
            x, y = pick_leaf_point(20)
            r = rng.randint(14, 34)
            col = _jitter_color((64, 152, 58), rng, 14) + (40,)
            odraw.ellipse((x - r, y - r, x + r, y + r), fill=col)

    elif class_name == "Potato___Healthy":
        # Slightly darker, richer cool-green tone with subtle matte variation
        for _ in range(12):
            x, y = pick_leaf_point(20)
            r = rng.randint(14, 36)
            col = _jitter_color((42, 118, 52), rng, 12) + (45,)
            odraw.ellipse((x - r, y - r, x + r, y + r), fill=col)

    elif class_name == "Tomato___Early_Blight":
        # Distinct circular brown target spots with concentric rings & yellow halo
        n_spots = rng.randint(6, 12)
        for _ in range(n_spots):
            x, y = pick_leaf_point(24)
            r = rng.randint(int(size * 0.045), int(size * 0.095))
            # Outer yellow chlorotic halo
            halo = _jitter_color((196, 178, 58), rng, 14) + (210,)
            odraw.ellipse((x - r * 1.32, y - r * 1.32, x + r * 1.32, y + r * 1.32), fill=halo)
            # Outer dark brown lesion ring
            brown_dark = _jitter_color((92, 52, 24), rng, 10) + (245,)
            odraw.ellipse((x - r, y - r, x + r, y + r), fill=brown_dark)
            # Concentric target rings
            if r > 10:
                mid = _jitter_color((128, 78, 36), rng, 10) + (245,)
                r2 = int(r * 0.68)
                odraw.ellipse((x - r2, y - r2, x + r2, y + r2), fill=mid)
                inner = _jitter_color((72, 40, 18), rng, 8) + (250,)
                r3 = int(r * 0.36)
                odraw.ellipse((x - r3, y - r3, x + r3, y + r3), fill=inner)

    elif class_name == "Tomato___Late_Blight":
        # Large dark olive-brown / black water-soaked irregular blotches
        n_blotches = rng.randint(4, 7)
        for _ in range(n_blotches):
            x, y = pick_leaf_point(24)
            base_r = rng.randint(int(size * 0.09), int(size * 0.17))
            # Pale olive water-soaked border
            for _ in range(4):
                ox = x + rng.randint(-base_r // 2, base_r // 2)
                oy = y + rng.randint(-base_r // 2, base_r // 2)
                rx = int(base_r * rng.uniform(0.7, 1.2))
                ry = int(base_r * rng.uniform(0.65, 1.15))
                border = _jitter_color((98, 92, 44), rng, 10) + (215,)
                odraw.ellipse((ox - rx, oy - ry, ox + rx, oy + ry), fill=border)
            # Dark necrotic core
            for _ in range(5):
                ox = x + rng.randint(-base_r // 3, base_r // 3)
                oy = y + rng.randint(-base_r // 3, base_r // 3)
                rx = int(base_r * rng.uniform(0.45, 0.9))
                ry = int(base_r * rng.uniform(0.45, 0.85))
                core = _jitter_color((42, 34, 24), rng, 10) + (248,)
                odraw.ellipse((ox - rx, oy - ry, ox + rx, oy + ry), fill=core)

    elif class_name == "Tomato___Yellow_Leaf_Curl":
        # Strong widespread chlorosis/yellowing with slight curled bright margins
        for _ in range(28):
            x, y = pick_leaf_point(10)
            r = rng.randint(int(size * 0.09), int(size * 0.18))
            col = _jitter_color((220, 198, 42), rng, 16) + (rng.randint(155, 225),)
            odraw.ellipse((x - r, y - r, x + r, y + r), fill=col)
        # Mild pale yellow highlights along leaf edges
        for _ in range(16):
            x, y = pick_leaf_point(8)
            r = rng.randint(12, 26)
            col = _jitter_color((238, 224, 86), rng, 12) + (165,)
            odraw.ellipse((x - r, y - r, x + r, y + r), fill=col)

    elif class_name == "Tomato___Septoria_Leaf_Spot":
        # Numerous small circular grayish-white centers with dark brown rims
        n_spots = rng.randint(24, 42)
        for _ in range(n_spots):
            x, y = pick_leaf_point(18)
            r = rng.randint(max(5, int(size * 0.018)), max(10, int(size * 0.036)))
            rim = _jitter_color((76, 46, 26), rng, 10) + (250,)
            odraw.ellipse((x - r, y - r, x + r, y + r), fill=rim)
            ri = max(2, int(r * 0.56))
            center = _jitter_color((206, 200, 186), rng, 14) + (248,)
            odraw.ellipse((x - ri, y - ri, x + ri, y + ri), fill=center)

    elif class_name == "Corn___Common_Rust":
        # Elongated reddish-orange / cinnamon pustules along the blade
        n_pustules = rng.randint(36, 60)
        for _ in range(n_pustules):
            x, y = pick_leaf_point(18)
            rw = rng.randint(max(2, int(size * 0.008)), max(4, int(size * 0.016)))
            rh = rng.randint(max(5, int(size * 0.020)), max(11, int(size * 0.044)))
            halo = _jitter_color((196, 152, 54), rng, 14) + (170,)
            odraw.ellipse((x - rw - 2, y - rh - 2, x + rw + 2, y + rh + 2), fill=halo)
            rust = _jitter_color((192, 82, 26), rng, 16) + (248,)
            odraw.ellipse((x - rw, y - rh, x + rw, y + rh), fill=rust)

    elif class_name == "Grape___Black_Rot":
        # Circular reddish-tan lesions bounded by dark black margins and pycnidia dots
        n_spots = rng.randint(7, 13)
        for _ in range(n_spots):
            x, y = pick_leaf_point(24)
            r = rng.randint(int(size * 0.048), int(size * 0.095))
            rim = _jitter_color((32, 22, 18), rng, 8) + (250,)
            odraw.ellipse((x - r, y - r, x + r, y + r), fill=rim)
            tan = _jitter_color((152, 92, 54), rng, 14) + (248,)
            ri = max(3, int(r * 0.80))
            odraw.ellipse((x - ri, y - ri, x + ri, y + ri), fill=tan)
            # Tiny black fruiting body dots inside the lesion
            for _ in range(rng.randint(3, 6)):
                dx = rng.randint(-ri // 2, ri // 2)
                dy = rng.randint(-ri // 2, ri // 2)
                odraw.ellipse((x + dx - 1, y + dy - 1, x + dx + 1, y + dy + 1), fill=(24, 18, 16, 255))

    elif class_name == "Apple___Powdery_Mildew":
        # Chalky white to pale gray dusty patches coating part of the green surface
        n_patches = rng.randint(8, 14)
        for _ in range(n_patches):
            x, y = pick_leaf_point(18)
            r = rng.randint(int(size * 0.045), int(size * 0.095))
            col = _jitter_color((232, 232, 226), rng, 10) + (rng.randint(155, 220),)
            odraw.ellipse((x - r, y - r, x + r, y + r), fill=col)
        # Fine powdery speckles for texture
        for _ in range(130):
            x, y = pick_leaf_point(14)
            r = rng.randint(2, 4)
            col = _jitter_color((242, 242, 236), rng, 8) + (rng.randint(120, 200),)
            odraw.ellipse((x - r, y - r, x + r, y + r), fill=col)

    elif class_name == "Apple___Apple_Scab":
        # Olive-brown to velvety black irregular scabby lesions
        n_scabs = rng.randint(8, 15)
        for _ in range(n_scabs):
            x, y = pick_leaf_point(20)
            r = rng.randint(int(size * 0.038), int(size * 0.088))
            olive = _jitter_color((76, 74, 34), rng, 10) + (232,)
            odraw.ellipse((x - r, y - r, x + r, y + r), fill=olive)
            for _ in range(3):
                ox = x + rng.randint(-r // 2, r // 2)
                oy = y + rng.randint(-r // 2, r // 2)
                rr = max(3, int(r * rng.uniform(0.45, 0.78)))
                velvet = _jitter_color((38, 36, 22), rng, 8) + (246,)
                odraw.ellipse((ox - rr, oy - rr, ox + rr, oy + rr), fill=velvet)

    elif class_name == "Bell_Pepper___Bacterial_Spot":
        # Dense small dark brown/black speckles edged with subtle yellow halos
        n_spots = rng.randint(40, 68)
        for _ in range(n_spots):
            x, y = pick_leaf_point(16)
            r = rng.randint(max(3, int(size * 0.012)), max(7, int(size * 0.025)))
            halo = _jitter_color((194, 182, 58), rng, 14) + (185,)
            odraw.ellipse((x - r * 1.45, y - r * 1.45, x + r * 1.45, y + r * 1.45), fill=halo)
            speck = _jitter_color((48, 30, 18), rng, 10) + (250,)
            odraw.ellipse((x - r, y - r, x + r, y + r), fill=speck)

    elif class_name == "Corn___Northern_Leaf_Blight":
        # Long cigar-shaped grayish-tan necrotic streaks running vertically
        n_streaks = rng.randint(3, 6)
        for _ in range(n_streaks):
            x, y = pick_leaf_point(20)
            rw = rng.randint(max(6, int(size * 0.024)), max(12, int(size * 0.044)))
            rh = rng.randint(int(size * 0.14), int(size * 0.25))
            rim = _jitter_color((92, 68, 38), rng, 10) + (235,)
            odraw.ellipse((x - rw - 2, y - rh - 2, x + rw + 2, y + rh + 2), fill=rim)
            tan_gray = _jitter_color((158, 136, 98), rng, 14) + (248,)
            odraw.ellipse((x - rw, y - rh, x + rw, y + rh), fill=tan_gray)

    # Softly blend overlay edges and clip strictly inside the leaf mask
    soft_classes = {"Tomato___Yellow_Leaf_Curl", "Apple___Powdery_Mildew", "Tomato___Late_Blight"}
    if class_name in soft_classes:
        overlay = overlay.filter(ImageFilter.GaussianBlur(radius=2.2))
    else:
        overlay = overlay.filter(ImageFilter.GaussianBlur(radius=1.1))

    out = leaf_img.copy()
    out.paste(overlay, (0, 0), mask=Image.composite(overlay.split()[3], Image.new("L", (size, size), 0), leaf_mask))
    return out


def render_leaf_image(class_name: str, size: int = 320, seed: int = 42) -> Image.Image:
    """
    Generate a single realistic leaf image for the given disease class.

    Parameters
    ----------
    class_name : str
        One of CLASS_NAMES (e.g., "Tomato___Early_Blight").
    size : int
        Output square image dimension in pixels.
    seed : int
        Random seed for reproducibility.
    """
    if class_name not in CLASS_NAMES:
        raise ValueError(f"Unknown class_name: {class_name}")

    rng = random.Random(seed)
    crop = class_name.split("___")[0]
    shape = CROP_SHAPE_MAP.get(crop, "ovate_serrated")

    # 1. Realistic background
    bg = _make_background(size, rng)

    # 2. Choose natural base green tone per crop/condition
    if class_name == "Potato___Healthy":
        base_green = _jitter_color((46, 124, 52), rng, 10)
        vein_color = _jitter_color((88, 152, 74), rng, 10)
    elif class_name == "Tomato___Yellow_Leaf_Curl":
        base_green = _jitter_color((156, 174, 48), rng, 12)
        vein_color = _jitter_color((198, 206, 84), rng, 10)
    elif class_name.startswith("Corn"):
        base_green = _jitter_color((64, 140, 52), rng, 12)
        vein_color = _jitter_color((114, 176, 84), rng, 10)
    elif class_name.startswith("Grape"):
        base_green = _jitter_color((58, 134, 50), rng, 10)
        vein_color = _jitter_color((108, 166, 78), rng, 10)
    else:
        base_green = _jitter_color((58, 142, 54), rng, 12)
        vein_color = _jitter_color((112, 178, 86), rng, 10)

    # 3. Draw leaf mask and base blade
    poly = _leaf_polygon(size, shape, rng)
    mask = Image.new("L", (size, size), 0)
    mdraw = ImageDraw.Draw(mask)
    mdraw.polygon(poly, fill=255)
    mask = mask.filter(ImageFilter.GaussianBlur(radius=0.8))

    leaf = Image.new("RGB", (size, size), base_green)
    ldraw = ImageDraw.Draw(leaf)

    # Subtle natural lighting across blade
    for _ in range(14):
        x = rng.randint(0, size)
        y = rng.randint(0, size)
        r = rng.randint(35, 85)
        col = _jitter_color(base_green, rng, 18)
        ldraw.ellipse((x - r, y - r, x + r, y + r), fill=col)
    leaf = leaf.filter(ImageFilter.GaussianBlur(radius=5))
    ldraw = ImageDraw.Draw(leaf)

    # Add petiole (stem) at the base
    stem_col = _jitter_color((92, 126, 56), rng, 10)
    mdraw_stem = ImageDraw.Draw(mask)
    stem_x = size * 0.5
    stem_y_top = size * 0.84
    stem_y_bot = size * 0.96
    mdraw_stem.line([(stem_x, stem_y_top), (stem_x + rng.uniform(-6, 6), stem_y_bot)], fill=255, width=max(4, size // 55))
    ldraw.line([(stem_x, stem_y_top), (stem_x + rng.uniform(-6, 6), stem_y_bot)], fill=stem_col, width=max(4, size // 55))

    # Draw botanical veins
    _draw_veins(ldraw, size, shape, vein_color, rng)

    # 4. Paint disease symptoms inside the leaf blade
    leaf = _apply_disease_symptoms(leaf, mask, class_name, rng)

    # 5. Soft shadow beneath the leaf for depth (rotate leaf+shadow over unrotated bg to avoid corner artifacts)
    angle = rng.uniform(-14, 14)
    leaf_rot = leaf.rotate(angle, resample=Image.BICUBIC, fillcolor=(0, 0, 0))
    mask_rot = mask.rotate(angle, resample=Image.BICUBIC, fillcolor=0)

    shadow_offset = (rng.randint(3, 7), rng.randint(4, 8))
    shadow_mask = Image.new("L", (size, size), 0)
    shadow_mask.paste(mask_rot, shadow_offset)
    shadow_mask = shadow_mask.filter(ImageFilter.GaussianBlur(radius=5))
    shadow_layer = Image.new("RGB", (size, size), (55, 52, 46))
    shadow_alpha = shadow_mask.point(lambda p: int(p * 0.28))
    bg.paste(shadow_layer, (0, 0), mask=shadow_alpha)

    # 6. Composite leaf onto background and apply subtle camera variation
    bg.paste(leaf_rot, (0, 0), mask=mask_rot)
    bg = ImageEnhance.Brightness(bg).enhance(rng.uniform(0.92, 1.08))
    bg = ImageEnhance.Contrast(bg).enhance(rng.uniform(0.94, 1.08))
    return bg


def generate_sample_gallery(output_dir: str | Path, size: int = 320) -> list[Path]:
    """Generate one high-quality sample leaf image per class inside output_dir."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    saved_paths = []
    for idx, cls in enumerate(CLASS_NAMES):
        img = render_leaf_image(cls, size=size, seed=100 + idx * 17)
        file_path = out_path / f"{cls}.png"
        img.save(file_path, format="PNG")
        saved_paths.append(file_path)
    return saved_paths


if __name__ == "__main__":
    base_dir = Path(__file__).resolve().parent
    paths = generate_sample_gallery(base_dir / "sample_images", size=320)
    print(f"Generated {len(paths)} sample leaf images in {base_dir / 'sample_images'}")
