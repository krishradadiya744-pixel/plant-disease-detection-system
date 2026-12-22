"""
generate_data.py
----------------
Generates:
1. `sample_images/*.png`  — 12 clean sample leaf images (one per class) for immediate
   testing in Streamlit's Sample Leaf Mode.
2. `leaf_features_dataset.csv` — 360 labeled leaf feature records (30 diverse leaf
   samples per class) extracted through the exact same `extract_leaf_features()`
   computer-vision pipeline used at inference time.

Run:
    python generate_data.py
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from feature_extractor import extract_leaf_features, get_feature_columns
from sample_leaf_renderer import CLASS_NAMES, generate_sample_gallery, render_leaf_image


def build_feature_dataset(
    output_csv: str | Path,
    samples_per_class: int = 30,
    image_size: int = 256,
) -> pd.DataFrame:
    """Render diverse synthetic leaves per class and extract real CV feature vectors."""
    records = []
    feature_cols = get_feature_columns()

    for cls_idx, class_name in enumerate(CLASS_NAMES):
        crop = class_name.split("___")[0].replace("_", " ")
        is_healthy = 1 if class_name.endswith("Healthy") else 0

        for sample_idx in range(samples_per_class):
            seed = 1000 + cls_idx * 100 + sample_idx * 7
            img = render_leaf_image(class_name, size=image_size, seed=seed)
            feats, _ = extract_leaf_features(img, sensitivity=1.0)

            row = {
                "Sample_ID": f"S{cls_idx * samples_per_class + sample_idx + 1:03d}",
                "Class_Name": class_name,
                "Plant_Crop": crop,
                "Is_Healthy": is_healthy,
            }
            for col in feature_cols:
                row[col] = round(float(feats[col]), 6)
            records.append(row)

    df = pd.DataFrame(records)
    out_path = Path(output_csv)
    df.to_csv(out_path, index=False)
    return df


def main() -> None:
    base_dir = Path(__file__).resolve().parent

    print("1/2 Generating 12 sample leaf images in sample_images/ ...")
    gallery = generate_sample_gallery(base_dir / "sample_images", size=320)
    print(f"    Saved {len(gallery)} images.")

    print("2/2 Extracting computer-vision features for 360 training leaves ...")
    df = build_feature_dataset(
        base_dir / "leaf_features_dataset.csv",
        samples_per_class=30,
        image_size=256,
    )
    print(f"    Saved {len(df)} rows x {len(df.columns)} columns to leaf_features_dataset.csv")


if __name__ == "__main__":
    main()
