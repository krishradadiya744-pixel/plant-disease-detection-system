"""
app.py
------
LeafGuard AI — Plant Disease Detection System (Streamlit Web Application)

A complete, 100% local, submission-ready AI project for college evaluation.
No paid API keys or cloud services required.

Features:
1. Leaf Image Upload (JPG/JPEG/PNG/WEBP) + Built-in Sample Leaf Mode (12 classes).
2. Computer-Vision Diagnostics: Leaf segmentation, severity heatmap, lesion mask,
   and Excess Green (ExG) vegetation health map.
3. ML Classification & Top-5 Predictions: Soft-voting / Random Forest / Extra Trees /
   SVM classifier trained on 40 color, vegetation, lesion, shape, and texture features.
4. Actionable Agronomic Report: Symptoms, causes, organic & chemical treatments,
   prevention tips, yield-loss risk, and downloadable report.
5. Disease Library Tab: Searchable knowledge base for all 12 plant conditions.
6. Dashboard / EDA Tab: Interactive Plotly charts for dataset, model benchmark,
   confusion matrix, feature importances, color profiles, and ExG vs severity.
7. How It Works (Viva Guide) Tab: Architecture flow, key formulas, and Q&A notes.

Run:
    streamlit run app.py
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from PIL import Image

from feature_extractor import (
    classify_severity_label,
    create_diagnostic_overlays,
    extract_leaf_features,
    get_feature_columns,
)
from sample_leaf_renderer import CLASS_NAMES, generate_sample_gallery, render_leaf_image

# ---------------------------------------------------------------------------
# Paths & Streamlit Page Configuration
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_CSV = BASE_DIR / "leaf_features_dataset.csv"
DISEASE_KB_CSV = BASE_DIR / "plant_diseases.csv"
SAMPLE_DIR = BASE_DIR / "sample_images"
MODEL_PATH = BASE_DIR / "model" / "plant_disease_model.joblib"

st.set_page_config(
    page_title="LeafGuard AI — Plant Disease Detection",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for clean, modern academic-demo styling
st.markdown(
    """
    <style>
        .hero-box {
            background: linear-gradient(125deg, #064e3b 0%, #047857 52%, #10b981 100%);
            padding: 1.4rem 1.8rem;
            border-radius: 14px;
            color: #ffffff;
            margin-bottom: 1.1rem;
            box-shadow: 0 6px 20px rgba(4, 120, 87, 0.22);
        }
        .hero-box h1 {
            margin: 0;
            font-size: 1.9rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            color: #ffffff;
        }
        .hero-box p {
            margin: 0.35rem 0 0 0;
            font-size: 0.98rem;
            color: #ecfdf5;
        }
        .kpi-card {
            background: rgba(16, 185, 129, 0.08);
            border: 1px solid rgba(16, 185, 129, 0.25);
            border-radius: 12px;
            padding: 0.9rem 1rem;
            text-align: center;
        }
        .kpi-label {
            font-size: 0.78rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            opacity: 0.78;
            margin-bottom: 0.2rem;
        }
        .kpi-value {
            font-size: 1.45rem;
            font-weight: 700;
            line-height: 1.2;
        }
        .status-badge {
            display: inline-block;
            padding: 0.25rem 0.7rem;
            border-radius: 999px;
            font-size: 0.80rem;
            font-weight: 600;
            color: #ffffff;
            margin-right: 0.4rem;
        }
        .info-card {
            border: 1px solid rgba(148, 163, 184, 0.28);
            border-radius: 12px;
            padding: 1rem 1.1rem;
            margin-bottom: 0.75rem;
            background: rgba(255, 255, 255, 0.02);
        }
        .formula-box {
            background: rgba(15, 23, 42, 0.06);
            border-left: 4px solid #059669;
            padding: 0.7rem 1rem;
            border-radius: 6px;
            margin: 0.45rem 0;
            font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
            font-size: 0.88rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Cached Loaders (fast startup & instant UI interaction)
# ---------------------------------------------------------------------------

def pretty_class_name(class_name: str) -> str:
    """Format 'Tomato___Early_Blight' -> 'Tomato — Early Blight'."""
    parts = class_name.split("___")
    crop = parts[0].replace("_", " ")
    disease = parts[1].replace("_", " ") if len(parts) > 1 else ""
    return f"{crop} — {disease}" if disease else crop


@st.cache_data(show_spinner=False)
def load_disease_kb() -> pd.DataFrame:
    """Load the agronomic disease knowledge base CSV."""
    return pd.read_csv(DISEASE_KB_CSV)


@st.cache_resource(show_spinner=False)
def ensure_sample_images() -> Dict[str, Path]:
    """Ensure all 12 sample leaf PNGs exist inside sample_images/."""
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    missing = [cls for cls in CLASS_NAMES if not (SAMPLE_DIR / f"{cls}.png").exists()]
    if missing:
        generate_sample_gallery(SAMPLE_DIR, size=320)
    return {cls: SAMPLE_DIR / f"{cls}.png" for cls in CLASS_NAMES}


@st.cache_resource(show_spinner="Preparing ML model and dataset (first-time setup)...")
def load_or_train_model() -> Dict:
    """Load trained joblib model artifact; auto-generate data & train if missing."""
    if not MODEL_PATH.exists() or not DATA_CSV.exists():
        # Import lazily so startup stays fast when the artifact already exists
        from train_model import train_and_evaluate

        return train_and_evaluate(BASE_DIR)
    return joblib.load(MODEL_PATH)


@st.cache_data(show_spinner=False)
def load_feature_dataset() -> pd.DataFrame:
    """Load extracted CV feature dataset for the EDA dashboard."""
    if not DATA_CSV.exists():
        from generate_data import build_feature_dataset

        return build_feature_dataset(DATA_CSV, samples_per_class=30, image_size=256)
    return pd.read_csv(DATA_CSV)


def predict_leaf_disease(
    image: Image.Image,
    artifact: Dict,
    sensitivity: float = 1.0,
    crop_filter: str = "All Crops",
) -> Tuple[pd.DataFrame, Dict[str, float], Dict[str, np.ndarray]]:
    """
    Run the complete inference pipeline on an uploaded or sample leaf image.

    Returns:
      - results_df: Sorted DataFrame of classes with predicted probabilities (%).
      - features: Dictionary of extracted computer-vision features.
      - context: Intermediate pixel arrays used for visual diagnostic overlays.
    """
    features, context = extract_leaf_features(image, sensitivity=sensitivity)
    feature_cols: List[str] = artifact["feature_cols"]
    class_names: List[str] = list(artifact["model"].classes_)

    # Assemble 1-row DataFrame matching exact training column order
    X_input = pd.DataFrame([[features[col] for col in feature_cols]], columns=feature_cols)
    probs = artifact["model"].predict_proba(X_input)[0].astype(np.float64)

    results = pd.DataFrame({
        "Class_Name": class_names,
        "Crop": [c.split("___")[0].replace("_", " ") for c in class_names],
        "Display_Name": [pretty_class_name(c) for c in class_names],
        "Raw_Prob": probs,
    })

    # Optional Crop Filter narrows candidates to the chosen crop and renormalizes
    if crop_filter != "All Crops":
        filtered = results[results["Crop"] == crop_filter].copy()
        if not filtered.empty:
            total = filtered["Raw_Prob"].sum()
            filtered["Confidence_Pct"] = (
                (filtered["Raw_Prob"] / total) * 100.0 if total > 1e-9 else 100.0 / len(filtered)
            )
            results = filtered
        else:
            results["Confidence_Pct"] = results["Raw_Prob"] * 100.0
    else:
        results["Confidence_Pct"] = results["Raw_Prob"] * 100.0

    results = results.sort_values("Confidence_Pct", ascending=False).reset_index(drop=True)
    return results, features, context


def build_download_report(
    top_row: pd.Series,
    kb_row: pd.Series,
    top5_df: pd.DataFrame,
    features: Dict[str, float],
    severity_label: str,
    crop_filter: str,
) -> str:
    """Generate a clean plain-text / Markdown diagnosis report for download."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    affected_pct = features["diseased_area_ratio"] * 100.0
    lines = [
        "# LeafGuard AI — Plant Disease Diagnosis Report",
        f"Generated: {timestamp}",
        f"Crop Filter: {crop_filter}",
        "",
        "## Primary Diagnosis",
        f"- **Predicted Condition**: {kb_row['Plant_Crop']} — {kb_row['Disease_Name']}",
        f"- **Class Label**: `{top_row['Class_Name']}`",
        f"- **Confidence**: {top_row['Confidence_Pct']:.2f}%",
        f"- **Pathogen Type**: {kb_row['Pathogen_Type']}",
        f"- **Estimated Affected Leaf Area**: {affected_pct:.1f}% ({severity_label})",
        f"- **Typical Yield Loss Risk**: {kb_row['Yield_Loss_Risk_Pct']}%",
        "",
        "## Top Candidate Predictions",
    ]
    for idx, row in top5_df.iterrows():
        lines.append(f"{idx + 1}. {row['Display_Name']} — {row['Confidence_Pct']:.2f}%")

    lines.extend([
        "",
        "## Symptoms & Favorable Conditions",
        f"- **Typical Symptoms**: {kb_row['Typical_Symptoms']}",
        f"- **Favorable Conditions**: {kb_row['Favorable_Conditions']}",
        "",
        "## Recommended Management",
        f"- **Organic Treatment**: {kb_row['Organic_Treatment']}",
        f"- **Chemical Treatment**: {kb_row['Chemical_Treatment']}",
        f"- **Prevention Tips**: {kb_row['Prevention_Tips']}",
        "",
        "## Key Computer-Vision Metrics",
        f"- Healthy Green Ratio: {features['healthy_green_ratio']*100:.1f}%",
        f"- Yellow (Chlorosis) Ratio: {features['yellow_ratio']*100:.1f}%",
        f"- Brown (Necrosis) Ratio: {features['brown_ratio']*100:.1f}%",
        f"- Dark / Black Blight Ratio: {features['dark_ratio']*100:.1f}%",
        f"- Powdery White Ratio: {features['powdery_white_ratio']*100:.1f}%",
        f"- Rust Orange-Red Ratio: {features['rust_ratio']*100:.1f}%",
        f"- Excess Green Index (ExG): {features['exg_mean']:.3f}",
        f"- Detected Lesion Count: {int(features['lesion_count'])}",
        "",
        "---",
        "Report generated locally by LeafGuard AI (no cloud APIs used).",
    ])
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Load Assets & Sidebar Controls
# ---------------------------------------------------------------------------
kb_df = load_disease_kb()
sample_paths = ensure_sample_images()
artifact = load_or_train_model()
metrics = artifact["metrics"]
dataset_df = load_feature_dataset()

with st.sidebar:
    st.markdown("## 🌿 LeafGuard AI")
    st.caption("Local ML Plant Disease Detection & Agronomic Advisory System")
    st.divider()

    crop_options = ["All Crops"] + sorted(kb_df["Plant_Crop"].unique().tolist())
    selected_crop = st.selectbox(
        "Optional Crop Filter",
        crop_options,
        help="Narrow predictions to a specific crop species if known — great for field photos!",
    )

    sensitivity = st.slider(
        "Lesion Detection Sensitivity",
        min_value=0.70,
        max_value=1.40,
        value=1.00,
        step=0.05,
        help="Higher values catch milder early-stage yellowing and spots.",
    )

    show_cv_metrics = st.checkbox("Show Technical CV Feature Table", value=True)
    st.divider()

    st.markdown("### Model Snapshot")
    st.markdown(f"**Model:** {metrics['best_model_name']}")
    c1, c2 = st.columns(2)
    c1.metric("Test Acc", f"{metrics['test_accuracy_pct']:.1f}%")
    c2.metric("Macro F1", f"{metrics['test_macro_f1_pct']:.1f}%")
    c3, c4 = st.columns(2)
    c3.metric("Classes", str(metrics["num_classes"]))
    c4.metric("Samples", str(metrics["total_samples"]))
    st.caption("100% offline • No API keys • Built with Python, NumPy, Pillow, Scikit-learn & Plotly.")

# ---------------------------------------------------------------------------
# Hero Banner
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero-box">
        <h1>🌿 LeafGuard AI — Plant Disease Detection System</h1>
        <p>Upload any leaf photo or test with built-in sample leaves to detect plant diseases, visualize affected regions, estimate leaf severity, and receive organic & chemical treatment advice.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Main Navigation Tabs
# ---------------------------------------------------------------------------
tab_detect, tab_library, tab_eda, tab_guide = st.tabs([
    "🔬 Detect Disease",
    "📚 Disease Library",
    "📊 Dashboard & EDA",
    "🧠 How It Works (Viva Guide)",
])


# ===========================================================================
# TAB 1: DETECT DISEASE (UPLOAD OR SAMPLE LEAF MODE)
# ===========================================================================
with tab_detect:
    input_mode = st.radio(
        "Choose Input Source",
        ["Sample Leaf Mode (Instant Demo)", "Upload Leaf Image (JPG / PNG / WEBP)"],
        horizontal=True,
    )

    active_image: Image.Image | None = None
    active_label: str = ""
    ground_truth_class: str | None = None

    if input_mode.startswith("Sample"):
        st.info("Tip: Pick any built-in sample leaf below to test the full detection & visualization pipeline immediately without uploading a file.")
        sample_labels = {pretty_class_name(cls): cls for cls in CLASS_NAMES}
        col_sel, col_rand = st.columns([3, 1])
        with col_sel:
            chosen_pretty = st.selectbox(
                "Select a Sample Leaf",
                list(sample_labels.keys()),
                index=1,  # Default to Tomato Early Blight for dramatic demo visual
            )
        with col_rand:
            st.write("")
            st.write("")
            fresh_variant = st.button("🎲 Randomize Variation", use_container_width=True)

        chosen_cls = sample_labels[chosen_pretty]
        ground_truth_class = chosen_cls

        if fresh_variant:
            rng_seed = int(np.random.randint(1000, 99999))
            st.session_state["sample_variant_cls"] = chosen_cls
            st.session_state["sample_variant_img"] = render_leaf_image(chosen_cls, size=320, seed=rng_seed)

        if st.session_state.get("sample_variant_cls") == chosen_cls and "sample_variant_img" in st.session_state:
            active_image = st.session_state["sample_variant_img"]
            active_label = f"Randomized Sample: {chosen_pretty}"
        else:
            active_image = Image.open(sample_paths[chosen_cls]).convert("RGB")
            active_label = f"Sample Gallery: {chosen_pretty}"

    else:
        uploaded = st.file_uploader(
            "Upload a clear photo of a single plant leaf",
            type=["jpg", "jpeg", "png", "webp"],
            help="Best results with plain/neutral backgrounds and good natural lighting.",
        )
        if uploaded is not None:
            active_image = Image.open(uploaded).convert("RGB")
            active_label = uploaded.name
        else:
            st.warning("Upload a leaf image above, or switch to **Sample Leaf Mode** for an instant demo.")

    # Run detection whenever an image is available
    if active_image is not None:
        with st.spinner("Segmenting leaf, extracting 40 CV features & classifying disease..."):
            results_df, features, context = predict_leaf_disease(
                active_image, artifact, sensitivity=sensitivity, crop_filter=selected_crop
            )
            overlays = create_diagnostic_overlays(context)

        top_row = results_df.iloc[0]
        pred_class = str(top_row["Class_Name"])
        kb_row = kb_df[kb_df["Class_Name"] == pred_class].iloc[0]
        is_healthy = kb_row["Pathogen_Type"] == "Healthy"
        affected_pct = 0.0 if is_healthy and features["diseased_area_ratio"] < 0.06 else features["diseased_area_ratio"] * 100.0
        severity_label, severity_color = classify_severity_label(affected_pct, is_healthy)

        # --- Diagnostic Images Strip ---
        st.markdown("### 1. Visual Leaf Diagnostics")
        img_cols = st.columns(4)
        img_cols[0].image(active_image, caption=f"Original Leaf\n({active_label})", use_container_width=True)
        img_cols[1].image(overlays["segmented"], caption="Segmented Leaf\n(Background Removed)", use_container_width=True)
        img_cols[2].image(overlays["severity_map"], caption="Symptom Severity Map\n(Yel=Chlorosis, Red=Necrosis)", use_container_width=True)
        img_cols[3].image(overlays["exg_map"], caption="ExG Health Index Map\n(Green=Healthy, Red=Stressed)", use_container_width=True)

        # Subtle legend caption for visual clarity
        st.caption(
            "Overlay Guide — **Severity Map**: Green = Healthy tissue • Yellow = Chlorosis • Light Blue = Powdery Mildew • "
            "Orange = Rust • Red = Brown Necrosis • Crimson = Dark/Black Blight"
        )

        # Optional expandable binary lesion mask
        with st.expander("View High-Contrast Lesion Mask & Image Resolution Details"):
            mc1, mc2 = st.columns([1, 2])
            mc1.image(overlays["lesion_mask"], caption="Detected Affected Pixels (Red)", use_container_width=True)
            mc2.markdown(
                f"""
                - **Original Dimensions**: `{active_image.width} x {active_image.height} px`
                - **Normalized Analysis Size**: `256 x 256 px`
                - **Estimated Healthy Green Tissue**: `{features['healthy_green_ratio']*100:.1f}%`
                - **Estimated Affected Leaf Area**: `{features['diseased_area_ratio']*100:.1f}%`
                - **Detected Distinct Lesion Regions**: `{int(features['lesion_count'])}`
                - **Excess Green Index (ExG)**: `{features['exg_mean']:.3f}` *(higher = healthier)*
                """
            )

        # --- Primary Diagnosis Summary ---
        st.markdown("### 2. Diagnosis Summary")
        status_bg = "#16a34a" if is_healthy else "#dc2626"
        status_text = "HEALTHY LEAF" if is_healthy else "DISEASE DETECTED"

        match_note = ""
        if ground_truth_class is not None:
            is_correct = pred_class == ground_truth_class
            match_note = (
                f"<span class='status-badge' style='background:{'#0d9488' if is_correct else '#d97706'};'>"
                f"{'✓ MATCHES SAMPLE LABEL' if is_correct else '≠ DIFFERS FROM SAMPLE'}</span>"
            )

        st.markdown(
            f"""
            <div class="info-card">
                <span class="status-badge" style="background:{status_bg};">{status_text}</span>
                <span class="status-badge" style="background:{severity_color};">SEVERITY: {severity_label.upper()}</span>
                <span class="status-badge" style="background:#334155;">{kb_row['Pathogen_Type'].upper()}</span>
                {match_note}
                <h2 style="margin:0.55rem 0 0.1rem 0;">{kb_row['Plant_Crop']} — {kb_row['Disease_Name']}</h2>
                <p style="margin:0; opacity:0.8;">Class ID: <code>{kb_row['Disease_ID']}</code> • Label: <code>{pred_class}</code> • Typical Season: <b>{kb_row['Common_Season']}</b></p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # KPI Row
        k1, k2, k3, k4 = st.columns(4)
        k1.markdown(
            f"<div class='kpi-card'><div class='kpi-label'>Prediction Confidence</div><div class='kpi-value'>{top_row['Confidence_Pct']:.1f}%</div></div>",
            unsafe_allow_html=True,
        )
        k2.markdown(
            f"<div class='kpi-card'><div class='kpi-label'>Affected Leaf Area</div><div class='kpi-value'>{affected_pct:.1f}%</div></div>",
            unsafe_allow_html=True,
        )
        k3.markdown(
            f"<div class='kpi-card'><div class='kpi-label'>Detected Lesions</div><div class='kpi-value'>{int(features['lesion_count'])}</div></div>",
            unsafe_allow_html=True,
        )
        k4.markdown(
            f"<div class='kpi-card'><div class='kpi-label'>Yield Loss Risk</div><div class='kpi-value'>{kb_row['Yield_Loss_Risk_Pct']}%</div></div>",
            unsafe_allow_html=True,
        )

        st.write("")

        # --- Top 5 Predictions Chart + Tissue Composition ---
        top5_df = results_df.head(5).copy()
        ch_col1, ch_col2 = st.columns(2)

        with ch_col1:
            fig_top5 = px.bar(
                top5_df.iloc[::-1],
                x="Confidence_Pct",
                y="Display_Name",
                orientation="h",
                text=top5_df.iloc[::-1]["Confidence_Pct"].map(lambda v: f"{v:.1f}%"),
                color="Confidence_Pct",
                color_continuous_scale="Emrld",
                title="Top Predictions (Model Probability %)",
                labels={"Confidence_Pct": "Confidence (%)", "Display_Name": "Condition"},
            )
            fig_top5.update_layout(
                coloraxis_showscale=False,
                xaxis_range=[0, 105],
                height=340,
                margin=dict(l=10, r=15, t=42, b=20),
            )
            st.plotly_chart(fig_top5, use_container_width=True)

        with ch_col2:
            tissue_df = pd.DataFrame({
                "Tissue Type": [
                    "Healthy Green",
                    "Chlorotic Yellow",
                    "Brown / Tan Necrosis",
                    "Dark / Black Blight",
                    "Powdery White",
                    "Rust Orange-Red",
                ],
                "Share (%)": [
                    features["healthy_green_ratio"] * 100.0,
                    features["yellow_ratio"] * 100.0,
                    features["brown_ratio"] * 100.0,
                    features["dark_ratio"] * 100.0,
                    features["powdery_white_ratio"] * 100.0,
                    features["rust_ratio"] * 100.0,
                ],
            })
            fig_tissue = px.bar(
                tissue_df,
                x="Tissue Type",
                y="Share (%)",
                text=tissue_df["Share (%)"].map(lambda v: f"{v:.1f}%"),
                color="Tissue Type",
                color_discrete_map={
                    "Healthy Green": "#16a34a",
                    "Chlorotic Yellow": "#eab308",
                    "Brown / Tan Necrosis": "#92400e",
                    "Dark / Black Blight": "#1e293b",
                    "Powdery White": "#94a3b8",
                    "Rust Orange-Red": "#ea580c",
                },
                title="Leaf Tissue Color Breakdown (%)",
            )
            fig_tissue.update_layout(
                showlegend=False,
                xaxis_tickangle=-20,
                height=340,
                margin=dict(l=10, r=10, t=42, b=20),
            )
            st.plotly_chart(fig_tissue, use_container_width=True)

        # --- Actionable Agronomic Recommendations ---
        st.markdown("### 3. Symptoms, Treatment & Prevention Plan")
        adv1, adv2 = st.columns(2)
        with adv1:
            st.markdown(
                f"""
                <div class="info-card">
                    <h4>🔍 Typical Symptoms</h4>
                    <p>{kb_row['Typical_Symptoms']}</p>
                    <h4>🌦️ Favorable Conditions</h4>
                    <p>{kb_row['Favorable_Conditions']}</p>
                    <h4>🛡️ Prevention Tips</h4>
                    <p>{kb_row['Prevention_Tips']}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with adv2:
            st.markdown(
                f"""
                <div class="info-card">
                    <h4>🌿 Organic Treatment</h4>
                    <p>{kb_row['Organic_Treatment']}</p>
                    <h4>🧪 Chemical Treatment</h4>
                    <p>{kb_row['Chemical_Treatment']}</p>
                    <p style="font-size:0.84rem; opacity:0.75; margin-top:0.8rem;">
                        <i>Note: Always verify local agricultural extension labels and follow recommended pre-harvest intervals before applying fungicides or insecticides.</i>
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # Download report button
        report_md = build_download_report(top_row, kb_row, top5_df, features, severity_label, selected_crop)
        st.download_button(
            label="📥 Download Diagnosis Report (.md)",
            data=report_md,
            file_name=f"leafguard_report_{pred_class}.md",
            mime="text/markdown",
            use_container_width=False,
        )

        # Optional Technical Feature Table
        if show_cv_metrics:
            with st.expander("📋 Extracted Computer-Vision Features (40 Numerical Features)"):
                feat_items = [
                    {"Feature": k, "Value": round(float(v), 5)}
                    for k, v in features.items()
                ]
                feat_df = pd.DataFrame(feat_items)
                fc1, fc2 = st.columns(2)
                mid = len(feat_df) // 2
                fc1.dataframe(feat_df.iloc[:mid].reset_index(drop=True), use_container_width=True, hide_index=True)
                fc2.dataframe(feat_df.iloc[mid:].reset_index(drop=True), use_container_width=True, hide_index=True)


# ===========================================================================
# TAB 2: DISEASE LIBRARY & KNOWLEDGE BASE
# ===========================================================================
with tab_library:
    st.markdown("### 📚 Plant Disease Knowledge Base")
    st.caption("Browse all 12 supported plant disease & healthy classes with visual samples and treatment references.")

    f1, f2, f3 = st.columns(3)
    lib_crop = f1.selectbox("Filter by Crop", ["All"] + sorted(kb_df["Plant_Crop"].unique().tolist()), key="lib_crop")
    lib_pathogen = f2.selectbox("Filter by Pathogen Type", ["All"] + sorted(kb_df["Pathogen_Type"].unique().tolist()), key="lib_pathogen")
    lib_search = f3.text_input("Search symptoms or disease name", placeholder="e.g., yellow, rust, rings, white...")

    filtered_kb = kb_df.copy()
    if lib_crop != "All":
        filtered_kb = filtered_kb[filtered_kb["Plant_Crop"] == lib_crop]
    if lib_pathogen != "All":
        filtered_kb = filtered_kb[filtered_kb["Pathogen_Type"] == lib_pathogen]
    if lib_search.strip():
        q = lib_search.strip().lower()
        mask = (
            filtered_kb["Disease_Name"].str.lower().str.contains(q, na=False)
            | filtered_kb["Typical_Symptoms"].str.lower().str.contains(q, na=False)
            | filtered_kb["Organic_Treatment"].str.lower().str.contains(q, na=False)
        )
        filtered_kb = filtered_kb[mask]

    st.write(f"Showing **{len(filtered_kb)}** of **{len(kb_df)}** conditions.")

    for _, row in filtered_kb.iterrows():
        cls = row["Class_Name"]
        with st.expander(f"{row['Disease_ID']} • {row['Plant_Crop']} — {row['Disease_Name']} ({row['Pathogen_Type']} | Severity: {row['Severity_Level']})"):
            c_img, c_txt = st.columns([1, 2.5])
            c_img.image(str(sample_paths[cls]), caption=cls, use_container_width=True)
            with c_txt:
                st.markdown(f"**Symptoms:** {row['Typical_Symptoms']}")
                st.markdown(f"**Favorable Conditions:** {row['Favorable_Conditions']} • **Season:** {row['Common_Season']}")
                st.markdown(f"**Organic Treatment:** {row['Organic_Treatment']}")
                st.markdown(f"**Chemical Treatment:** {row['Chemical_Treatment']}")
                st.markdown(f"**Prevention:** {row['Prevention_Tips']}")
                st.markdown(f"**Estimated Yield Loss Risk:** `{row['Yield_Loss_Risk_Pct']}%`")


# ===========================================================================
# TAB 3: DASHBOARD & EDA
# ===========================================================================
with tab_eda:
    st.markdown("### 📊 Exploratory Data Analysis & Model Evaluation Dashboard")
    st.caption("Visual analytics across `leaf_features_dataset.csv`, `plant_diseases.csv`, and hold-out test evaluation.")

    # Top KPI row
    dk1, dk2, dk3, dk4, dk5 = st.columns(5)
    dk1.metric("Disease Classes", metrics["num_classes"])
    dk2.metric("Total Samples", metrics["total_samples"])
    dk3.metric("CV Features", metrics["num_features"])
    dk4.metric("Best Test Acc", f"{metrics['test_accuracy_pct']:.1f}%")
    dk5.metric("Macro F1-Score", f"{metrics['test_macro_f1_pct']:.1f}%")

    st.divider()

    # Row 1: Model Benchmark + Pathogen Breakdown
    r1c1, r1c2 = st.columns(2)
    with r1c1:
        comp_df = pd.DataFrame(metrics["model_comparison"])
        comp_melt = comp_df.melt(
            id_vars="Model",
            value_vars=["CV_Accuracy_Pct", "Test_Accuracy_Pct", "Test_Macro_F1_Pct"],
            var_name="Metric",
            value_name="Score (%)",
        )
        comp_melt["Metric"] = comp_melt["Metric"].map({
            "CV_Accuracy_Pct": "5-Fold CV Acc",
            "Test_Accuracy_Pct": "Test Accuracy",
            "Test_Macro_F1_Pct": "Test Macro F1",
        })
        fig_comp = px.bar(
            comp_melt,
            x="Model",
            y="Score (%)",
            color="Metric",
            barmode="group",
            title="Model Comparison Benchmark (%)",
            color_discrete_sequence=["#059669", "#0284c7", "#f59e0b"],
        )
        fig_comp.update_layout(yaxis_range=[max(0, comp_melt["Score (%)"].min() - 10), 102], height=370)
        st.plotly_chart(fig_comp, use_container_width=True)

    with r1c2:
        path_counts = kb_df["Pathogen_Type"].value_counts().reset_index()
        path_counts.columns = ["Pathogen_Type", "Count"]
        fig_path = px.pie(
            path_counts,
            names="Pathogen_Type",
            values="Count",
            hole=0.46,
            title="Disease Knowledge Base by Pathogen Type",
            color_discrete_sequence=px.colors.qualitative.Set2,
        )
        fig_path.update_traces(textinfo="percent+label")
        fig_path.update_layout(height=370)
        st.plotly_chart(fig_path, use_container_width=True)

    # Row 2: Top 15 Feature Importances + Crop Sample Distribution
    r2c1, r2c2 = st.columns(2)
    with r2c1:
        imp_df = pd.DataFrame(metrics["feature_importances"]).head(15).iloc[::-1]
        fig_imp = px.bar(
            imp_df,
            x="Importance",
            y="Feature",
            orientation="h",
            title="Top 15 Most Important Computer-Vision Features (Random Forest)",
            color="Importance",
            color_continuous_scale="Tealgrn",
        )
        fig_imp.update_layout(coloraxis_showscale=False, height=420)
        st.plotly_chart(fig_imp, use_container_width=True)

    with r2c2:
        crop_dist = dataset_df.groupby(["Plant_Crop", "Class_Name"]).size().reset_index(name="Samples")
        fig_crop = px.bar(
            crop_dist,
            x="Plant_Crop",
            y="Samples",
            color="Class_Name",
            title="Training Dataset Distribution by Crop & Class",
            labels={"Plant_Crop": "Crop", "Samples": "Labeled Leaf Samples"},
        )
        fig_crop.update_layout(height=420, legend=dict(font=dict(size=10)))
        st.plotly_chart(fig_crop, use_container_width=True)

    # Row 3: Confusion Matrix + ExG vs Severity Scatter
    r3c1, r3c2 = st.columns(2)
    with r3c1:
        cm = np.array(metrics["confusion_matrix"])
        short_labels = [pretty_class_name(c) for c in metrics["class_names"]]
        fig_cm = go.Figure(
            data=go.Heatmap(
                z=cm,
                x=short_labels,
                y=short_labels,
                colorscale="Greens",
                text=cm,
                texttemplate="%{text}",
                hoverongaps=False,
            )
        )
        fig_cm.update_layout(
            title="Hold-Out Test Confusion Matrix",
            xaxis_title="Predicted Label",
            yaxis_title="True Label",
            xaxis_tickangle=-40,
            height=480,
            margin=dict(l=10, r=10, t=45, b=100),
        )
        st.plotly_chart(fig_cm, use_container_width=True)

    with r3c2:
        scatter_df = dataset_df.copy()
        scatter_df["Affected_Area_Pct"] = scatter_df["diseased_area_ratio"] * 100.0
        scatter_df["Display_Name"] = scatter_df["Class_Name"].map(pretty_class_name)
        fig_scat = px.scatter(
            scatter_df,
            x="exg_mean",
            y="Affected_Area_Pct",
            color="Display_Name",
            title="Vegetation Health (ExG) vs Affected Leaf Area (%)",
            labels={"exg_mean": "Mean Excess Green Index (ExG)", "Affected_Area_Pct": "Affected Area (%)"},
            opacity=0.82,
        )
        fig_scat.update_layout(height=480, legend=dict(font=dict(size=10)))
        st.plotly_chart(fig_scat, use_container_width=True)

    # Row 4: Mean Pathology Color-Ratio Heatmap across all 12 classes
    ratio_cols = [
        "healthy_green_ratio",
        "yellow_ratio",
        "brown_ratio",
        "dark_ratio",
        "powdery_white_ratio",
        "rust_ratio",
        "gray_center_ratio",
    ]
    ratio_means = dataset_df.groupby("Class_Name")[ratio_cols].mean() * 100.0
    ratio_means.index = [pretty_class_name(c) for c in ratio_means.index]
    ratio_means.columns = ["Healthy Green", "Yellow", "Brown", "Dark/Black", "Powdery White", "Rust Orange", "Gray Center"]
    fig_hm = px.imshow(
        ratio_means,
        text_auto=".1f",
        color_continuous_scale="YlOrRd",
        aspect="auto",
        title="Mean Symptom Color Ratios (%) by Plant Condition",
    )
    fig_hm.update_layout(height=440)
    st.plotly_chart(fig_hm, use_container_width=True)


# ===========================================================================
# TAB 4: HOW IT WORKS (COLLEGE EVALUATION / VIVA GUIDE)
# ===========================================================================
with tab_guide:
    st.markdown("### 🧠 System Architecture & College Evaluation (Viva) Guide")

    st.markdown(
        """
        ```
        [Leaf Image Upload / Sample Leaf]
                        │
                        ▼
        [1. Normalization & Resize (256 × 256 RGB)]
                        │
                        ▼
        [2. Two-Stage Leaf Segmentation]
            • Background distance from image borders
            • Excess Green (ExG) vegetation cue
            • Morphological closing + hole filling
                        │
                        ▼
        [3. Computer-Vision Feature Extraction (40 Features)]
            • RGB & HSV Color Moments (mean, std)
            • Agronomic Indices: ExG, ExR, NGRDI, VARI
            • Pathology Ratios: Green, Yellow, Brown, Dark, White, Rust, Gray
            • Lesion Morphology: Count, Mean/Max Area, Aspect Ratio, Edge Density
            • Texture & Sharpness: Sobel Gradient, Laplacian Variance, Entropy
                        │
                        ▼
        [4. Scikit-learn Classifier (Auto-selected Best Model)]
            • Benchmarked: Random Forest, Extra Trees, Softmax Regression, Soft-Voting Ensemble
            • Output: Top-5 Probabilities + Confidence %
                        │
                        ▼
        [5. Severity Estimation & Agronomic Advisory Engine]
            • Affected Leaf Area (%) & Severity Tier
            • Diagnostic Overlays + Organic/Chemical Treatments + Exportable Report
        ```
        """
    )

    st.markdown("### 📐 Key Formulas You Can Explain During Evaluation")
    st.markdown(
        """
        <div class="formula-box"><b>Excess Green Index (ExG)</b> = 2·G − R − B &nbsp;&nbsp;(highlights healthy chlorophyll-rich foliage)</div>
        <div class="formula-box"><b>Excess Red Index (ExR)</b> = 1.4·R − G &nbsp;&nbsp;(responds strongly to brown, rust, and necrotic spots)</div>
        <div class="formula-box"><b>NGRDI</b> = (G − R) / (G + R) &nbsp;&nbsp;(Normalized Green-Red Difference Index for plant stress)</div>
        <div class="formula-box"><b>VARI</b> = (G − R) / (G + R − B) &nbsp;&nbsp;(Visible Atmospherically Resistant Index, illumination-robust)</div>
        <div class="formula-box"><b>Sobel Gradient Magnitude</b> = √(Gₓ² + Gᵧ²) &nbsp;&nbsp;(captures sharp lesion boundaries & vein edges)</div>
        <div class="formula-box"><b>Affected Leaf Area (%)</b> = (Diseased Pixels inside Leaf ÷ Total Leaf Pixels) × 100</div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("### 💡 Common Viva Questions & Strong Answers")
    with st.expander("1. Why did you use Computer-Vision Features + Random Forest/Ensemble instead of a huge CNN?"):
        st.write(
            "This system runs 100% locally on any standard laptop CPU with zero GPU or paid APIs, trains in seconds, "
            "and provides **full explainability**—you can literally show the professor the exact segmented leaf, ExG health map, "
            "lesion counts, and feature importances that drove every prediction."
        )
    with st.expander("2. How do you ensure diseased white/black spots aren't removed during background segmentation?"):
        st.write(
            "Our `segment_leaf()` uses a two-stage strategy combining border-background color distance with vegetation cues, "
            "followed by morphological closing and **interior hole-filling**. Even pure white powdery mildew or pitch-black "
            "rot spots inside the leaf silhouette remain preserved in the mask."
        )
    with st.expander("3. What are the honest limitations & future scope?"):
        st.write(
            "- **Current dataset**: The bundled 360-image feature dataset uses botanically patterned synthetic leaves for fast, "
            "zero-download offline execution.\n"
            "- **Real-world field photos**: Complex cluttered backgrounds or overlapping leaves can reduce segmentation accuracy.\n"
            "- **Future upgrade**: Fine-tune a lightweight deep CNN (MobileNetV2 / EfficientNet-B0 via PyTorch or TensorFlow) "
            "on the real-world **PlantVillage** dataset (54,000+ images across 38 classes) and export to ONNX/TFLite for mobile deployment."
        )
    with st.expander("4. How was the dataset evaluated?"):
        st.write(
            f"We used a **Stratified 80/20 train-test split** ({metrics['train_samples']} train / {metrics['test_samples']} test samples) "
            "plus **5-fold Stratified Cross-Validation** to compare Random Forest, Extra Trees, Softmax Regression, and a Soft-Voting Ensemble. "
            f"The selected model (**{metrics['best_model_name']}**) achieved **{metrics['test_accuracy_pct']:.2f}% test accuracy** "
            f"and **{metrics['test_macro_f1_pct']:.2f}% macro F1-score**."
        )
