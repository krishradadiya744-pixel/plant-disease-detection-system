# 🌿 LeafGuard AI — Plant Disease Detection System

A complete, 100% local, submission-ready AI web application built with **Python, Streamlit, NumPy, Pillow, Scikit-learn, and Plotly** for detecting plant leaf diseases, visualizing affected regions, estimating severity, and providing organic & chemical treatment recommendations.

No paid API keys, cloud services, or GPU required.

---

## ✨ Features

- **Leaf Image Upload & Sample Leaf Mode**: Upload JPG/PNG/WEBP leaf photos or test immediately using 12 built-in sample leaf classes (plus randomized variations).
- **Computer-Vision Diagnostics**: Displays **Original Leaf**, **Segmented Leaf** (background removed), **Disease Severity Heatmap**, **Lesion Mask Highlight**, and **Excess Green (ExG) Vegetation Health Index Map**.
- **ML Classification & Top-5 Predictions**: Compares **Random Forest**, **Extra Trees**, **SVM (RBF)**, and a **Soft-Voting Ensemble** across 40 extracted color, vegetation-index, lesion-morphology, shape, and texture features.
- **Crop Filter & Sensitivity Slider**: Optional crop filter for higher accuracy on known crops and adjustable early-stage lesion sensitivity.
- **Actionable Agronomic Report**: Symptoms, favorable conditions, organic & chemical treatments, prevention tips, yield-loss risk, and downloadable `.md` report.
- **Disease Library Tab**: Searchable & filterable reference knowledge base for all 12 plant conditions (`plant_diseases.csv`).
- **Dashboard & EDA Tab**: Interactive Plotly charts including Model Benchmark Comparison, Pathogen Breakdown, Top 15 Feature Importances, Crop/Class Distribution, Confusion Matrix, ExG vs Severity Scatter Plot, and Mean Symptom Color-Ratio Heatmap.
- **How It Works (Viva Guide) Tab**: System architecture, formulas (`ExG`, `ExR`, `NGRDI`, `VARI`, `Sobel`), and common evaluation Q&A.

---

## 📁 Project Structure

```text
plant-disease-detection-system/
├── app.py                        # Main interactive Streamlit web application
├── feature_extractor.py          # CV segmentation, 40 feature extractors & diagnostic overlays
├── sample_leaf_renderer.py       # Pure-Pillow generator for realistic sample leaves
├── generate_data.py              # Builds sample_images/ & leaf_features_dataset.csv (360 rows)
├── ml_models.py                  # Pure-NumPy RF, Extra Trees, Softmax Regression & Ensemble
├── train_model.py                # Benchmarks 4 ML models & saves model artifacts
├── plant_diseases.csv            # 12-class agronomic disease knowledge base
├── requirements.txt              # Exact Python dependencies
├── sample_images/                # 12 pre-generated sample leaf PNGs
└── model/                        # Auto-created on training (joblib model + evaluation JSON)
```

---

## 🚀 Exact Run Instructions

### 1. Open terminal in the project folder
```bash
cd C:\Users\krish\.gemini\antigravity\scratch\plant-disease-detection-system
```

### 2. Create & activate a virtual environment (recommended)
**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```
*(macOS / Linux: `python3 -m venv .venv && source .venv/bin/activate`)*

### 3. Install required packages
```bash
pip install -r requirements.txt
```

### 4. Generate the feature dataset & train the ML model
```bash
python generate_data.py
python train_model.py
```
*(Optional — `app.py` will also auto-run these steps on first launch if `model/` or `leaf_features_dataset.csv` is missing.)*

### 5. Launch the Streamlit web app
```bash
streamlit run app.py
```
Open the local URL printed in the terminal (usually `http://localhost:8501`).

---

## 🌱 Supported Plant Disease Classes (12)

1. `Tomato___Healthy`
2. `Tomato___Early_Blight`
3. `Tomato___Late_Blight`
4. `Tomato___Yellow_Leaf_Curl`
5. `Tomato___Septoria_Leaf_Spot`
6. `Potato___Healthy`
7. `Corn___Common_Rust`
8. `Grape___Black_Rot`
9. `Apple___Powdery_Mildew`
10. `Apple___Apple_Scab`
11. `Bell_Pepper___Bacterial_Spot`
12. `Corn___Northern_Leaf_Blight`

---

## ☁️ Free Cloud Deployment (Streamlit Community Cloud)

1. Push this folder to a public GitHub repository (e.g., `leafguard-ai`):
   ```bash
   git remote add origin https://github.com/<your-username>/leafguard-ai.git
   git push -u origin main
   ```
2. Open https://share.streamlit.io and sign in with GitHub.
3. Click **Create app** / **New app**:
   - **Repository:** `<your-username>/leafguard-ai`
   - **Branch:** `main`
   - **Main file path:** `app.py`
4. Click **Deploy!** — Your app will go live in ~60 seconds with a permanent public URL.

### Deploy via Docker (Any VPS / Render / Hugging Face Spaces)
```bash
docker build -t leafguard-ai .
docker run -p 8501:8501 leafguard-ai
```

---

## 🔮 Future Scope

- Fine-tune a lightweight pretrained CNN (**MobileNetV2** or **EfficientNet-B0** using PyTorch/TensorFlow) on the real-world **PlantVillage** dataset (54,000+ photographs across 38 classes) for even stronger generalization to cluttered outdoor photos.
