<div align="center">

# 🌿 PlantGuard AI

### Deep Learning-Powered Plant Disease Recognition System

![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-UI-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![ONNX](https://img.shields.io/badge/ONNX-Runtime-005CED?style=for-the-badge&logo=onnx&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer_Vision-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)

---

An end-to-end deep learning pipeline that detects **38 plant diseases** across **14 species** from leaf images — featuring computer vision-based disease segmentation, multilingual treatment protocols in **14 Indian languages**, and a premium glassmorphism UI.

</div>

---

## Table of Contents

- [Overview](#overview)
- [Key Features](#key-features)
- [Tech Stack](#tech-stack)
- [Model Architecture](#model-architecture)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
- [Deployment](#deployment)
- [Screenshots](#screenshots)
- [Scripts](#scripts)
- [Contributing](#contributing)
- [License](#license)

---

## Overview

**PlantGuard AI** is a production-grade web application that leverages Convolutional Neural Networks (CNNs) to identify diseases in plant leaves from uploaded photographs. Designed with a focus on Indian agriculture, the system provides actionable treatment recommendations and translates them into regional languages — making plant health diagnostics accessible to farmers across linguistic barriers.

### Highlights

| Metric | Value |
|--------|-------|
| Plant Species Supported | 14 |
| Disease Classes | 38 (37 diseases + 1 healthy per species) |
| Training Images | 70,295 |
| Validation Images | 17,572 |
| Model Parameters | 7.84M (~30 MB) |
| Input Resolution | 128 x 128 RGB |
| Training Accuracy | 98.2% |
| Validation Accuracy | 93.2% |
| Supported Languages | 14 Indian regional languages |

---

## Key Features

### Disease Detection & Classification
- Upload a leaf image (JPG, JPEG, PNG) for instant diagnosis
- CNN classifies across 38 disease/healthy classes
- Displays top-4 predictions with confidence percentages
- Visual health status indicators (healthy/diseased badges)

### Computer Vision Disease Segmentation
- HSV color-space based detection of diseased leaf regions
- Identifies brown/yellow necrotic and chlorotic areas
- Morphological operations for clean mask generation
- Contour detection with bounding box visualization
- Blended overlay showing affected areas

### Multilingual Treatment Protocols
- Curated treatment recommendations for all 38 conditions
- Real-time translation into 14 Indian languages:
  > Hindi, Bengali, Tamil, Telugu, Marathi, Gujarati, Kannada, Malayalam, Punjabi, Odia, Urdu, Nepali, Sinhala, English

### Report Generation
- **PDF Reports** — Multi-page styled documents with diagnosis details, treatment protocols, and translated recommendations
- **Shareable Image Cards** — 800x1200 px report cards designed for social media sharing

### Premium Glassmorphism UI
- Dark theme with emerald/lime accent palette
- Custom CSS with glassmorphism effects (backdrop-filter blur)
- Animated elements (fade-in, slide-in, pulse ring)
- Responsive design with mobile breakpoints
- Custom typography (Plus Jakarta Sans + Space Grotesk)

---

## Tech Stack

| Layer | Technologies |
|-------|-------------|
| **Frontend** | Streamlit, Custom CSS (Glassmorphism) |
| **ML Framework** | TensorFlow / Keras (training), ONNX Runtime (inference) |
| **Computer Vision** | OpenCV (HSV segmentation, contour detection) |
| **Image Processing** | Pillow, NumPy |
| **Translation** | deep-translator (Google Translate API) |
| **Report Generation** | FPDF (PDF), Pillow (image cards) |
| **Model Format** | ONNX (converted from Keras via tf2onnx) |
| **Deployment** | Streamlit Community Cloud, Vercel, GitHub Codespaces |

---

## Model Architecture

The system uses a custom **Convolutional Neural Network** trained on the PlantVillage dataset:

```
Input (128x128x3)
    │
    ├── Conv Block 1: Conv2D(32) → Conv2D(32) → MaxPool2D
    ├── Conv Block 2: Conv2D(64) → Conv2D(64) → MaxPool2D
    ├── Conv Block 3: Conv2D(128) → Conv2D(128) → MaxPool2D
    ├── Conv Block 4: Conv2D(256) → Conv2D(256) → MaxPool2D
    ├── Conv Block 5: Conv2D(512) → Conv2D(512) → MaxPool2D
    │
    ├── Dropout(0.25)
    ├── Flatten
    ├── Dense(1500, ReLU)
    ├── Dropout(0.4)
    └── Dense(38, Softmax)

Total Parameters: 7,842,762 (~29.92 MB)
Optimizer: Adam (lr=0.0001)
Loss: Categorical Cross-Entropy
```

### Training Results

| Epoch | Train Accuracy | Validation Accuracy | Train Loss | Validation Loss |
|-------|---------------|-------------------|-----------|----------------|
| 1 | 96.6% | 95.7% | 0.161 | 0.257 |
| 6 | 97.6% | 96.2% | 0.127 | 0.252 |
| 12 | 98.2% | 95.7% | 0.138 | 0.422 |

---

## Project Structure

```
Plant-Disease-Prediction-Using-Deep-Learning/
│
├── frontend/
│   └── app.py                    # Main Streamlit application (1500+ lines)
│
├── backend/
│   └── cures_dict.py             # Treatment recommendations (38 conditions)
│
├── scripts/
│   ├── train_and_export.py       # Lightweight CNN training + ONNX export
│   ├── convert_to_onnx.py        # Keras → ONNX model conversion
│   ├── accuracy.py               # Model evaluation & confusion matrix
│   ├── test_all.py               # Batch prediction (no normalization)
│   ├── test_scaled.py            # Batch prediction (with normalization)
│   ├── test_notebook_logic.py    # Notebook logic reproduction
│   └── main.py                   # Legacy Streamlit app
│
├── research_docs/
│   ├── training_model.ipynb      # Full training workflow notebook
│   ├── testing_model.ipynb       # Testing & evaluation notebook
│   ├── training_history.json     # Saved training metrics
│   ├── Final synopsis.......docx # Project synopsis
│   └── *.pptx / *.pdf           # Presentations & research papers
│
├── train/                        # Training dataset (38 class folders)
├── valid/                        # Validation dataset (38 class folders)
├── test/                         # Test images (33 samples)
├── assets/                       # Static images & media
│
├── requirements.txt              # Python dependencies
├── runtime.txt                   # Python version (3.11)
├── vercel.json                   # Vercel deployment config
└── .devcontainer/                # GitHub Codespaces config
```

---

## Getting Started

### Prerequisites

- Python 3.11+
- pip

### Installation

```bash
# Clone the repository
git clone https://github.com/your-username/Plant-Disease-Prediction-Using-Deep-Learning.git
cd Plant-Disease-Prediction-Using-Deep-Learning

# Install dependencies
pip install -r requirements.txt

# (Optional) Train and export the model if not present
pip install tensorflow tf2onnx
python scripts/train_and_export.py
```

### Run the Application

```bash
streamlit run frontend/app.py
```

The app will open at `http://localhost:8501`.

### Model Requirements

The app expects `backend/plant_disease_model.onnx` for real predictions. Without it, the app runs in **simulation mode** with illustrative results.

To generate the ONNX model:

```bash
# Option A: Train a lightweight model and export directly
python scripts/train_and_export.py

# Option B: Convert an existing .keras model
python scripts/convert_to_onnx.py
```

---

## Deployment

### Streamlit Community Cloud
- Entry point: `frontend/app.py`
- Auto-deploys on push to `main`

### Vercel
```json
{
  "version": 2,
  "builds": [{ "src": "frontend/app.py", "use": "@vercel/python" }],
  "routes": [{ "src": "/(.*)", "dest": "frontend/app.py" }]
}
```

### GitHub Codespaces
- Pre-configured dev container auto-installs dependencies
- Launches app on port 8501 automatically
- Open in Codespaces to get started instantly

---

## Screenshots

> Screenshots and demo images are available in the `assets/` directory.

| Feature | Preview |
|---------|---------|
| Disease Detection | `assets/tomato.jpg` |
| Leaf Segmentation | `assets/Picture1.jpg` |
| Plant Gallery | `assets/Apple image.jpg` |

---

## Scripts

| Script | Purpose |
|--------|---------|
| `scripts/train_and_export.py` | End-to-end CNN training with ONNX export |
| `scripts/convert_to_onnx.py` | Convert `.keras` model to `.onnx` format |
| `scripts/accuracy.py` | Generate confusion matrix and classification report |
| `scripts/test_all.py` | Batch test all 33 sample images |
| `scripts/test_scaled.py` | Batch test with input normalization |
| `scripts/test_notebook_logic.py` | Reproduce notebook evaluation logic |
| `scripts/main.py` | Legacy application (sidebar navigation) |

---

## Dataset

This project uses the **PlantVillage** dataset (augmented version):

- **Training:** 70,295 RGB images across 38 classes
- **Validation:** 17,572 RGB images across 38 classes
- **Test:** 33 hand-curated images for prediction testing
- **Image Size:** 128 x 128 pixels

### Supported Plant Species

| # | Species | Diseases |
|---|---------|----------|
| 1 | Apple | Apple Scab, Black Rot, Cedar Rust, Healthy |
| 2 | Blueberry | Healthy |
| 3 | Cherry | Powdery Mildew, Healthy |
| 4 | Corn | Cercospora Leaf Spot, Common Rust, Northern Leaf Blight, Healthy |
| 5 | Grape | Black Rot, Esca, Leaf Blight, Healthy |
| 6 | Orange | Huanglongbing (Greening) |
| 7 | Peach | Bacterial Spot, Healthy |
| 8 | Pepper | Bacterial Spot, Healthy |
| 9 | Potato | Early Blight, Late Blight, Healthy |
| 10 | Raspberry | Healthy |
| 11 | Soybean | Healthy |
| 12 | Squash | Powdery Mildew |
| 13 | Strawberry | Leaf Scorch, Healthy |
| 14 | Tomato | 9 diseases + Healthy |

---

## Contributing

Contributions are welcome! Please follow these steps:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

---

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

---

<div align="center">

**Built for Agricultural Sustainability**

[![Made with Streamlit](https://img.shields.io/badge/Made_with-Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io)
[![Powered by TensorFlow](https://img.shields.io/badge/Powered_by-TensorFlow-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)](https://www.tensorflow.org)

</div>
