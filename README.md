# PixelGuard-AI-Image-Based-Manufacturing-Defect-Detection
# NEXUS AI - Defect Detection System

## Overview
NEXUS is a production-ready, AI-powered defect detection system for industrial quality control. It leverages:
- Autoencoder-based anomaly detection
- CNN-based defect classification
- Hybrid SSIM + MSE scoring
- Grad-CAM heatmap visualization
- FastAPI backend and modern web frontend

---

## Project Structure

```
MFAI/
├── backend/                  # AI models, training, API
│   ├── api.py                # FastAPI server
│   ├── classifier.py         # CNN training
│   ├── train.py              # Autoencoder training
│   ├── predict.py            # Prediction script
│   ├── data_loader.py        # Data utilities
│   ├── model.py              # Model definitions
│   ├── restructure_dataset.py# Dataset restructuring
│   ├── autoencoder_model.h5  # Trained autoencoder
│   ├── classifier_model.h5   # Trained classifier
│   └── ...
├── dataset/
│   └── capsule/
│       ├── ground_truth/     # Ground truth images
│       ├── test/            # Test images (by class)
│       └── train/           # Training images (by class)
└── frontend/
    └── index.html           # Web UI
```

---

## Features
- Automated dataset restructuring for balanced training
- Robust CNN classifier with data augmentation
- Denoising autoencoder for anomaly detection
- Dual-metric (MSE + SSIM) defect scoring
- Grad-CAM heatmap for explainable AI
- FastAPI backend with `/predict` endpoint
- Responsive frontend with real-time metrics

---

## Quick Start

### 1. Install Requirements
```bash
pip install -r backend/requirements.txt
```

### 2. Prepare Dataset
```bash
cd backend
python restructure_dataset.py
```

### 3. Train Models
```bash
python train.py         # Train autoencoder
python classifier.py    # Train classifier
```

### 4. Run Backend API
```bash
python -m uvicorn api:app --reload --port 8000
```

### 5. Open Frontend
Open `frontend/index.html` in your browser.

---

## API Usage

### POST `/predict`
Send an image file to the API for defect analysis.

**Request:**
```bash
curl -X POST "http://127.0.0.1:8000/predict" -F "file=@image.png"
```

**Response:**
```json
{
  "status": "Normal",
  "class": "Good",
  "confidence": 0.98,
  "mse": 0.000245,
  "ssim": 0.9234,
  "heatmap": "base64_encoded_image"
}
```

---

## Model Details

- **Autoencoder:** Learns to reconstruct defect-free images; high MSE/low SSIM indicates anomaly.
- **CNN Classifier:** Classifies defect type if anomaly detected; uses data augmentation and regularization.
- **Metrics:**
  - **MSE:** Pixel-wise error (threshold: 0.0007)
  - **SSIM:** Structural similarity (threshold: 0.85)
  - **Confidence:** Probability of predicted class
  - **Heatmap:** Grad-CAM visualization of defect regions

---

## Defect Classes
- Good
- Crack
- Faulty Imprint
- Poke
- Scratch
- Squeeze

---

## Configuration
- Thresholds and augmentation parameters are set in `api.py` and `classifier.py`.
- See code comments for tuning guidance.

---

## Tech Stack
- Python 3.8+
- TensorFlow 2.x
- OpenCV
- FastAPI
- scikit-image
- NumPy
- HTML/CSS/JavaScript

---

## Deployment

### Local
```bash
python -m uvicorn api:app --reload --port 8000
```

### Production
```bash
python -m uvicorn api:app --host 0.0.0.0 --port 8000 --workers 4
```

### Docker (Optional)
```dockerfile
FROM python:3.9
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
```

---

## Troubleshooting
| Issue | Solution |
|-------|----------|
| No training samples | Run `restructure_dataset.py` |
| Low accuracy | Increase training data or epochs |
| Models not found | Check `backend/` for .h5 files |
| SSIM import error | `pip install scikit-image` |

---

## License
Proprietary. MVTec dataset integration. See dataset folders for details.

---

## References & Further Reading
- [RETRAINING_GUIDE.md](backend/RETRAINING_GUIDE.md) for advanced usage
- FastAPI, TensorFlow, OpenCV, scikit-image documentation

---

**Version:** 3.0  
**Last Updated:** 2026-04-26  
**Status:** Production Ready
