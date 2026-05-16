# 🫁 Chest X-Ray Pneumonia Detector

A **Streamlit web application** that uses a trained CNN (Convolutional Neural Network) to classify chest X-ray images as **NORMAL** or **PNEUMONIA**.

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://your-app-name.streamlit.app)

---

## 📸 Demo

Upload any chest X-ray image (JPG/PNG) and the model returns:
- **Prediction label** — NORMAL or PNEUMONIA
- **Confidence score** — how certain the model is
- **Class probabilities** — probability for both classes

---

## 🗂️ Project Structure

```
chest-xray-pneumonia/
│
├── app.py                     # Main Streamlit application
├── NP_Pneumonia_detect.h5     # Trained CNN model (add manually — see below)
├── requirements.txt           # Python dependencies
├── packages.txt               # System-level packages (for Streamlit Cloud)
├── .streamlit/
│   └── config.toml            # Streamlit theme & server config
└── README.md
```

---

## 🧠 Model Details

| Property         | Details                          |
|------------------|----------------------------------|
| Architecture     | Custom CNN (Sequential)          |
| Input Shape      | 200 × 200 × 3 (RGB)              |
| Layers           | Conv2D → MaxPool2D (×2) → Dense  |
| Output           | Softmax (2 classes)              |
| Classes          | 0 = NORMAL, 1 = PNEUMONIA        |
| Loss Function    | Sparse Categorical Crossentropy  |
| Optimizer        | Adam                             |
| Training Epochs  | 5                                |
| Dataset Size     | ~5,767 images                    |

---

## ⚙️ Setup — Run Locally

### 1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/chest-xray-pneumonia.git
cd chest-xray-pneumonia
```

### 2. Create a virtual environment
```bash
python -m venv venv
# Windows
venv\Scripts\activate
# Mac/Linux
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Add the model file
Copy your trained model file into the project root:
```
NP_Pneumonia_detect.h5   ← place here
```

> **Note:** The `.h5` file is not included in the repo due to size.  
> Train it yourself using the notebook, or download from the releases.

### 5. Run the app
```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

---

## ☁️ Deploy to Streamlit Cloud

1. Push this repo to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Click **New app** → select your repo → set `app.py` as the main file
4. Upload `NP_Pneumonia_detect.h5` via **Streamlit Secrets** or host on Google Drive

### Uploading the model (recommended approach)

Since `.h5` files can be large, host it externally and download at runtime.

Add this to `app.py` if downloading from Google Drive:

```python
import gdown, os

MODEL_URL  = "https://drive.google.com/uc?id=YOUR_FILE_ID"
MODEL_PATH = "NP_Pneumonia_detect.h5"

if not os.path.exists(MODEL_PATH):
    gdown.download(MODEL_URL, MODEL_PATH, quiet=False)
```

Add `gdown` to `requirements.txt`.

---

## 📦 Dependencies

| Package                   | Purpose                        |
|---------------------------|--------------------------------|
| streamlit                 | Web app framework              |
| tensorflow / keras        | Model loading & inference      |
| opencv-python-headless    | Image preprocessing            |
| Pillow                    | Image reading & conversion     |
| numpy                     | Array operations               |

---

## ⚠️ Disclaimer

> This application is built for **educational purposes only**.  
> It is **not** a substitute for professional medical diagnosis.  
> Always consult a qualified radiologist or physician.

---

## 👩‍💻 Author

**Nupur Zile**  
Data Science | Machine Learning | Deep Learning
