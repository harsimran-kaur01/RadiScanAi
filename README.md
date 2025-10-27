# 🩺 RadiScanAi - Medical Grade Edition

[![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.12-FF6F00?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Flask](https://img.shields.io/badge/Flask-2.3-000000?logo=flask&logoColor=white)](https://flask.palletsprojects.com/)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

---

## 💡 Overview
**RadiScanAi** is an AI-powered **Chest CT Scan Analysis System** designed to assist clinicians in early detection and triage of lung cancer.  
---

## 🩺 Features

- ✅ Detects **adenocarcinoma**, **large cell carcinoma**, **squamous cell carcinoma**, and **normal scans**  
- ⚠️ Flags **low-confidence predictions** (<70%) for radiologist review  
- 🩻 Generates **clinical reports** with severity, staging, and follow-up recommendations  
- 💊 Provides **treatment options & guidelines** for each cancer type  
- 🌐 Web-based **interactive interface** for uploading CT scans and viewing results  
- 🔒 **Encrypted and decentralized database** for patient data  

---

## 🖼 Demo

![Sample Prediction](images/1.png)
![Sample Prediction](images/2.png)
![Sample Prediction](images/3.png)
![Sample Prediction](images/4.png)
![Sample Prediction](images/5.png)
![Sample Prediction](images/6.png)
![Sample Prediction](images/7.png)



---

## ⚡ Quick Start

1. **Clone the repository**
```bash
git clone https://github.com/yourusername/RadiScanAi.git
cd RadiScanAi
---
```
2. **Setup Python environment**
```bash
python -m venv venv
source venv/bin/activate  # Linux/macOS
venv\Scripts\activate     # Windows
pip install -r requirements.txt
```
3. **Extract dataset**
```bash
python scripts/data_preperation.py
```
4. **Run the Clinical Decision Support System**
```bash
python scripts/clinical_analysis.py
```
5. **Run the web interface**
<br>
Make sure Flask or FastAPI is installed
<br>
```bash
python app.py
```

## 🛠 Technology Stack

Python 3.10

TensorFlow 2.x / Keras for deep learning

Flask / FastAPI for web interface

TailwindCSS + Lucide Icons for modern UI

Cryptography for encrypted patient data storage
## 🧠 Model Files

Due to GitHub's 100 MB file size limit, all trained model files and archives are hosted externally on **Google Drive**.  
You can download them from the links below ⬇️  

| File | Description | Download Link |
|------|--------------|----------------|
| `best_custom_model.h5` | Optimized CNN model for lung cancer classification | [📥 Download from Google Drive](https://drive.google.com/file/d/1tEzfVgVbkQz4BQQnF1NyfqpdqXg4Nb9M/view?usp=sharing) |
| `chest_ct_model.h5` | Baseline model trained on chest CT dataset | [📥 Download from Google Drive](https://drive.google.com/file/d/1gUTXcEqkOI7FmV0_AT2hzlEftc_Z1LRI/view?usp=sharing) |
| `final_custom_cnn_model.h5` | Final deployed model for RadiScanAi system | [📥 Download from Google Drive](https://drive.google.com/file/d/1Ii9lFqGn_Ui_94wFrJBCne23VFEgJbwi/view?usp=sharing) |
| `archive.zip` | Compressed project dataset and configuration files | [📥 Download from Google Drive](https://drive.google.com/drive/folders/1UsCSOq_qigYKKWhdQiI2_q9yxBVS-8du?usp=sharing) |

---

> ⚠️ **Note:**  
> - These files are large (100–160 MB each).  
> - Download them before running the `clinical_analysis.py` or web interface (`app.py`).  
> - Ensure they are placed in the `models/` directory before execution.


## 📊 Model Performance

| Metric                         | Value                       |
|--------------------------------|-----------------------------|
| Overall Accuracy                | 64.44%                      |
| Normal Scan Detection Recall    | 100%                        |
| Clinical Utility                | HIGH (screening)            |

- Excellent for normal scan detection → reduces false alarms  
- Prioritizes urgent cases for rapid triage  
- Supports treatment planning and follow-up


⚠️ Disclaimer

This AI system is for assistance only. Always consult a qualified healthcare professional for diagnosis and treatment.
Model predictions may not be accurate for all cases.

📂 Repository Structure
```
RadiScanAi/
├── scripts/             # Core scripts: clinical analysis, data prep, predictions
├── models/              # Trained model files (.h5)
├── results/             # Sample outputs, prediction demos
├── data/                # Dataset and decentralized DB
├── app.py               # Web interface entry point
├── README.md
├── requirements.txt
└── LICENSE
```
## 💖 Contribution
This project is open-source. Feel free to fork, suggest improvements, or contribute enhancements
---


---

## 🚀 Let's Connect

GitHub: [Harsimran Kaur](https://github.com/harsimran-kaur01)

LinkedIn: [Harsimran Kaur](https://www.linkedin.com/in/harsimran-kaur-29b908328/)
