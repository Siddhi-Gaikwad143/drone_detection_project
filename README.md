# 🚁 Drone Detection Project

A deep learning-based drone detection system that identifies **drone presence** and classifies **environmental conditions** (Cloudy, Sunny, Low-light) using a Convolutional Neural Network (CNN) with Adam optimizer.

---

## 📁 Project Structure

```
drone_detection_project/
├── data/
│   ├── processed/
│   │   ├── cloudy/          ← drone images in cloudy condition
│   │   ├── sunny/           ← drone images in sunny condition
│   │   └── low_light/       ← drone images in low-light condition
│   ├── X.npy                ← training images (auto-generated)
│   ├── y.npy                ← training labels (auto-generated)
│   ├── X_test.npy           ← test images (auto-generated)
│   └── y_test.npy           ← test labels (auto-generated)
├── models/
│   ├── cnn_best.h5          ← saved best model (auto-generated)
│   ├── bilstm_best.h5       ← saved BiLSTM model (auto-generated)
│   ├── confusion_matrix.png ← evaluation output (auto-generated)
│   └── training_curves.png  ← training output (auto-generated)
├── src/
│   ├── preprocess.py        ← image loading & .npy generation
│   ├── train.py             ← CNN model training
│   ├── evaluate.py          ← model evaluation & metrics
│   └── predict_image.py     ← single image prediction
├── .gitignore
├── requirements.txt
└── README.md
```

---

## 📌 Overview

| Property       | Details                                |
|----------------|----------------------------------------|
| Task           | Drone Detection + Scene Classification |
| Model          | Convolutional Neural Network (CNN)     |
| Optimizer      | Adam (lr = 0.001)                      |
| Framework      | TensorFlow / Keras                     |
| Language       | Python 3.x                             |
| Input Size     | 64 × 64 × 3 (RGB)                      |
| Output Classes | Cloudy, Sunny, Low-light               |

---

## 🗂️ Dataset

### Dataset Used
This project uses the **Drone Dataset** from Kaggle:

> 📦 **Dataset Name:** Drone Images Dataset  
> 🔗 **Download Link:** https://www.kaggle.com/datasets/dasmehdixtr/drone-dataset-uav  
> 📂 **Alternate Dataset:** https://www.kaggle.com/datasets/rahulbhalley/drone-vs-bird

### Dataset Details

| Property       | Details                              |
|----------------|--------------------------------------|
| Classes        | Cloudy, Sunny, Low-light             |
| Image Format   | JPG / PNG                            |
| Input Size     | Resized to 64 × 64 pixels            |
| Normalization  | Pixel values scaled to [0, 1]        |
| Train/Test     | 80% training / 20% testing           |
| Total Images   | ~500–1000 images (varies by source)  |

### How to prepare the dataset

After downloading from Kaggle, organize images into this structure:

```
data/
└── processed/
    ├── cloudy/
    │   ├── drone_cloudy_001.jpg
    │   ├── drone_cloudy_002.jpg
    │   └── ...
    ├── sunny/
    │   ├── drone_sunny_001.jpg
    │   ├── drone_sunny_002.jpg
    │   └── ...
    └── low_light/
        ├── drone_lowlight_001.jpg
        ├── drone_lowlight_002.jpg
        └── ...
```

> ⚠️ **Note:** The `data/` folder is not included in this repository due to large file size.  
> You must download the dataset separately and place images in the correct subfolders before running the project.

---

## 🧠 Model Architecture

```
Input (64x64x3)
     │
     ▼
Conv2D(32) → BatchNorm → MaxPooling
     │
     ▼
Conv2D(64) → BatchNorm → MaxPooling
     │
     ▼
Conv2D(128) → BatchNorm → MaxPooling
     │
     ▼
Flatten
     │
     ▼
Dense(256) → Dropout(0.5)
     │
     ▼
Dense(128) → Dropout(0.3)
     │
     ▼
Dense(3) → Softmax
```

---

## ⚙️ Setup & Installation

### 1. Clone the repository
```bash
git clone https://github.com/Siddhi-Gaikwad143/drone_detection_project.git
cd drone_detection_project
```

### 2. Create virtual environment
```bash
python -m venv venv
venv\Scripts\activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Download dataset
- Go to https://www.kaggle.com/datasets/dasmehdixtr/drone-dataset-uav
- Download and extract the dataset
- Place images inside `data/processed/cloudy/`, `data/processed/sunny/`, `data/processed/low_light/`

---

## 🚀 How to Run

Run the scripts **in this exact order:**

### Step 1 — Preprocess data
```bash
python src/preprocess.py
```
- Reads images from `data/processed/`
- Resizes each image to 64×64 pixels
- Normalizes pixel values to [0, 1]
- Saves `X.npy`, `y.npy`, `X_test.npy`, `y_test.npy` in `data/`

### Step 2 — Train the model
```bash
python src/train.py
```
- Builds CNN with 3 convolutional blocks
- Uses **Adam optimizer** (lr=0.001)
- Saves best model to `models/cnn_best.h5`
- Saves training curves to `models/training_curves.png`

### Step 3 — Evaluate the model
```bash
python src/evaluate.py
```
- Loads `models/cnn_best.h5`
- Prints classification report (precision, recall, F1-score)
- Saves confusion matrix to `models/confusion_matrix.png`

### Step 4 — Predict on a single image
```bash
python src/predict_image.py "path\to\your\image.jpg"
```
- Detects drone presence (Yes / No)
- Identifies environmental condition
- Shows confidence score for all classes

---

## 📊 Sample Prediction Output

```
=============================================
  Image        : test_drone.jpg
  Drone        : ✅ DETECTED
  Environment  : Cloudy
  Confidence   : 91.34%
=============================================

All class scores:
  Cloudy        91.34%  ████████████████████████████████████
  Low-light      5.21%  ██
  Sunny          3.45%  █
```

---

## 📈 Training Configuration

| Parameter     | Value                  |
|---------------|------------------------|
| Optimizer     | Adam                   |
| Learning Rate | 0.001                  |
| Epochs        | 30 (early stopping)    |
| Batch Size    | 32                     |
| Loss Function | Categorical Crossentropy |
| Metric        | Accuracy               |

---

## 🛠️ Tech Stack

| Tool               | Purpose                     |
|--------------------|-----------------------------|
| Python 3.x         | Core language               |
| TensorFlow / Keras | Model building & training   |
| NumPy              | Array operations            |
| scikit-learn       | Metrics & evaluation        |
| Matplotlib         | Plotting training curves    |
| Seaborn            | Confusion matrix heatmap    |
| OpenCV / Pillow    | Image loading & processing  |

---

## 📄 Requirements

```
tensorflow
numpy
scikit-learn
matplotlib
seaborn
opencv-python
Pillow
```

Install all:
```bash
pip install -r requirements.txt
```

---

## ⚠️ Important Notes

- The `data/` folder is **not included** in this repo (images are too large)
- The `models/*.h5` files are **not included** (generated after training)
- Always run scripts in order: `preprocess → train → evaluate → predict`
- Make sure your virtual environment is **activated** before running any script

---

