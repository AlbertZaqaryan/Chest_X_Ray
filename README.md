# Chest_X_Ray
Chest X-ray image classification for pneumonia detection using Deep Learning and Computer Vision. This project aims to classify chest X-ray images into two categories: NORMAL and PNEUMONIA, using the Kaggle Chest X-Ray Images dataset.

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![YOLO11](https://img.shields.io/badge/YOLO-11-blue)
![Deep Learning](https://img.shields.io/badge/Deep%20Learning-AI-green)
![Computer Vision](https://img.shields.io/badge/Computer%20Vision-Classification-orange)

## Project Overview

This project implements a Deep Learning model for pneumonia
classification using chest X-ray images.

The model is based on Ultralytics YOLO11 and uses Transfer
Learning to classify medical images into two categories:

- **NORMAL** — Chest X-ray without pneumonia.
- **PNEUMONIA** — Chest X-ray labeled as pneumonia.

The main objective is to demonstrate the application of
Artificial Intelligence and Computer Vision in medical
image classification.

## Technologies Used

- Python
- PyTorch
- Ultralytics YOLO11
- Deep Learning
- Transfer Learning
- Computer Vision
- NumPy
- Matplotlib
- Jupyter Notebook

## Dataset

The project uses the Chest X-Ray Images (Pneumonia)
dataset available on Kaggle.

Dataset:
[Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)

The dataset is organized into three subsets:

- **Train** — Model training.
- **Validation** — Model validation during training.
- **Test** — Final model evaluation.

Each subset contains two classes: NORMAL and PNEUMONIA.

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/AlbertZaqaryan/Chest_X_Ray.git
cd Chest_X_Ray
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate the virtual environment.

Windows:

```bash
venv\Scripts\activate
```

macOS / Linux:

```bash
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install ultralytics torch torchvision numpy matplotlib pandas jupyter kaggle
```

## Download the Dataset

The dataset is not included in this repository.
Download it from Kaggle using one of the following methods.

### Method 1 — Manual Download

1. Open the Kaggle dataset page:
   https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia
2. Sign in to your Kaggle account.
3. Click the Download button.
4. Extract the downloaded ZIP archive.
5. Move the chest_xray folder into the project directory.
6. Verify that train, val and test are directly inside
   the chest_xray directory.

### Method 2 — Kaggle API

Install the Kaggle CLI:

```bash
pip install kaggle
```

Open your Kaggle account settings:

https://www.kaggle.com/settings

Navigate to the API section and create an API token.
Configure your credentials according to the official
Kaggle CLI instructions:

https://github.com/Kaggle/kaggle-cli

Download and extract the dataset:

```bash
kaggle datasets download -d paultimothymooney/chest-xray-pneumonia --unzip
```

Never upload your Kaggle API credentials to GitHub.

## Project Structure

After downloading the dataset, the project directory
should have the following structure:

```text
Chest_X_Ray/
│
├── chest_xray/
│   ├── train/
│   │   ├── NORMAL/
│   │   └── PNEUMONIA/
│   │
│   ├── val/
│   │   ├── NORMAL/
│   │   └── PNEUMONIA/
│   │
│   └── test/
│       ├── NORMAL/
│       └── PNEUMONIA/
│
├── runs/
│   └── classify/
│       └── pneumonia/
│           └── yolo11_training/
│
├── Untitled.ipynb
├── yolo11n-cls.pt
└── README.md
```

If the extracted archive contains additional nested
directories, use the folder that directly contains
train, val and test.

## Model Architecture

The project uses YOLO11n-cls, a lightweight image
classification model developed by Ultralytics.

The model uses pretrained weights and Transfer Learning
to adapt to chest X-ray image classification.

- Model: YOLO11n-cls
- Task: Binary image classification
- Framework: PyTorch
- Number of classes: 2
- Pretrained weights: ImageNet

## Model Training

Open the Jupyter Notebook:

```bash
jupyter notebook
```

Open `Untitled.ipynb` and execute the cells.

Alternatively, use the following example to train
the model:

```python
from ultralytics import YOLO
import torch

device = 0 if torch.cuda.is_available() else "cpu"

model = YOLO("yolo11n-cls.pt")

results = model.train(
    data="chest_xray",
    epochs=50,
    imgsz=224,
    batch=32,
    device=device,
    project="runs/classify/pneumonia",
    name="yolo11_training"
)
```

An NVIDIA GPU with CUDA support is recommended for
faster model training.

The training parameters can be adjusted according to
available hardware and project requirements.

## Model Evaluation

Load the best trained model and evaluate it on the
test dataset:

```python
from ultralytics import YOLO

model = YOLO(
    "runs/classify/pneumonia/yolo11_training/weights/best.pt"
)

metrics = model.val(
    data="chest_xray",
    split="test"
)

print("Top-1 Accuracy:", metrics.top1)
```

The model can be evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix
- Training and Validation Loss

## Making Predictions

Use the trained model to classify a new chest X-ray
image.

```python
from ultralytics import YOLO

model = YOLO(
    "runs/classify/pneumonia/yolo11_training/weights/best.pt"
)

results = model.predict(
    source="example.jpeg",
    save=True
)

for result in results:
    class_id = result.probs.top1
    confidence = result.probs.top1conf.item()

    print("Prediction:", result.names[class_id])
    print(f"Confidence: {confidence:.2%}")
```

Replace `example.jpeg` with the path to your image.

## Training Results

Training outputs are stored in:

```text
runs/classify/pneumonia/yolo11_training/
```

Depending on the training configuration, this directory
may contain:

- Trained model weights
- Training metrics
- Validation metrics
- Confusion matrices
- Loss and accuracy plots
- Training configuration

## Future Improvements

- Compare YOLO11 with ResNet, EfficientNet and DenseNet.
- Optimize model hyperparameters.
- Improve dataset balancing and augmentation.
- Implement Grad-CAM visualization.
- Develop a FastAPI prediction API.
- Create a web interface for image classification.
- Deploy the model using Docker.

## References

- [Kaggle Dataset](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)
- [Ultralytics YOLO11](https://docs.ultralytics.com/models/yolo11/)
- [PyTorch Documentation](https://pytorch.org/docs/stable/)
- [Kaggle API](https://github.com/Kaggle/kaggle-cli)

## Medical Disclaimer

This project is intended for educational and research
purposes only. It is not clinically validated and must
not be used as a substitute for professional medical
diagnosis or treatment.

## Author

**Albert Zaqaryan**

- [GitHub](https://github.com/AlbertZaqaryan)

---

If you find this project useful, consider giving the
repository a star.
