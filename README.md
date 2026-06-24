# 🎨 Monet Style Transfer using CycleGAN

Transform real-world landscape photographs into beautiful **Monet-style paintings** using a **CycleGAN** implemented from scratch in TensorFlow.

![Python](https://img.shields.io/badge/Python-3.11-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-App-red)
![License](https://img.shields.io/badge/License-MIT-green)

---

# 📌 Overview

This project implements a **CycleGAN** for unpaired image-to-image translation. The model learns to translate ordinary landscape photographs into paintings resembling Claude Monet's artistic style **without requiring paired training data**.

The model was trained using the **Kaggle GAN Getting Started** dataset consisting of Monet paintings and real-world landscape photographs.

The repository also includes a **Streamlit web application** for interactive inference.

---

# ✨ Features

- CycleGAN implementation from scratch using TensorFlow
- Unpaired Image-to-Image Translation
- Residual Generator Network
- PatchGAN Discriminator
- Cycle Consistency Loss
- Identity Loss
- Adversarial Loss
- TensorFlow Checkpoint Support
- Standalone Inference Pipeline
- Streamlit Web Application

---

# 📂 Project Structure

```text
.
├── app.py                     # Streamlit application
├── checkpoints/               # Saved model checkpoints
├── outputs/                   # Generated samples during training
├── src/
│   ├── generator.py
│   ├── discriminator.py
│   ├── losses.py
│   ├── cyclegan.py
│   ├── checkpoints.py
│   ├── data_loader.py
│   ├── inference.py
│   ├── load_generator.py
│   └── train.py
├── README.md
├── requirements.txt
└── pyproject.toml
```

---

# 🏗️ Generator Architecture

```text
Input Image (256×256×3)
        │
        ▼
   7×7 Convolution
        │
        ▼
 Downsample (64 filters)
        │
        ▼
Downsample (128 filters)
        │
        ▼
Downsample (256 filters)
        │
        ▼
 9 Residual Blocks
        │
        ▼
 Upsample (128 filters)
        │
        ▼
 Upsample (64 filters)
        │
        ▼
   7×7 Convolution
        │
        ▼
      Tanh
        │
        ▼
Output Image (256×256×3)
```

---

# 🏗️ Discriminator Architecture

```text
Input Image
      │
      ▼
4×4 Convolution
      │
      ▼
Downsample (64)
      │
      ▼
Downsample (128)
      │
      ▼
Downsample (256)
      │
      ▼
Downsample (512)
      │
      ▼
PatchGAN Output
(Real / Fake Patch Map)
```

---

# 🔄 CycleGAN Workflow

```text
                Photo Domain
                     │
                     ▼
              Generator G
                     │
                     ▼
              Monet Domain
                     │
              Discriminator Y
                     ▲
                     │
              Generator F
                     │
                     ▼
               Photo Domain
              Discriminator X
```

---

# ⚙️ Training Pipeline

```text
Photo Image
      │
      ▼
Generator G
      │
      ▼
Generated Monet
      │
      ▼
Generator F
      │
      ▼
Reconstructed Photo

Cycle Consistency Loss
```

Simultaneously,

```text
Monet Image
      │
      ▼
Generator F
      │
      ▼
Generated Photo
      │
      ▼
Generator G
      │
      ▼
Reconstructed Monet

Cycle Consistency Loss
```

---

# 📉 Loss Functions

### Generator Loss

```text
Generator Loss
      │
      ▼
Fools the discriminator into
classifying generated images
as real.
```

---

### Discriminator Loss

```text
Discriminator Loss
      │
      ▼
Learns to distinguish
between real and generated
images.
```

---

### Cycle Consistency Loss

```text
Cycle Consistency Loss
      │
      ▼
Ensures that translating
an image to the opposite
domain and back reconstructs
the original image.
```

---

### Identity Loss

```text
Identity Loss
      │
      ▼
Encourages generators to
preserve colors and overall
composition when the input
already belongs to the target
domain.
```

---

# 📊 Training Configuration

| Parameter | Value |
|-----------|-------|
| Framework | TensorFlow |
| Image Resolution | 256 × 256 |
| Epochs | 100 |
| Optimizer | Adam |
| Learning Rate | 0.0002 |
| Beta₁ | 0.5 |
| Batch Size | 1 |

---

# 📈 Training Progress

The model was trained for **100 epochs**.

Training samples were periodically saved to monitor qualitative improvements.

---

# 🖼️ Results

## Training Progress

| Epoch 40 | Epoch 70 | Epoch 100 |
|-----------|-----------|------------|
| ![](outputs/epoch_40.png) | ![](outputs/epoch_70.png) | ![](outputs/epoch_100.png) |

---

## Example Style Transfer

| Input Photo | Generated Monet Style |
|--------------|-----------------------|
| *(Add original image)* | ![](outputs/test_output.png) |

---

# 🚀 Running the Project

## Clone the Repository

```bash
git clone https://github.com/Shivansh-thecoder/monet-cyclegan.git

cd monet-cyclegan
```

---

## Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Train the Model

```bash
python src/train.py
```

---

## Run Inference

```bash
python src/inference.py
```

---

## Launch Streamlit App

```bash
streamlit run app.py
```

---

# 📂 Dataset

This project uses the Kaggle competition dataset:

**GAN Getting Started: Monet Style Transfer**

Dataset contains:

- Monet Paintings
- Landscape Photographs

Competition:

https://www.kaggle.com/competitions/gan-getting-started

---

# 🛠️ Technologies Used

- Python
- TensorFlow
- NumPy
- Pillow
- Streamlit
- Kaggle
- Git
- GitHub

---

# 🔮 Future Improvements

- Mixed Precision Training
- TensorFlow SavedModel Export
- ONNX Export
- Docker Deployment
- Hugging Face Spaces Deployment
- Quantized Inference
- Larger Image Resolution (512×512)

---

# 👨‍💻 Author

**Shivansh Shukla**

GitHub: https://github.com/Shivansh-thecoder

---

# ⭐ If you found this project helpful, consider giving it a star!