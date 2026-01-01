# NanoRay V2: Distilling Vision Transformers for Edge Medical AI 🫁📱

**Kabir Thayani** 

![Comparison](results/Head_to_Head_Comparison.png)

## 🔬 Abstract
While Vision Transformers (ViTs) achieve state-of-the-art performance in medical diagnostics, they are too heavy for edge devices (smartphones, portable X-ray machines). **NanoRay V2** bridges this gap by distilling an **86M-parameter ViT-Base** into a tiny **2.5M-parameter MobileNetV3**. 

By using a **Cross-Architecture Knowledge Distillation** pipeline, we force the mobile student to learn the "Global Attention" patterns of the Transformer. The result is a student model (**84.19%**) that outperforms its own teacher (**83.96%**) and runs natively on CPUs.

## 🏆 Key Results
| Model | Parameters | Accuracy | F1-Score |
| :--- | :--- | :--- | :--- |
| **ViT Teacher** | 86M | 83.96% | 0.8307 |
| **MobileNet (Baseline)** | 2.5M | 83.29% | 0.8236 |
| **NanoRay V2 (Ours)** | **2.5M** | **84.19%** | **0.8268** |

## 📂 Project Structure
```text
NanoRay_V2/
├── paper/               # Full Research Paper (PDF & LaTeX)
├── notebooks/           # Jupyter Notebooks for Training & Analysis
├── models/              # Saved Model Weights (Student Only)
├── results/             # Generated Heatmaps & CSV Metrics
├── requirements.txt     # Python dependencies
└── data/                # Data folder (Not included in repo)
```

## 🚀 Quick Start
### 1. Setup
```bash
git clone https://github.com/Kabirofficial/NanoRay_V2.git
cd NanoRay_V2
pip install -r requirements.txt
```

### 2. Download Data
This project uses the **RSNA Pneumonia Detection Challenge** dataset.
1. Download the data from [Kaggle RSNA Pneumonia Detection](https://www.kaggle.com/c/rsna-pneumonia-detection-challenge/data).
2. Place the `stage_2_train_images` folder and `stage_2_train_labels.csv` into a folder named `data/`.

### 3. Reproduce Results
Run the notebooks in the following order:

1. `01_Data_Prep.ipynb`: Converts DICOMs to PNGs and creates train/test splits.
2. `02_train_ViT_teacher.ipynb`: Trains the heavy ViT Teacher (86M params).
   > **Note:** The teacher weights are >300MB and are not included in this repo. Running this notebook generates them locally.
3. `03_baseline_student.ipynb`: Trains a standard MobileNetV3 (Baseline).
4. `04_distillation.ipynb`: The Core Innovation. Distills ViT knowledge into NanoRay V2.
5. `06_Head_to_Head.ipynb`: Generates the Grad-CAM visualization comparison.

## 📄 Research Paper
Read the full technical report: [NanoRay_V2_Paper.pdf](paper/NanoRay_V2.pdf)

For research inquiries, please contact: thayanikabir.official@gmail.com
