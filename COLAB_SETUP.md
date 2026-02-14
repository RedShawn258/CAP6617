# Google Colab Setup Guide

## 🚀 Quick Start (Complete Setup in 5 Minutes)

### Step 1: Upload Project to Colab

1. Go to [Google Colab](https://colab.research.google.com/)
2. Click **File → Upload Notebook**
3. Create a new notebook or use the cell below

### Step 2: Set Runtime to GPU

- Click **Runtime →  Change runtime type**
- Select **Hardware accelerator: T4 GPU** (or A100 if premium)
- Click **Save**

### Step 3: Clone/Upload Your Code

**Option A: Upload from Local Machine**

```python
# Upload your entire Project folder as a zip
from google.colab import files
uploaded = files.upload()  # Select Project.zip

# Extract
!unzip -q Project.zip
%cd Project
```

**Option B: Clone from GitHub** (if you pushed to GitHub)

```python
!git clone https://github.com/YOUR_USERNAME/CAP6617-Project.git
%cd CAP6617-Project
```

**Option C: Manual Upload** (Use for now)

1. Zip your entire `Project` folder on your Mac
2. Upload to Colab using the file browser (left sidebar)
3. Unzip in Colab

### Step 4: Install Dependencies (Already Satisfied)

```python
# Check what's already available
!pip list | grep -E "torch|torchvision|numpy|matplotlib"

# These should already be installed in Colab!
# torch, torchvision, numpy, matplotlib, scikit-learn, tqdm
```

### Step 5: Download CIFAR-10 (Auto-downloads during training)

CIFAR-10 will auto-download when you run training. CIFAR-C need to be downloaded separately:

```python
# Download CIFAR-C (2.9GB - takes ~5 minutes)
!python3 src/download_data.py
```

---

## 📋 Training Workflow

### **Training: Pre-trained Fine-Tuning (Recommended - 2-3 hours)**

```bash
# Fine-tune pre-trained ResNet-18 for 20 epochs
!python3 -m src.train --pretrained --epochs 20 --lr 0.1
```

**Expected Output:**
- Epoch 1: ~60-70% accuracy
- Epoch 20: ~92-94% accuracy
- Temperature scaling at the end

**Checkpoints saved to:**
- `checkpoints/resnet18_cifar10.pth` (best model)
- `checkpoints/resnet18_cifar10_scaled.pth` (with temperature)

### **Alternative: Train from Scratch (4-6 hours, 200 epochs)**

```bash
# Only if you have time and want max accuracy
!python3 -m src.train --epochs 200 --lr 0.1
```

---

## 🧪 Evaluation Workflow

### **Full Evaluation (All 15 Corruptions)**

```bash
# Run comprehensive evaluation (takes ~15 mins)
!python3 src/evaluate_full.py --arch resnet50 --temp_ablation --temp_ablation
```

**This runs:**
- ✅ E1 & E2: CIFAR-10 baselines (SCP, APS, RAPS, Hybrid)
- ✅ E2b: Temperature scaling ablation
- ✅ E3: All 15 CIFAR-C corruptions × 5 severities
- ✅ E4: Shifted re-calibration (m=50, 100, 500)
- ✅ E5: Mondrian CP
- ✅ Risk-coverage curves

**Results saved to:**
- `checkpoints/results_full.npy`

---

## 📊 Visualization

### **Generate All Plots**

```bash
# Run the analysis notebook
!jupyter nbconvert --to notebook --execute notebooks/analysis_comprehensive.ipynb
```

**Or run in Jupyter:**

1. Open `notebooks/analysis_comprehensive.ipynb`
2. Run all cells
3. Plots saved to `plots/` folder

**5 Main Plots:**
1. `plot1_coverage_calibration.pdf` - Coverage vs Target
2. `plot2_efficiency.pdf` - Set Size vs Coverage
3. `plot3_distribution_shift.pdf` - CIFAR-C degradation
4. `plot4_mondrian.pdf` - Per-class coverage
5. `plot5_recalibration.pdf` - Re-calibration recovery

**Bonus:**
  - `plot_bonus_temp_ablation.pdf` - Temperature scaling effect

---

## 💾 Download Results

### **Download Checkpoints**

```python
from google.colab import files

# Download trained model
files.download('checkpoints/resnet18_cifar10_scaled.pth')

# Download results
files.download('checkpoints/results_full.npy')
```

### **Download All Plots as ZIP**

```python
!zip -r plots.zip plots/
files.download('plots.zip')
```

---

## ⏱️ **Timeline Estimate**

| Task | Time | Notes |
|------|------|-------|
| Setup + CIFAR-C download | 15 min | One-time |
| Fine-tune model (20 epochs) | 2.5 hrs | With T4 GPU |
| Full evaluation | 4 hrs | All 15 corruptions |
| Generate plots | 5 min | Automated |
| **TOTAL** | **~7 hours** | Can run overnight |

---

## 🐛 Troubleshooting

### **Error: CUDA out of memory**

```python
# Reduce batch size
!python3 -m src.train --pretrained --epochs 20 --batch_size 64
```

### **Error: Module not found**

```python
# Make sure you're in the Project directory
%cd /content/Project

# Check src/ exists
!ls src/
```

### **Import Error: src.dataset**

```python
# Train the model (takes ~10-15 mins on A100)
# We recommend ResNet-50 for better performance!
# Hyperparams: Batch Size 128, LR 0.1 (scaled to 0.01 for fine-tuning)
!python3 src/train.py --arch resnet50 --epochs 50 --pretrained --batch_size 128 --lr 0.1 --epochs 20
```

### **CIFAR-C not downloading**

```python
# Manual download
!wget https://zenodo.org/record/2535967/files/CIFAR-10-C.tar
!tar -xf CIFAR-10-C.tar -C data/
```

---

## 📝 **Complete Colab Notebook Template**

```python
# =============================================================================
# CAP6617 Project: Reliable Prediction Sets - Complete Pipeline
# =============================================================================

# 1. Setup
!nvidia-smi  # Check GPU
!pip install -q torch torchvision tqdm  # Already installed usually

# 2. Upload code (do this manually via file browser)
# Or use: from google.colab import files; files.upload()

%cd /content/Project

# 3. Download CIFAR-C
print("Downloading CIFAR-C...")
!python3 src/download_data.py

# 4. Train model (2-3 hours)
print("\n" + "="*60)
print("TRAINING MODEL")
print("="*60)
!python3 -m src.train --pretrained --epochs 20 --lr 0.1 --batch_size 128

# 5. Run evaluation (3-4 hours)
print("\n" + "="*60)
print("RUNNING EVALUATION")
print("="*60)
!python3 -m src.evaluate_full --temp_ablation

# 6. Generate plots (5 min)
print("\n" + "="*60)
print("GENERATING PLOTS")
print("="*60)
!jupyter nbconvert --to notebook --execute notebooks/analysis_comprehensive.ipynb

# 7. Download results
from google.colab import files
!zip -r results.zip checkpoints/ plots/
files.download('results.zip')

print("\n🎉 ALL DONE! Download results.zip and create your report!")
```

---

## ✅ **Checklist Before Submitting**

- [ ] Model trained (92-94% accuracy on CIFAR-10)
- [ ] `results_full.npy` generated
- [ ] All 5 plots created (+ bonus temp ablation)
- [ ] Plots downloaded as PDF and PNG
- [ ] Results table extracted for report
- [ ] Code uploaded to repository

---

## 🎯 **Expected Results** (Reference)

With 20-epoch fine-tuning, you should see:

**CIFAR-10 (α=0.10):**
- SCP-MSP: ~89% coverage, ~2.2 size
- APS: ~85% coverage, ~2.1 size  
- RAPS: ~86% coverage, ~2.1 size
- Hybrid: ~87% coverage, ~2.15 size

**CIFAR-C (severity 5):**
- Coverage degrades to~82-85%

**Re-calibration:**
- m=50: Restores to ~93%
- m=500: Restores to ~92% with smaller sets

---

## 📞 Need Help?

If you encounter any issues:
1. Check the project README.md
2. Verify you're using GPU runtime
3. Ensure you're in the Project directory (`%cd Project`)
4. Run scripts as modules (`python3 -m src.train` not `python3 src/train.py`)

Good luck! 🚀
