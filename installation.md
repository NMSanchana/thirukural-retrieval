# 🚀 Installation & Setup Guide

Complete guide to install and run the Multi-Modal Information Retrieval System.

---

## 📋 Prerequisites

Before starting, ensure you have:

- **Python 3.8+** installed
- **pip** package manager
- **Git** (for cloning the repository)
- **4GB+ RAM** (8GB recommended for neural models)
- **Internet connection** (for downloading models and datasets)

### Check Python Version

```bash
python --version
# or
python3 --version
```

Should show Python 3.8 or higher.

---

## 🔧 Installation Steps

### Step 1: Clone or Download the Project

```bash
# If using Git
git clone https://github.com/NMSanchana/thirukural-retrieval


# Or download and extract the ZIP file, then navigate to the folder
```

### Step 2: Create a Virtual Environment (Recommended)

**Windows:**
```bash
python -m venv venv
venv\Scripts\activate
```

**Linux/Mac:**
```bash
python3 -m venv venv
source venv/bin/activate
```

You should see `(venv)` in your terminal prompt.

### Step 3: Upgrade pip

```bash
pip install --upgrade pip
```

### Step 4: Install Dependencies

```bash
pip install -r requirements.txt
```

**Note:** This may take 5-10 minutes as it downloads PyTorch, TensorFlow, and other large packages.

### Step 5: Verify Installation

```bash
python -c "import streamlit; import sentence_transformers; import tensorflow; print('✅ All packages installed successfully!')"
```

---

## 🎯 Running the Application

### Quick Start

```bash
streamlit run app.py
```

The app will automatically:
1. Open in your default browser at `http://localhost:8501`
2. Download the Thirukural dataset on first run
3. Load and cache models for faster subsequent runs

### Alternative Port

If port 8501 is busy:

```bash
streamlit run app.py --server.port 8502
```

---

## 🧪 Testing the System

### Test the Retrieval Engine Directly

```bash
python retrieval_engine.py
```

This will:
- Load the dataset
- Initialize all models
- Run a sample query ("God")
- Display metrics for each model

### Expected Output

```
===========================================================
Testing Multi-Modal Information Retrieval System
===========================================================
Loading Thirukural dataset...
Dataset loaded: 1330 records

Query: 'God'

SBERT:
  Retrieval Time: 0.0234s
  Precision: 0.800
  Recall: 0.667
  F1 Score: 0.727

USE:
  Retrieval Time: 0.0189s
  Precision: 0.800
  Recall: 0.667
  F1 Score: 0.727

TF-IDF+SVM:
  Retrieval Time: 0.0045s
  Precision: 0.600
  Recall: 0.500
  F1 Score: 0.545

TF-IDF+LogReg:
  Retrieval Time: 0.0042s
  Precision: 0.600
  Recall: 0.500
  F1 Score: 0.545
```

---

## 📁 Project Structure

After installation, your directory should look like:

```
multi-modal-ir-system/
├── app.py                      # Main Streamlit application
├── retrieval_engine.py         # Core retrieval engine
├── requirements.txt            # Python dependencies
├── INSTALLATION.md             # This file
├── README.md                   # Project documentation
├── USAGE_GUIDE.md              # Detailed usage instructions
├── TROUBLESHOOTING.md          # Common issues and fixes
│
├── models/                     # Created automatically
│   ├── sbert_embeddings_*.pkl
│   ├── use_embeddings_*.pkl
│   ├── tfidf_svm_*.pkl
│   └── tfidf_logreg_*.pkl
│
└── data/                       # Downloaded automatically
    └── thirukural/
```

---

## 🔍 First Run Behavior

On the **first run**, the system will:

1. **Download Dataset** (~2MB)
   - Thirukural dataset from HuggingFace
   
2. **Download Models** (~400MB total)
   - SBERT: `all-MiniLM-L6-v2` (~90MB)
   - USE: Universal Sentence Encoder (~1GB on disk, ~400MB download)
   
3. **Generate Embeddings** (~1-2 minutes)
   - SBERT embeddings for all texts
   - USE embeddings for all texts
   - TF-IDF features
   
4. **Cache Everything**
   - All embeddings saved to `models/` directory
   - Subsequent runs are **instant** (uses cached data)

**Subsequent runs** use cached data and start in seconds!

---

## 🎨 Customizing Installation

### Install Only CPU Version (Faster, Less Space)

If you don't have a GPU:

```bash
# Uninstall GPU versions
pip uninstall torch tensorflow

# Install CPU-only versions
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install tensorflow-cpu
```

### Minimal Installation (Traditional ML Only)

If you only want TF-IDF models:

```bash
pip install streamlit pandas numpy scikit-learn matplotlib seaborn plotly
```

---

## 🧹 Cleanup & Uninstallation

### Clear Cached Models

```bash
# Windows
rmdir /s models

# Linux/Mac
rm -rf models/
```

### Remove Virtual Environment

```bash
# Deactivate first
deactivate

# Then remove
# Windows
rmdir /s venv

# Linux/Mac
rm -rf venv/
```

### Complete Uninstall

```bash
deactivate
cd ..
# Windows: rmdir /s multi-modal-ir-system
# Linux/Mac: rm -rf multi-modal-ir-system
```

---

## 🆘 Need Help?

- **Installation Issues**: See `TROUBLESHOOTING.md`
- **Usage Questions**: See `USAGE_GUIDE.md`
- **Bug Reports**: Create an issue on GitHub
- **Email**: sanchana19nm@gmail.com

---

## ✅ Verification Checklist

Before reporting issues, verify:

- [ ] Python 3.8+ installed
- [ ] Virtual environment activated
- [ ] All packages installed successfully
- [ ] No error messages during `pip install`
- [ ] Test script runs without errors
- [ ] Port 8501 is available
- [ ] Internet connection active (for first run)

---

## 🎓 Next Steps

After successful installation:

1. Read `USAGE_GUIDE.md` for detailed usage instructions
2. Try the example queries in the app
3. Explore different models and parameters
4. Check out the visualizations and metrics

Happy searching! 🚀