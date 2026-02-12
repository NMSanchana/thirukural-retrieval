# 🔍 Multi-Modal Information Retrieval System

A comprehensive information retrieval system that benchmarks and compares neural embedding models (SBERT, USE) and traditional machine learning approaches (TF-IDF+SVM, TF-IDF+LogReg) for semantic search tasks on the Thirukural dataset.


## 🎯 Overview

This project implements a **Multi-Modal Information Retrieval System** that:

✨ Compares **4 different retrieval models** simultaneously  
📊 Provides **comprehensive performance analytics** with Precision, Recall, and F1-Score  
⚡ Offers **real-time semantic search** capabilities  
🎨 Features an **interactive Streamlit dashboard**  
📈 Includes **visualization tools** for model comparison  

### Why This Project?

- **Educational**: Learn how different IR models work
- **Comparative**: Benchmark neural vs traditional approaches
- **Production-Ready**: Complete with testing, documentation, and error handling
- **Extensible**: Easy to add new models and datasets

---

## ✨ Features

### Core Functionality
- 🔄 **Multi-Model Comparison**: Run all 4 models simultaneously
- 🎯 **Semantic Search**: Advanced similarity-based retrieval
- 📊 **Performance Analytics**: Detailed metrics and visualizations
- ⚡ **Fast Retrieval**: Optimized with caching
- 🎨 **Modern UI**: Clean, intuitive Streamlit interface

### Advanced Features
- 📈 **Radar Charts**: Visual performance comparison
- 🔍 **Ground Truth Matching**: Automatic relevance detection
- 📉 **Speed Benchmarking**: Compare retrieval times
- 💾 **Smart Caching**: Models and embeddings cached for speed
- 🎪 **Batch Processing**: Support for multiple queries
- 🔐 **Robust Error Handling**: Comprehensive error management

---

## 🤖 Models Implemented

### 1. SBERT (Sentence-BERT)
- **Type**: Neural Embedding Model
- **Architecture**: `all-MiniLM-L6-v2`
- **Size**: ~90MB
- **Strength**: Superior semantic understanding
- **Best For**: Semantic similarity tasks, contextual search
- **Speed**: Medium (~0.02-0.05s per query)

### 2. Universal Sentence Encoder (USE)
- **Type**: Neural Embedding Model
- **Architecture**: TensorFlow Hub v4
- **Size**: ~400MB download, ~1GB on disk
- **Strength**: Multilingual support, robust encodings
- **Best For**: Cross-lingual search, diverse text types
- **Speed**: Medium (~0.02-0.04s per query)

### 3. TF-IDF + SVM
- **Type**: Traditional Machine Learning
- **Architecture**: TF-IDF Vectorizer + Linear SVC
- **Size**: ~10MB
- **Strength**: Fast, interpretable, keyword-focused
- **Best For**: Large-scale retrieval, exact matching
- **Speed**: Very Fast (~0.001-0.01s per query)

### 4. TF-IDF + Logistic Regression
- **Type**: Traditional Machine Learning
- **Architecture**: TF-IDF Vectorizer + Multinomial LogReg
- **Size**: ~10MB
- **Strength**: Probabilistic outputs, efficient
- **Best For**: Ranking tasks, probability-based retrieval
- **Speed**: Very Fast (~0.001-0.01s per query)

---

## 🚀 Quick Start

### Prerequisites

- Python 3.8 or higher
- pip package manager
- 4GB+ RAM (8GB recommended)
- Internet connection (first run only)

### Installation (3 Steps)

```bash
# 1. Clone/Download and navigate to directory


# 2. Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or
venv\Scripts\activate     # Windows

# 3. Install dependencies
pip install -r requirements.txt
```

### Run the Application

**Option 1: Automated (Recommended)**
```bash
# Linux/Mac
bash start.sh

# Windows
start.bat
```

**Option 2: Manual**
```bash
# Activate virtual environment first
streamlit run app.py
```

The app will open at **http://localhost:8501**

### Test the System

```bash
python test_system.py
```

---

## 💻 Installation

### Detailed Installation Guide

**Step 1: System Requirements**
```bash
# Check Python version
python --version  # Should be 3.8+

# Check available disk space
df -h  # Need ~2GB for models
```

**Step 2: Virtual Environment**
```bash
# Create
python -m venv venv

# Activate
source venv/bin/activate  # Linux/Mac
venv\Scripts\activate     # Windows

# Verify
which python  # Should point to venv
```

**Step 3: Install Dependencies**
```bash
# Upgrade pip
pip install --upgrade pip

# Install all packages
pip install -r requirements.txt

# Verify installation
python -c "import streamlit; import sentence_transformers; import tensorflow; print('✅ Success!')"
```

**Step 4: First Run Setup**
```bash
# Test the system
python test_system.py

# Run the app
streamlit run app.py
```

**First Run Behavior:**
- Downloads Thirukural dataset (~2MB) - 10-30 seconds
- Downloads SBERT model (~90MB) - 1-2 minutes  
- Downloads USE model (~400MB) - 2-5 minutes
- Generates embeddings - 1-3 minutes
- **Subsequent runs are instant!** (uses cache)

See [INSTALLATION.md](INSTALLATION.md) for detailed instructions.

---

## 📖 Usage

### Basic Usage

1. **Launch the app**: `streamlit run app.py`
2. **Configure search** in the sidebar:
   - Select column (English, Kural, Transliteration)
   - Enter query text
   - Choose model(s)
   - Set number of results
3. **Click "Run Search"**
4. **View results** and metrics

### Example Queries

**For English Text:**
```
"God"
"virtue and wisdom"
"importance of learning"
"path of righteousness"
```

**For Tamil Text (Kural column):**
```
"அறம்"     # Virtue
"கல்வி"    # Education
"இறைவன்"  # God
```

### Understanding Results

**Metrics Explained:**

- **Precision**: `True Positives / (True Positives + False Positives)`
  - How many retrieved results were relevant?
  - High precision = few irrelevant results

- **Recall**: `True Positives / (True Positives + False Negatives)`
  - How many relevant items were retrieved?
  - High recall = found most relevant items

- **F1 Score**: `2 × (Precision × Recall) / (Precision + Recall)`
  - Balanced measure of Precision and Recall
  - 0.8-1.0 = Excellent, 0.6-0.8 = Good

**Interpreting Visualizations:**

- **Radar Chart**: Bigger area = better overall performance
- **Speed Comparison**: Shorter bars = faster retrieval
- **Confusion Matrix**: Shows prediction accuracy breakdown

See [USAGE_GUIDE.md](USAGE_GUIDE.md) for comprehensive usage instructions.

---

## 🏗️ Project Structure

```
multi-modal-ir-system/
│
├── 📄 Core Application Files
│   ├── app.py                      # Main Streamlit application
│   ├── retrieval_engine.py         # Core retrieval engine with all models
│   └── requirements.txt            # Python dependencies
│
├── 📚 Documentation
│   ├── README.md                   # This file
│   ├── INSTALLATION.md             # Detailed installation guide
│   ├── USAGE_GUIDE.md              # Comprehensive usage instructions
│   └── TROUBLESHOOTING.md          # Common issues and solutions
│
├── 🧪 Testing & Scripts
│   ├── test_system.py              # System validation tests
│   ├── start.sh                    # Linux/Mac startup script
│   └── start.bat                   # Windows startup script
│
├── 💾 Generated Directories (auto-created)
│   ├── models/                     # Cached models and embeddings
│   │   ├── sbert_embeddings_*.pkl
│   │   ├── use_embeddings_*.pkl
│   │   ├── tfidf_svm_*.pkl
│   │   └── tfidf_logreg_*.pkl
│   │
│   └── data/                       # Downloaded datasets
│       └── thirukural/
│
└── 🔧 Configuration (optional)
    └── .streamlit/
        └── config.toml             # Streamlit settings
```

### Key Components

**`retrieval_engine.py`** (600+ lines)
- `ThirukuralRetriever` class
- Model initialization methods
- Retrieval algorithms
- Metrics calculation
- Caching system

**`app.py`** (500+ lines)
- Streamlit UI
- Interactive visualizations
- Results display
- Performance dashboards

**`test_system.py`** (400+ lines)
- Package validation
- Model testing
- Integration tests
- System diagnostics

---

## 📚 Documentation

Complete documentation is available:

| Document | Description |
|----------|-------------|
| [INSTALLATION.md](INSTALLATION.md) | Step-by-step installation guide |
| [USAGE_GUIDE.md](USAGE_GUIDE.md) | How to use the system |
| [TROUBLESHOOTING.md](TROUBLESHOOTING.md) | Common issues and fixes |

---

## 📊 Performance Metrics

### Evaluation Metrics

The system uses standard Information Retrieval metrics:

1. **Precision**: Accuracy of retrieved results
2. **Recall**: Coverage of relevant results
3. **F1 Score**: Harmonic mean of Precision and Recall
4. **Retrieval Time**: Speed of retrieval
5. **Confusion Matrix**: TP, FP, FN breakdown

### Typical Performance

**On Thirukural Dataset (1,330 documents):**

| Model | Precision | Recall | F1 Score | Speed |
|-------|-----------|--------|----------|-------|
| SBERT | 0.75-0.85 | 0.70-0.80 | 0.72-0.82 | ~0.03s |
| USE | 0.70-0.80 | 0.65-0.75 | 0.67-0.77 | ~0.02s |
| TF-IDF+SVM | 0.60-0.70 | 0.55-0.65 | 0.57-0.67 | ~0.005s |
| TF-IDF+LogReg | 0.60-0.70 | 0.55-0.65 | 0.57-0.67 | ~0.005s |

*Results vary based on query type and relevance criteria*

---

## 🛠️ Technologies Used

### Core Technologies
- **Python 3.8+**: Programming language
- **Streamlit 1.31**: Web application framework
- **NumPy & Pandas**: Data manipulation

### Machine Learning & NLP
- **Sentence-Transformers**: SBERT implementation
- **TensorFlow & TensorFlow Hub**: USE model
- **Scikit-learn**: Traditional ML models
- **HuggingFace Datasets**: Dataset management

### Visualization
- **Matplotlib**: Static plots
- **Seaborn**: Statistical visualizations  
- **Plotly**: Interactive charts

### Deep Learning
- **PyTorch**: SBERT backend
- **TensorFlow**: USE backend

---

## 💡 Examples

### Example 1: Basic Search

```python
# In the Streamlit app
Column: english
Query: "wisdom"
Model: All Models
Top-N: 5
```

**Expected Output:**
- Ground truth: 3-5 matches
- SBERT: Best semantic matches
- USE: Similar results to SBERT
- TF-IDF models: Keyword-based matches

### Example 2: Comparative Analysis

```python
# Compare models on specific query
Query: "path of virtue"

Results:
- SBERT: F1=0.82 (understands "path" + "virtue")
- USE: F1=0.78 (similar semantic understanding)
- SVM: F1=0.65 (keyword matching)
- LogReg: F1=0.63 (keyword matching)
```

### Example 3: Speed Benchmarking

```python
# Large result set
Top-N: 20

Speed Results:
- SBERT: 0.045s
- USE: 0.038s
- SVM: 0.008s
- LogReg: 0.007s
```

---

## 🔧 Troubleshooting

### Common Issues

**Problem: "ModuleNotFoundError"**
```bash
Solution: Activate virtual environment
source venv/bin/activate
pip install -r requirements.txt
```

**Problem: "Port 8501 already in use"**
```bash
Solution: Use different port
streamlit run app.py --server.port 8502
```

**Problem: "CUDA out of memory"**
```bash
Solution: Force CPU usage
export CUDA_VISIBLE_DEVICES=""
streamlit run app.py
```

**Problem: Slow first run**
```bash
Expected: First run downloads models (5-10 min)
Subsequent runs use cache (instant)
```

---

## 🤝 Contributing

Contributions are welcome! Here's how:

1. **Fork** the repository
2. **Create** a feature branch
   ```bash
   git checkout -b feature/AmazingFeature
   ```
3. **Commit** your changes
   ```bash
   git commit -m 'Add some AmazingFeature'
   ```
4. **Push** to the branch
   ```bash
   git push origin feature/AmazingFeature
   ```
5. **Open** a Pull Request

### Coding Standards
- Follow PEP 8 style guide
- Add docstrings to all functions
- Include type hints where appropriate
- Write tests for new features
- Update documentation

---

## 📈 Future Enhancements

- [ ] Add Dense Passage Retrieval (DPR)
- [ ] Implement ColBERT for token-level matching
- [ ] Support for custom datasets
- [ ] Query expansion and reformulation
- [ ] Multi-modal retrieval (text + images)
- [ ] Cross-lingual retrieval
- [ ] Active learning for relevance feedback
- [ ] Export functionality (CSV, JSON, PDF)
- [ ] A/B testing framework
- [ ] REST API wrapper
- [ ] Docker containerization

---

## 📄 License

This project is licensed under the MIT License.

```
MIT License

Copyright (c) 2024 Sanchana

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.
```

---

## 👏 Acknowledgments

- **Thirukural Dataset**: [Selvakumarduraipandian](https://huggingface.co/datasets/Selvakumarduraipandian/Thirukural)
- **Sentence-Transformers**: [UKPLab](https://github.com/UKPLab/sentence-transformers)
- **Universal Sentence Encoder**: [Google Research](https://tfhub.dev/google/universal-sentence-encoder/4)
- **HuggingFace**: Dataset hosting and transformers library
- **Streamlit**: Amazing framework for ML applications

---

## 📧 Contact

**Project Maintainer**: Sanchana

- **Email**: sanchana19nm@gmail.com
- **GitHub**: [@sanchana]https://github.com/NMSanchana/

---

## 📊 Project Stats

![Lines of Code](https://img.shields.io/badge/Lines%20of%20Code-2500%2B-blue)
![Models](https://img.shields.io/badge/Models-4-green)
![Documentation](https://img.shields.io/badge/Documentation-Comprehensive-orange)

---

## 🎓 Learn More

### Resources
- [Sentence-BERT Paper](https://arxiv.org/abs/1908.10084)
- [Universal Sentence Encoder](https://arxiv.org/abs/1803.11175)
- [TF-IDF Explanation](https://en.wikipedia.org/wiki/Tf%E2%80%93idf)
- [Information Retrieval Metrics](https://en.wikipedia.org/wiki/Evaluation_measures_(information_retrieval))

### Related Projects
- [Sentence Transformers Library](https://www.sbert.net/)
- [TensorFlow Hub](https://tfhub.dev/)
- [Streamlit Gallery](https://streamlit.io/gallery)

---


