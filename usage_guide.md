# 📖 Usage Guide

Complete guide to using the Multi-Modal Information Retrieval System.

---

## 🎯 Quick Start

### Launch the Application

```bash
# Activate virtual environment
source venv/bin/activate  # Linux/Mac
# or
venv\Scripts\activate     # Windows

# Run the app
streamlit run app.py
```

### Access the Dashboard

Open your browser and go to: **http://localhost:8501**

---

## 🖥️ User Interface Overview

### Sidebar (Configuration Panel)

The sidebar contains all search configuration options:

1. **Search Configuration**
   - Column Selection
   - Query Input
   - Model Selection
   - Top-N Results

2. **Advanced Options**
   - Show All Columns
   - Show Confusion Matrix
   - Show Radar Chart

3. **Search Button**
   - Executes the search

### Main Panel (Results Display)

The main panel shows:

1. **Ground Truth Matches** - Exact/partial matches found
2. **Performance Overview** - Average metrics across models
3. **Model Comparisons** - Visual charts and graphs
4. **Detailed Results** - Per-model results and metrics
5. **Metrics Summary Table** - Complete comparison table

---

## 🔍 Using the Search Feature

### Step 1: Select Search Column

Choose which text column to search in:

- **english**: Search in English translations
- **kural**: Search in original Tamil text
- **transliteration**: Search in romanized Tamil

**Example:**
```
Column: english
Query: "virtue"
```

### Step 2: Enter Your Query

Type your search text in the query box.

**Good Query Examples:**
- Single words: `"God"`, `"virtue"`, `"wisdom"`
- Phrases: `"path of righteousness"`, `"true knowledge"`
- Tamil text (if searching 'kural'): `"அறம்"`, `"கல்வி"`

**Tips:**
- Longer queries work better with neural models (SBERT, USE)
- Short keywords work better with TF-IDF models
- Case doesn't matter (searches are case-insensitive)

### Step 3: Choose Model(s)

Select which retrieval model to use:

- **All Models**: Compare all 4 models simultaneously (recommended)
- **SBERT**: Neural embedding model (best semantic understanding)
- **USE**: Universal Sentence Encoder (multilingual support)
- **TF-IDF+SVM**: Traditional ML with SVM classifier
- **TF-IDF+LogReg**: Traditional ML with Logistic Regression

**When to use each:**

| Model | Best For | Strengths | Weaknesses |
|-------|----------|-----------|------------|
| SBERT | Semantic similarity | Deep understanding, context-aware | Slower, needs GPU |
| USE | Multilingual queries | Robust, supports many languages | Medium speed |
| TF-IDF+SVM | Exact keyword matching | Very fast, interpretable | No semantic understanding |
| TF-IDF+LogReg | Probabilistic ranking | Fast, probability scores | Limited semantic capability |

### Step 4: Set Top-N Results

Use the slider to choose how many results to retrieve (1-20).

**Recommended:**
- **5-10**: For focused, high-quality results
- **15-20**: For comprehensive coverage

### Step 5: Run Search

Click the **"🚀 Run Search"** button.

---

## 📊 Understanding the Results

### Ground Truth Matches

Shows how many exact or partial matches were found in the dataset.

```
✅ Ground Truth Matches: 3
Found 3 exact/partial matches in the dataset
```

**What it means:**
- These are the "correct" answers
- Used to calculate Precision, Recall, and F1-Score
- Check "Show Ground Truth Entries" to see them

### Performance Metrics

#### Precision
**What it measures:** Of all results retrieved, how many were relevant?

```
Precision = True Positives / (True Positives + False Positives)
```

**Example:** 
- Retrieved 10 results
- 8 were relevant (True Positives)
- 2 were not relevant (False Positives)
- Precision = 8/(8+2) = 0.80 = 80%

**High Precision = Few irrelevant results**

#### Recall
**What it measures:** Of all relevant items, how many were retrieved?

```
Recall = True Positives / (True Positives + False Negatives)
```

**Example:**
- 12 total relevant items exist
- Retrieved 8 of them (True Positives)
- Missed 4 of them (False Negatives)
- Recall = 8/(8+4) = 0.67 = 67%

**High Recall = Found most relevant items**

#### F1 Score
**What it measures:** Harmonic mean of Precision and Recall.

```
F1 = 2 × (Precision × Recall) / (Precision + Recall)
```

**Best when:** You need a balance between Precision and Recall

**Interpretation:**
- **0.8-1.0**: Excellent
- **0.6-0.8**: Good
- **0.4-0.6**: Fair
- **0.0-0.4**: Poor

#### Retrieval Time
**What it measures:** How long it took to retrieve results.

**Typical times:**
- Neural models (SBERT, USE): 0.02-0.05 seconds
- TF-IDF models: 0.001-0.01 seconds

### Confusion Matrix

Shows the breakdown of predictions:

```
                Relevant    Not Relevant
Retrieved       TP (8)      FP (2)
Not Retrieved   FN (4)      TN (-)
```

**Terms:**
- **TP (True Positives)**: Correctly retrieved relevant items ✅
- **FP (False Positives)**: Incorrectly retrieved irrelevant items ❌
- **FN (False Negatives)**: Missed relevant items ⚠️
- **TN (True Negatives)**: Not applicable in retrieval

---

## 📈 Using the Visualizations

### Radar Chart

Compares models across Precision, Recall, and F1 Score.

**How to read:**
- Each model is a different colored polygon
- Larger area = Better overall performance
- Check where models excel or lag

### Speed Comparison Bar Chart

Shows retrieval time for each model.

**What to look for:**
- Shorter bars = Faster retrieval
- TF-IDF models usually fastest
- Neural models slower but more accurate

### Individual Confusion Matrices

One for each model showing prediction breakdown.

**Use case:** Understand where each model makes mistakes

---

## 🎨 Advanced Features

### Batch Processing

Want to test multiple queries? Edit `retrieval_engine.py`:

```python
queries = ["God", "virtue", "wisdom", "knowledge"]

for query in queries:
    results, ground_truth = retriever.compare_models(query, 'english', top_n=5)
    # Process results...
```

### Custom Metrics

Add your own evaluation metrics in `retrieval_engine.py`:

```python
def calculate_metrics(self, retrieved_indices, ground_truth_indices):
    # ... existing code ...
    
    # Add Mean Reciprocal Rank
    mrr = calculate_mrr(retrieved_indices, ground_truth_indices)
    
    return {
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'mrr': mrr  # Custom metric
    }
```

### Export Results

Add export functionality to the app:

```python
# In app.py
if st.button("Download Results as CSV"):
    results_df.to_csv("search_results.csv", index=False)
    st.success("Results exported to search_results.csv")
```

---

## 💡 Example Use Cases

### Use Case 1: Finding Similar Verses

**Goal:** Find verses similar to a given concept

**Steps:**
1. Column: `english`
2. Query: `"the importance of learning"`
3. Model: `All Models`
4. Top-N: `10`
5. Compare which model finds the most relevant verses

### Use Case 2: Multilingual Search

**Goal:** Search using Tamil text

**Steps:**
1. Column: `kural`
2. Query: `"அறம்"` (virtue)
3. Model: `USE` (best for multilingual)
4. Top-N: `5`

### Use Case 3: Speed vs Accuracy Trade-off

**Goal:** Compare fast vs accurate models

**Steps:**
1. Query: `"wisdom"`
2. Model: `All Models`
3. Compare:
   - TF-IDF models (fast but less accurate)
   - Neural models (slow but more accurate)

### Use Case 4: Model Performance Analysis

**Goal:** Which model is best for your use case?

**Steps:**
1. Test with 5-10 different queries
2. Note F1 scores for each model
3. Check speed requirements
4. Choose best model for your needs

---

## 🔧 Configuration Tips

### Optimizing for Speed

```python
# In retrieval_engine.py

# Use smaller embeddings
self.sbert_model = SentenceTransformer('all-MiniLM-L6-v2')  # Fast
# vs
self.sbert_model = SentenceTransformer('all-mpnet-base-v2')  # Accurate but slower
```

### Optimizing for Accuracy

```python
# Increase TF-IDF features
self.tfidf_vectorizer = TfidfVectorizer(
    max_features=5000,  # More features (default: 1000)
    ngram_range=(1, 3)  # Include trigrams (default: (1,2))
)
```

### Memory Optimization

```python
# Reduce batch size for embeddings
embeddings = self.sbert_model.encode(
    texts,
    batch_size=16,  # Smaller batches (default: 32)
    show_progress_bar=True
)
```

---

## 🎓 Best Practices

1. **Start with "All Models"** to see which performs best
2. **Use English column** for most reliable results
3. **Set Top-N to 5-10** for balanced results
4. **Check Ground Truth** to validate metrics
5. **Compare visualizations** to understand trade-offs
6. **Save interesting queries** for future reference
7. **Clear cache** if models seem outdated (`rm -rf models/`)

---

## 📝 Example Queries

### For English Column

```
"God and virtue"
"importance of learning"
"path of righteousness"
"wealth and prosperity"
"love and relationships"
"wisdom and knowledge"
```

### For Kural Column (Tamil)

```
"அறம்"      (virtue)
"கல்வி"     (education)
"இறைவன்"   (God)
"செல்வம்"  (wealth)
"அன்பு"     (love)
```

---

## 🆘 Common Questions

**Q: Why are all models showing low metrics?**
A: Check if your query matches any text in the dataset. Try broader queries.

**Q: Which model is "best"?**
A: Depends on your needs:
- Best accuracy: SBERT
- Best speed: TF-IDF models
- Best multilingual: USE

**Q: Can I add my own dataset?**
A: Yes! Modify `load_dataset()` in `retrieval_engine.py`

**Q: How do I export results?**
A: Click on results table → top-right menu → Download as CSV

---

## 🚀 Next Steps

- Try all example queries
- Test with different models
- Compare metrics and visualizations
- Experiment with parameters
- Read `TROUBLESHOOTING.md` for common issues

Happy searching! 🎯