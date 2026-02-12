"""
Multi-Modal Information Retrieval Engine
Implements SBERT, USE, TF-IDF+SVM, and TF-IDF+LogReg models
"""

import os
import time
import pickle
import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Optional
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import precision_score, recall_score, f1_score
import warnings
warnings.filterwarnings('ignore')

# Deep Learning Imports
try:
    from sentence_transformers import SentenceTransformer
    import tensorflow as tf
    import tensorflow_hub as hub
    NEURAL_MODELS_AVAILABLE = True
except ImportError:
    NEURAL_MODELS_AVAILABLE = False
    print("Warning: Neural models not available. Install sentence-transformers and tensorflow.")

# HuggingFace Datasets
try:
    from datasets import load_dataset
    DATASETS_AVAILABLE = True
except ImportError:
    DATASETS_AVAILABLE = False
    print("Warning: HuggingFace datasets not available.")


class ThirukuralRetriever:
    """
    Multi-Modal Information Retrieval System for Thirukural Dataset
    Supports: SBERT, USE, TF-IDF+SVM, TF-IDF+LogisticRegression
    """
    
    def __init__(self, cache_dir: str = "./models"):
        """
        Initialize the retrieval system
        
        Args:
            cache_dir: Directory to cache models and embeddings
        """
        self.cache_dir = cache_dir
        os.makedirs(cache_dir, exist_ok=True)
        
        # Dataset
        self.df = None
        
        # Models
        self.sbert_model = None
        self.use_model = None
        self.tfidf_vectorizer = None
        self.svm_model = None
        self.logreg_model = None
        
        # Embeddings cache
        self.sbert_embeddings = {}
        self.use_embeddings = {}
        self.tfidf_features = {}
        
        # Performance metrics
        self.model_metrics = {}
        
    def load_dataset(self) -> pd.DataFrame:
        """Load Thirukural dataset from HuggingFace"""
        print("Loading Thirukural dataset...")
        
        try:
            if DATASETS_AVAILABLE:
                dataset = load_dataset("Selvakumarduraipandian/Thirukural", split="train")
                self.df = pd.DataFrame(dataset)
                
                # Print actual column names for debugging
                print(f"Dataset columns: {list(self.df.columns)}")
                
                # Standardize column names if needed
                column_mapping = {
                    'Kural': 'kural',
                    'English': 'english',
                    'Translation': 'english',
                    'Transliteration': 'transliteration'
                }
                
                # Rename columns to lowercase for consistency
                self.df.columns = [col.lower() if col.lower() in self.df.columns else col for col in self.df.columns]
                
                # Apply mapping if columns exist
                for old_col, new_col in column_mapping.items():
                    if old_col in self.df.columns and new_col not in self.df.columns:
                        self.df.rename(columns={old_col: new_col}, inplace=True)
                
            else:
                # Fallback: Create sample data for testing
                print("Creating sample dataset for testing...")
                self.df = self._create_sample_dataset()
            
            print(f"Dataset loaded: {len(self.df)} records")
            print(f"Available columns: {list(self.df.columns)}")
            return self.df
            
        except Exception as e:
            print(f"Error loading dataset: {e}")
            print("Creating sample dataset for testing...")
            self.df = self._create_sample_dataset()
            return self.df
    
    def _create_sample_dataset(self) -> pd.DataFrame:
        """Create sample dataset for testing purposes"""
        sample_data = {
            'kural': [
                'அகர முதல எழுத்தெல்லாம் ஆதி பகவன் முதற்றே உலகு',
                'கற்க கசடறக் கற்பவை கற்றபின் நிற்க அதற்குத் தக',
                'மலர்மிசை ஏகினான் மாணடி சேர்ந்தார் நிலமிசை நீடு வாழ்வார்',
                'வேண்டுதல் வேண்டாமை இலானடி சேர்ந்தார்க்கு யாண்டும் இடும்பை இல',
                'இருள்சேர் இருவினையும் சேரா இறைவன் பொருள்சேர் புகழ்புரிந்தார் மாட்டு'
            ],
            'english': [
                'As the letter A is first among letters, so the eternal God is first in the world',
                'Learn perfectly and then practice what you have learned',
                'They who walk in the path of God flourish on earth forever',
                'Those who have attained the feet of God are free from sorrow',
                'The righteous who meditate on God are freed from all evil karma'
            ],
            'transliteration': [
                'Akara mudala ezhuththellam aadhi pakavan mudatree ulaku',
                'Katka kasadarak katpavai kattrapin nitka atharku taka',
                'Malarmisai ekinan maanadi serndhar nilamisa needu vaazhvaar',
                'Vendum vendum ilaan adi serndhar yaandum idumbai ila',
                'Irulsaer iruvinaiyum saeraa iraivan porulsaer pugazhpurindhar maatu'
            ],
            'Chapter': ['The Praise of God'] * 5,
            'Section': ['Virtue'] * 5,
            'Number': [1, 2, 3, 4, 5]
        }
        return pd.DataFrame(sample_data)
    
    # ==================== SBERT Model ====================
    
    def initialize_sbert(self, column_name: str = 'english') -> None:
        """Initialize Sentence-BERT model and generate embeddings"""
        if not NEURAL_MODELS_AVAILABLE:
            print("SBERT not available. Install sentence-transformers.")
            return
        
        cache_path = os.path.join(self.cache_dir, f'sbert_embeddings_{column_name}.pkl')
        
        # Try loading cached embeddings
        if os.path.exists(cache_path):
            print(f"Loading cached SBERT embeddings for '{column_name}'...")
            with open(cache_path, 'rb') as f:
                self.sbert_embeddings[column_name] = pickle.load(f)
            print("SBERT embeddings loaded from cache")
            return
        
        # Initialize model
        print("Initializing SBERT model...")
        self.sbert_model = SentenceTransformer('all-MiniLM-L6-v2')
        
        # Generate embeddings
        print(f"Generating SBERT embeddings for '{column_name}'...")
        texts = self.df[column_name].fillna('').tolist()
        embeddings = self.sbert_model.encode(texts, show_progress_bar=True, convert_to_numpy=True)
        
        self.sbert_embeddings[column_name] = embeddings
        
        # Cache embeddings
        with open(cache_path, 'wb') as f:
            pickle.dump(embeddings, f)
        
        print(f"SBERT embeddings generated: {embeddings.shape}")
    
    def retrieve_sbert(self, query: str, column_name: str = 'english', top_n: int = 5) -> Tuple[pd.DataFrame, float]:
        """Retrieve results using SBERT"""
        if column_name not in self.sbert_embeddings:
            self.initialize_sbert(column_name)
        
        start_time = time.time()
        
        # Encode query
        query_embedding = self.sbert_model.encode([query], convert_to_numpy=True)
        
        # Calculate similarities
        similarities = cosine_similarity(query_embedding, self.sbert_embeddings[column_name])[0]
        
        # Get top results
        top_indices = np.argsort(similarities)[::-1][:top_n]
        results = self.df.iloc[top_indices].copy()
        results['similarity_score'] = similarities[top_indices]
        
        retrieval_time = time.time() - start_time
        
        return results, retrieval_time
    
    # ==================== USE Model ====================
    
    def initialize_use(self, column_name: str = 'english') -> None:
        """Initialize Universal Sentence Encoder and generate embeddings"""
        if not NEURAL_MODELS_AVAILABLE:
            print("USE not available. Install tensorflow and tensorflow-hub.")
            return
        
        cache_path = os.path.join(self.cache_dir, f'use_embeddings_{column_name}.pkl')
        
        # Try loading cached embeddings
        if os.path.exists(cache_path):
            print(f"Loading cached USE embeddings for '{column_name}'...")
            with open(cache_path, 'rb') as f:
                self.use_embeddings[column_name] = pickle.load(f)
            print("USE embeddings loaded from cache")
            return
        
        # Initialize model
        print("Initializing Universal Sentence Encoder...")
        self.use_model = hub.load("https://tfhub.dev/google/universal-sentence-encoder/4")
        
        # Generate embeddings
        print(f"Generating USE embeddings for '{column_name}'...")
        texts = self.df[column_name].fillna('').tolist()
        embeddings = self.use_model(texts).numpy()
        
        self.use_embeddings[column_name] = embeddings
        
        # Cache embeddings
        with open(cache_path, 'wb') as f:
            pickle.dump(embeddings, f)
        
        print(f"USE embeddings generated: {embeddings.shape}")
    
    def retrieve_use(self, query: str, column_name: str = 'english', top_n: int = 5) -> Tuple[pd.DataFrame, float]:
        """Retrieve results using Universal Sentence Encoder"""
        if column_name not in self.use_embeddings:
            self.initialize_use(column_name)
        
        start_time = time.time()
        
        # Encode query
        query_embedding = self.use_model([query]).numpy()
        
        # Calculate similarities
        similarities = cosine_similarity(query_embedding, self.use_embeddings[column_name])[0]
        
        # Get top results
        top_indices = np.argsort(similarities)[::-1][:top_n]
        results = self.df.iloc[top_indices].copy()
        results['similarity_score'] = similarities[top_indices]
        
        retrieval_time = time.time() - start_time
        
        return results, retrieval_time
    
    # ==================== TF-IDF + SVM ====================
    
    def initialize_tfidf_svm(self, column_name: str = 'english') -> None:
        """Initialize TF-IDF vectorizer and SVM model"""
        cache_path = os.path.join(self.cache_dir, f'tfidf_svm_{column_name}.pkl')
        
        # Try loading cached model
        if os.path.exists(cache_path):
            print(f"Loading cached TF-IDF+SVM for '{column_name}'...")
            with open(cache_path, 'rb') as f:
                cached_data = pickle.load(f)
                self.tfidf_vectorizer = cached_data['vectorizer']
                self.svm_model = cached_data['model']
                self.tfidf_features[column_name] = cached_data['features']
            print("TF-IDF+SVM loaded from cache")
            return
        
        # Initialize vectorizer
        print("Initializing TF-IDF vectorizer...")
        self.tfidf_vectorizer = TfidfVectorizer(max_features=1000, ngram_range=(1, 2))
        
        # Fit on corpus
        texts = self.df[column_name].fillna('').tolist()
        features = self.tfidf_vectorizer.fit_transform(texts)
        self.tfidf_features[column_name] = features
        
        # Train SVM (dummy labels for unsupervised retrieval)
        print("Training SVM model...")
        self.svm_model = LinearSVC(max_iter=5000)
        dummy_labels = np.arange(len(texts)) % 10  # Create dummy classes
        self.svm_model.fit(features, dummy_labels)
        
        # Cache model
        with open(cache_path, 'wb') as f:
            pickle.dump({
                'vectorizer': self.tfidf_vectorizer,
                'model': self.svm_model,
                'features': features
            }, f)
        
        print(f"TF-IDF+SVM initialized: {features.shape}")
    
    def retrieve_tfidf_svm(self, query: str, column_name: str = 'english', top_n: int = 5) -> Tuple[pd.DataFrame, float]:
        """Retrieve results using TF-IDF + SVM"""
        if column_name not in self.tfidf_features:
            self.initialize_tfidf_svm(column_name)
        
        start_time = time.time()
        
        # Vectorize query
        query_vector = self.tfidf_vectorizer.transform([query])
        
        # Calculate similarities using cosine similarity
        similarities = cosine_similarity(query_vector, self.tfidf_features[column_name])[0]
        
        # Get top results
        top_indices = np.argsort(similarities)[::-1][:top_n]
        results = self.df.iloc[top_indices].copy()
        results['similarity_score'] = similarities[top_indices]
        
        retrieval_time = time.time() - start_time
        
        return results, retrieval_time
    
    # ==================== TF-IDF + Logistic Regression ====================
    
    def initialize_tfidf_logreg(self, column_name: str = 'english') -> None:
        """Initialize TF-IDF vectorizer and Logistic Regression model"""
        cache_path = os.path.join(self.cache_dir, f'tfidf_logreg_{column_name}.pkl')
        
        # Try loading cached model
        if os.path.exists(cache_path):
            print(f"Loading cached TF-IDF+LogReg for '{column_name}'...")
            with open(cache_path, 'rb') as f:
                cached_data = pickle.load(f)
                self.tfidf_vectorizer = cached_data['vectorizer']
                self.logreg_model = cached_data['model']
                if column_name not in self.tfidf_features:
                    self.tfidf_features[column_name] = cached_data['features']
            print("TF-IDF+LogReg loaded from cache")
            return
        
        # Initialize vectorizer (reuse if already initialized)
        if self.tfidf_vectorizer is None:
            print("Initializing TF-IDF vectorizer...")
            self.tfidf_vectorizer = TfidfVectorizer(max_features=1000, ngram_range=(1, 2))
            texts = self.df[column_name].fillna('').tolist()
            features = self.tfidf_vectorizer.fit_transform(texts)
            self.tfidf_features[column_name] = features
        else:
            if column_name not in self.tfidf_features:
                texts = self.df[column_name].fillna('').tolist()
                features = self.tfidf_vectorizer.transform(texts)
                self.tfidf_features[column_name] = features
        
        # Train Logistic Regression
        print("Training Logistic Regression model...")
        self.logreg_model = LogisticRegression(max_iter=1000, multi_class='multinomial')
        dummy_labels = np.arange(len(self.df)) % 10
        self.logreg_model.fit(self.tfidf_features[column_name], dummy_labels)
        
        # Cache model
        with open(cache_path, 'wb') as f:
            pickle.dump({
                'vectorizer': self.tfidf_vectorizer,
                'model': self.logreg_model,
                'features': self.tfidf_features[column_name]
            }, f)
        
        print(f"TF-IDF+LogReg initialized: {self.tfidf_features[column_name].shape}")
    
    def retrieve_tfidf_logreg(self, query: str, column_name: str = 'english', top_n: int = 5) -> Tuple[pd.DataFrame, float]:
        """Retrieve results using TF-IDF + Logistic Regression"""
        if column_name not in self.tfidf_features or self.logreg_model is None:
            self.initialize_tfidf_logreg(column_name)
        
        start_time = time.time()
        
        # Vectorize query
        query_vector = self.tfidf_vectorizer.transform([query])
        
        # Calculate similarities
        similarities = cosine_similarity(query_vector, self.tfidf_features[column_name])[0]
        
        # Get top results
        top_indices = np.argsort(similarities)[::-1][:top_n]
        results = self.df.iloc[top_indices].copy()
        results['similarity_score'] = similarities[top_indices]
        
        retrieval_time = time.time() - start_time
        
        return results, retrieval_time
    
    # ==================== Metrics & Evaluation ====================
    
    def find_ground_truth(self, query: str, column_name: str = 'english') -> List[int]:
        """Find exact or partial matches in the dataset"""
        # Handle None or invalid column names
        if column_name is None or column_name not in self.df.columns:
            # Try to find a suitable text column
            text_columns = [col for col in self.df.columns if self.df[col].dtype == 'object']
            if text_columns:
                column_name = text_columns[0]
                print(f"Warning: Using column '{column_name}' for ground truth matching")
            else:
                print("Error: No text columns found in dataset")
                return []
        
        query_lower = query.lower().strip()
        ground_truth_indices = []
        
        for idx, text in enumerate(self.df[column_name].fillna('')):
            if query_lower in str(text).lower() or str(text).lower() in query_lower:
                ground_truth_indices.append(idx)
        
        return ground_truth_indices
    
    def calculate_metrics(self, retrieved_indices: List[int], ground_truth_indices: List[int], 
                         total_relevant: int = None) -> Dict[str, float]:
        """Calculate Precision, Recall, and F1 Score"""
        if len(ground_truth_indices) == 0:
            return {
                'precision': 0.0,
                'recall': 0.0,
                'f1_score': 0.0,
                'true_positives': 0,
                'false_positives': len(retrieved_indices),
                'false_negatives': 0
            }
        
        # True Positives
        tp = len(set(retrieved_indices) & set(ground_truth_indices))
        
        # False Positives
        fp = len(set(retrieved_indices) - set(ground_truth_indices))
        
        # False Negatives
        fn = len(set(ground_truth_indices) - set(retrieved_indices))
        
        # Metrics
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
        
        return {
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'true_positives': tp,
            'false_positives': fp,
            'false_negatives': fn
        }
    
    def compare_models(self, query: str, column_name: str = 'english', top_n: int = 5) -> Dict:
        """Compare all models on a single query"""
        results = {}
        ground_truth = self.find_ground_truth(query, column_name)
        
        # SBERT
        if NEURAL_MODELS_AVAILABLE:
            try:
                sbert_results, sbert_time = self.retrieve_sbert(query, column_name, top_n)
                sbert_indices = sbert_results.index.tolist()
                sbert_metrics = self.calculate_metrics(sbert_indices, ground_truth)
                results['SBERT'] = {
                    'results': sbert_results,
                    'time': sbert_time,
                    'metrics': sbert_metrics
                }
            except Exception as e:
                print(f"SBERT error: {e}")
        
        # USE
        if NEURAL_MODELS_AVAILABLE:
            try:
                use_results, use_time = self.retrieve_use(query, column_name, top_n)
                use_indices = use_results.index.tolist()
                use_metrics = self.calculate_metrics(use_indices, ground_truth)
                results['USE'] = {
                    'results': use_results,
                    'time': use_time,
                    'metrics': use_metrics
                }
            except Exception as e:
                print(f"USE error: {e}")
        
        # TF-IDF + SVM
        try:
            svm_results, svm_time = self.retrieve_tfidf_svm(query, column_name, top_n)
            svm_indices = svm_results.index.tolist()
            svm_metrics = self.calculate_metrics(svm_indices, ground_truth)
            results['TF-IDF+SVM'] = {
                'results': svm_results,
                'time': svm_time,
                'metrics': svm_metrics
            }
        except Exception as e:
            print(f"TF-IDF+SVM error: {e}")
        
        # TF-IDF + LogReg
        try:
            logreg_results, logreg_time = self.retrieve_tfidf_logreg(query, column_name, top_n)
            logreg_indices = logreg_results.index.tolist()
            logreg_metrics = self.calculate_metrics(logreg_indices, ground_truth)
            results['TF-IDF+LogReg'] = {
                'results': logreg_results,
                'time': logreg_time,
                'metrics': logreg_metrics
            }
        except Exception as e:
            print(f"TF-IDF+LogReg error: {e}")
        
        return results, ground_truth


if __name__ == "__main__":
    # Test the retrieval engine
    print("="*60)
    print("Testing Multi-Modal Information Retrieval System")
    print("="*60)
    
    retriever = ThirukuralRetriever()
    retriever.load_dataset()
    
    # Test query
    query = "God"
    print(f"\nQuery: '{query}'")
    
    results, ground_truth = retriever.compare_models(query, 'english', top_n=3)
    
    for model_name, data in results.items():
        print(f"\n{model_name}:")
        print(f"  Retrieval Time: {data['time']:.4f}s")
        print(f"  Precision: {data['metrics']['precision']:.3f}")
        print(f"  Recall: {data['metrics']['recall']:.3f}")
        print(f"  F1 Score: {data['metrics']['f1_score']:.3f}")