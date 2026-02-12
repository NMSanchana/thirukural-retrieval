"""
Multi-Modal Information Retrieval System - Streamlit Application
Interactive dashboard for comparing retrieval models
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from retrieval_engine import ThirukuralRetriever
import time
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="Multi-Modal IR System",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        color: #1E88E5;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #424242;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1E88E5;
    }
    .stButton>button {
        background-color: #1E88E5;
        color: white;
        border-radius: 0.5rem;
        padding: 0.5rem 2rem;
        font-size: 1.1rem;
        border: none;
    }
    .stButton>button:hover {
        background-color: #1565C0;
    }
    .ground-truth-box {
        background-color: #E8F5E9;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #4CAF50;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'retriever' not in st.session_state:
    st.session_state.retriever = None
    st.session_state.dataset_loaded = False
    st.session_state.results = None
    st.session_state.ground_truth = None

@st.cache_resource
def load_retrieval_system():
    """Load and cache the retrieval system"""
    retriever = ThirukuralRetriever(cache_dir="./models")
    retriever.load_dataset()
    return retriever

def create_radar_chart(metrics_dict):
    """Create radar chart comparing model metrics"""
    categories = ['Precision', 'Recall', 'F1 Score']
    
    fig = go.Figure()
    
    for model_name, metrics in metrics_dict.items():
        values = [
            metrics['precision'],
            metrics['recall'],
            metrics['f1_score']
        ]
        
        fig.add_trace(go.Scatterpolar(
            r=values,
            theta=categories,
            fill='toself',
            name=model_name
        ))
    
    fig.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0, 1]
            )
        ),
        showlegend=True,
        title="Model Performance Comparison",
        height=500
    )
    
    return fig

def create_speed_comparison(results_dict):
    """Create bar chart for speed comparison"""
    models = list(results_dict.keys())
    times = [data['time'] for data in results_dict.values()]
    
    fig = go.Figure(data=[
        go.Bar(
            x=models,
            y=times,
            marker_color=['#1E88E5', '#43A047', '#E53935', '#FB8C00'],
            text=[f"{t:.4f}s" for t in times],
            textposition='auto'
        )
    ])
    
    fig.update_layout(
        title="Retrieval Speed Comparison",
        xaxis_title="Model",
        yaxis_title="Time (seconds)",
        height=400
    )
    
    return fig

def create_confusion_matrix_display(metrics):
    """Create confusion matrix visualization"""
    tp = metrics['true_positives']
    fp = metrics['false_positives']
    fn = metrics['false_negatives']
    tn = 0  # Not applicable in retrieval
    
    matrix = np.array([[tp, fp], [fn, tn]])
    
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(matrix, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Relevant', 'Not Relevant'],
                yticklabels=['Retrieved', 'Not Retrieved'],
                ax=ax, cbar_kws={'label': 'Count'})
    ax.set_title('Confusion Matrix')
    ax.set_ylabel('Predicted')
    ax.set_xlabel('Actual')
    
    return fig

def display_results_table(results_df, model_name, show_full=False):
    """Display results in a formatted table"""
    st.markdown(f"### 🎯 {model_name} Results")
    
    if show_full:
        display_cols = results_df.columns.tolist()
    else:
        # Get text columns and similarity score
        text_cols = [col for col in results_df.columns 
                    if results_df[col].dtype == 'object' and col != 'similarity_score'][:3]
        display_cols = text_cols + ['similarity_score'] if 'similarity_score' in results_df.columns else text_cols
        display_cols = [col for col in display_cols if col in results_df.columns]
    
    if not display_cols:
        display_cols = results_df.columns.tolist()
    
    styled_df = results_df[display_cols].style.background_gradient(
        subset=['similarity_score'] if 'similarity_score' in display_cols else [],
        cmap='YlGn'
    )
    
    st.dataframe(styled_df, use_container_width=True)

def main():
    # Header
    st.markdown('<h1 class="main-header">🔍 Multi-Modal Information Retrieval System</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Compare SBERT, USE, TF-IDF+SVM, and TF-IDF+LogReg for Semantic Search</p>', unsafe_allow_html=True)
    
    # Sidebar
    st.sidebar.title("⚙️ Configuration")
    
    # Load dataset
    if not st.session_state.dataset_loaded:
        with st.spinner("🔄 Loading Thirukural dataset and models..."):
            st.session_state.retriever = load_retrieval_system()
            st.session_state.dataset_loaded = True
        st.sidebar.success("✅ Dataset loaded successfully!")
    
    # Dataset info
    if st.session_state.retriever is not None:
        st.sidebar.info(f"📚 Total Records: {len(st.session_state.retriever.df)}")
    
    # Search configuration
    st.sidebar.subheader("🔍 Search Configuration")
    
    # Column selection
    available_columns = []
    if st.session_state.retriever is not None and st.session_state.retriever.df is not None:
        # Get actual text columns from the dataset
        df_columns = st.session_state.retriever.df.columns.tolist()
        # Filter for likely text columns
        text_col_candidates = [col for col in df_columns if st.session_state.retriever.df[col].dtype == 'object']
        available_columns = text_col_candidates if text_col_candidates else df_columns
    
    if not available_columns:
        available_columns = ['english']  # Fallback
    
    search_column = st.sidebar.selectbox(
        "Select Column to Search",
        available_columns,
        index=0,
        help="Choose which text column to perform search on"
    )
    
    # Query input
    query = st.sidebar.text_input(
        "Enter Search Query",
        value="God",
        help="Enter the text you want to search for"
    )
    
    # Model selection
    model_choice = st.sidebar.selectbox(
        "Select Model(s)",
        ["All Models", "SBERT", "USE", "TF-IDF+SVM", "TF-IDF+LogReg"],
        help="Choose which model(s) to use for retrieval"
    )
    
    # Top-N results
    top_n = st.sidebar.slider(
        "Number of Results (Top-N)",
        min_value=1,
        max_value=20,
        value=5,
        help="Number of top results to retrieve"
    )
    
    # Advanced options
    with st.sidebar.expander("🔧 Advanced Options"):
        show_full_data = st.checkbox("Show All Columns", value=False)
        show_confusion_matrix = st.checkbox("Show Confusion Matrix", value=True)
        show_radar_chart = st.checkbox("Show Radar Chart", value=True)
    
    # Search button
    search_button = st.sidebar.button("🚀 Run Search", use_container_width=True)
    
    # Main content
    if search_button and query:
        with st.spinner("🔍 Searching across models..."):
            # Run retrieval
            results_dict, ground_truth = st.session_state.retriever.compare_models(
                query, search_column, top_n
            )
            st.session_state.results = results_dict
            st.session_state.ground_truth = ground_truth
        
        # Display results
        if st.session_state.results:
            # Ground truth section
            if ground_truth:
                st.markdown('<div class="ground-truth-box">', unsafe_allow_html=True)
                st.markdown(f"### ✅ Ground Truth Matches: {len(ground_truth)}")
                st.markdown(f"Found **{len(ground_truth)}** exact/partial matches in the dataset")
                
                # Show ground truth entries
                if st.checkbox("Show Ground Truth Entries"):
                    gt_df = st.session_state.retriever.df.iloc[ground_truth]
                    # Use search_column and any available index/id column
                    display_gt_cols = [search_column]
                    # Try to find an ID or index column
                    id_cols = [col for col in gt_df.columns if col.lower() in ['id', 'number', 'index', 'no']]
                    if id_cols:
                        display_gt_cols = id_cols[:1] + display_gt_cols
                    display_gt_cols = [col for col in display_gt_cols if col in gt_df.columns]
                    st.dataframe(gt_df[display_gt_cols].head(10), use_container_width=True)
                st.markdown('</div>', unsafe_allow_html=True)
            else:
                st.warning("⚠️ No ground truth matches found. Metrics may not be accurate.")
            
            st.markdown("---")
            
            # Filter results based on selection
            if model_choice != "All Models":
                filtered_results = {k: v for k, v in st.session_state.results.items() if k == model_choice}
            else:
                filtered_results = st.session_state.results
            
            # Performance Overview
            st.markdown("## 📊 Performance Overview")
            
            col1, col2, col3, col4 = st.columns(4)
            
            # Calculate average metrics
            avg_precision = np.mean([data['metrics']['precision'] for data in filtered_results.values()])
            avg_recall = np.mean([data['metrics']['recall'] for data in filtered_results.values()])
            avg_f1 = np.mean([data['metrics']['f1_score'] for data in filtered_results.values()])
            avg_time = np.mean([data['time'] for data in filtered_results.values()])
            
            col1.metric("Avg Precision", f"{avg_precision:.3f}")
            col2.metric("Avg Recall", f"{avg_recall:.3f}")
            col3.metric("Avg F1 Score", f"{avg_f1:.3f}")
            col4.metric("Avg Speed", f"{avg_time:.4f}s")
            
            # Visualizations
            st.markdown("---")
            st.markdown("## 📈 Model Comparisons")
            
            viz_col1, viz_col2 = st.columns(2)
            
            with viz_col1:
                if show_radar_chart and len(filtered_results) > 1:
                    metrics_for_radar = {name: data['metrics'] for name, data in filtered_results.items()}
                    radar_fig = create_radar_chart(metrics_for_radar)
                    st.plotly_chart(radar_fig, use_container_width=True)
            
            with viz_col2:
                speed_fig = create_speed_comparison(filtered_results)
                st.plotly_chart(speed_fig, use_container_width=True)
            
            # Detailed Results
            st.markdown("---")
            st.markdown("## 🎯 Detailed Results by Model")
            
            for model_name, data in filtered_results.items():
                with st.expander(f"📌 {model_name} - Detailed View", expanded=True):
                    # Metrics
                    metric_col1, metric_col2, metric_col3, metric_col4 = st.columns(4)
                    
                    metric_col1.metric("Precision", f"{data['metrics']['precision']:.3f}")
                    metric_col2.metric("Recall", f"{data['metrics']['recall']:.3f}")
                    metric_col3.metric("F1 Score", f"{data['metrics']['f1_score']:.3f}")
                    metric_col4.metric("Time", f"{data['time']:.4f}s")
                    
                    # Confusion metrics
                    st.markdown("**Confusion Matrix Metrics:**")
                    cm_col1, cm_col2, cm_col3 = st.columns(3)
                    cm_col1.write(f"✅ True Positives: {data['metrics']['true_positives']}")
                    cm_col2.write(f"❌ False Positives: {data['metrics']['false_positives']}")
                    cm_col3.write(f"⚠️ False Negatives: {data['metrics']['false_negatives']}")
                    
                    # Confusion matrix visualization
                    if show_confusion_matrix:
                        cm_fig = create_confusion_matrix_display(data['metrics'])
                        st.pyplot(cm_fig)
                        plt.close()
                    
                    # Results table
                    display_results_table(data['results'], model_name, show_full_data)
            
            # Metrics Comparison Table
            st.markdown("---")
            st.markdown("## 📋 Metrics Summary Table")
            
            metrics_df = pd.DataFrame({
                'Model': list(filtered_results.keys()),
                'Precision': [data['metrics']['precision'] for data in filtered_results.values()],
                'Recall': [data['metrics']['recall'] for data in filtered_results.values()],
                'F1 Score': [data['metrics']['f1_score'] for data in filtered_results.values()],
                'Time (s)': [data['time'] for data in filtered_results.values()],
                'True Positives': [data['metrics']['true_positives'] for data in filtered_results.values()],
                'False Positives': [data['metrics']['false_positives'] for data in filtered_results.values()],
                'False Negatives': [data['metrics']['false_negatives'] for data in filtered_results.values()]
            })
            
            # Highlight best values
            styled_metrics = metrics_df.style.highlight_max(
                subset=['Precision', 'Recall', 'F1 Score'],
                color='lightgreen'
            ).highlight_min(
                subset=['Time (s)'],
                color='lightgreen'
            ).format({
                'Precision': '{:.3f}',
                'Recall': '{:.3f}',
                'F1 Score': '{:.3f}',
                'Time (s)': '{:.4f}'
            })
            
            st.dataframe(styled_metrics, use_container_width=True)
    
    else:
        # Welcome screen
        st.markdown("## 👋 Welcome!")
        st.markdown("""
        This application demonstrates a **Multi-Modal Information Retrieval System** that compares:
        
        - 🧠 **Neural Models**: SBERT and Universal Sentence Encoder
        - 📊 **Traditional ML**: TF-IDF with SVM and Logistic Regression
        
        ### 🚀 Getting Started:
        1. Select a column to search (English, Kural, or Transliteration)
        2. Enter your search query in the sidebar
        3. Choose which model(s) to compare
        4. Click "Run Search" to see results!
        
        ### 📈 Features:
        - Real-time semantic search
        - Performance metrics (Precision, Recall, F1-Score)
        - Speed benchmarking
        - Interactive visualizations
        - Confusion matrix analysis
        
        ### 📚 Dataset:
        The system uses the **Thirukural** dataset - an ancient Tamil text of ethical literature
        with 1,330 couplets covering virtue, wealth, and love.
        """)
        
        # Show sample data
        if st.session_state.retriever is not None and st.session_state.retriever.df is not None:
            st.markdown("### 📖 Sample Data")
            # Get first few text columns available
            display_cols = [col for col in st.session_state.retriever.df.columns 
                          if st.session_state.retriever.df[col].dtype == 'object'][:3]
            if not display_cols:
                display_cols = st.session_state.retriever.df.columns.tolist()[:3]
            sample_df = st.session_state.retriever.df.head(5)[display_cols]
            st.dataframe(sample_df, use_container_width=True)
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: gray;'>
        <p>Multi-Modal Information Retrieval System | Built with Streamlit</p>
        <p>Comparing SBERT, USE, TF-IDF+SVM, and TF-IDF+LogReg</p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()