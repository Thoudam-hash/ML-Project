import streamlit as st
import pandas as pd
from preprocessing_engine import AutoPreprocessor
from model_selector import AutoModelSelector

# Set up the page layout
st.set_page_config(page_title="AutoML Pipeline", page_icon="🚀", layout="wide")

st.title("🚀 End-to-End AutoML Dashboard")
st.markdown("Upload your raw dataset and let the backend engine handle the cleaning, scaling, and model selection.")

# File uploader
uploaded_file = st.file_uploader("Upload a CSV Dataset", type=["csv"])

if uploaded_file is not None:
    # 1. Load and display raw data
    df = pd.read_csv(uploaded_file)
    
    st.subheader("Raw Data Preview")
    st.dataframe(df.head())
    
    # 2. Sidebar Configuration
    st.sidebar.header("Pipeline Configuration")
    
    # Let the user pick which column they want to predict
    columns = df.columns.tolist()
    target_col = st.sidebar.selectbox("Select Target Column", columns)
    
    # Let the user define the problem type
    problem_type = st.sidebar.radio("Problem Type", ['classification', 'regression'])
    
    # 3. Execution Trigger
    if st.sidebar.button("Run AutoML Pipeline"):
        with st.spinner("Processing data and training competitive models..."):
            try:
                # --- PHASE 1: PREPROCESSING ---
                st.subheader("⚙️ Phase 1: Data Preprocessing")
                preprocessor = AutoPreprocessor(target_column=target_col, scaling_method='standard')
                X_clean, y_clean = preprocessor.fit_transform(df)
                
                st.success(f"Successfully cleaned data: {X_clean.shape[1]} features extracted.")
                with st.expander("View Cleaned Feature Matrix"):
                    st.dataframe(X_clean.head())
                
                # --- PHASE 2: MODEL SELECTION ---
                st.subheader("🧠 Phase 2: Model Training & Selection")
                selector = AutoModelSelector(problem_type=problem_type)
                selector.fit(X_clean, y_clean)
                
                summary = selector.get_model_summary()
                
                # --- PHASE 3: RESULTS DISPLAY ---
                st.markdown("### 🏆 Champion Model Selected")
                st.success(f"**{summary['best_model']}** outperformed the competitive suite.")
                
                metric_name = "Accuracy" if problem_type == 'classification' else "R-Squared"
                st.metric(label=f"Best {metric_name} Score", value=f"{summary['best_score']:.4f}")
                
                # Display the benchmark comparison chart
                st.markdown("### Competitive Benchmark")
                results_df = pd.DataFrame(list(summary['all_scores'].items()), columns=['Model', 'Score'])
                results_df = results_df.sort_values(by='Score', ascending=False)
                
                # Streamlit's native bar chart for quick visualization
                st.bar_chart(results_df.set_index('Model'))
                
            except Exception as e:
                st.error(f"Pipeline Error: {e}. Please check your dataset and target column.")
else:
    st.info("Awaiting CSV file upload...")