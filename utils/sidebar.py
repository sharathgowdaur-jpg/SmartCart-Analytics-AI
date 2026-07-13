import streamlit as st
import pandas as pd
from utils.preprocessing import preprocess_pipeline

def show_sidebar():
    """
    Renders a consistent, modern sidebar across all pages.
    Includes app logo, CSV uploader, metadata, and validation checks.
    """
    # Use native Streamlit logo placement for professional appearance
    try:
        st.logo("assets/logo.png")
    except Exception:
        pass
    st.sidebar.title("SmartCart")
    st.sidebar.caption("Machine Learning Customer Segmentation")
    st.sidebar.markdown("---")

    # Data Upload Section
    st.sidebar.subheader("📂 Upload Custom Data")
    uploaded_file = st.sidebar.file_uploader(
        "Upload a customer CSV dataset",
        type=["csv"],
        help="Upload a CSV file containing the customer attributes. The file must match the required schema."
    )
    
    if uploaded_file is not None:
        # Check if this file is different from the already loaded one
        if st.session_state.get("uploaded_filename") != uploaded_file.name:
            try:
                df_raw = pd.read_csv(uploaded_file)
                
                # Check for minimum required columns for the ML pipeline
                required_cols = [
                    "Year_Birth", "Education", "Marital_Status", "Income", 
                    "Kidhome", "Teenhome", "Dt_Customer", "Recency",
                    "MntWines", "MntFruits", "MntMeatProducts", 
                    "MntFishProducts", "MntSweetProducts", "MntGoldProds",
                    "Complain", "Response"
                ]
                missing_cols = [col for col in required_cols if col not in df_raw.columns]
                
                if missing_cols:
                    st.sidebar.error(f"Invalid Schema! Missing columns: {', '.join(missing_cols)}")
                else:
                    # Update global dataset and reset training states
                    st.session_state.df = df_raw
                    st.session_state.uploaded_filename = uploaded_file.name
                    st.session_state.kmeans_trained = False
                    st.session_state.agg_trained = False
                    
                    # Toast message for confirmation
                    st.toast(f"Successfully loaded {uploaded_file.name}!", icon=":material/upload_file:")
                    st.rerun()
            except Exception as e:
                st.sidebar.error(f"Error loading CSV file: {e}")
    
    # Reset to Default Dataset Button
    if st.session_state.get("uploaded_filename") is not None:
        if st.sidebar.button("Reset to default dataset", icon=":material/restart_alt:"):
            st.session_state.df = pd.read_csv("smartcart_customers.csv")
            st.session_state.uploaded_filename = None
            st.session_state.kmeans_trained = False
            st.session_state.agg_trained = False
            st.toast("Restored default dataset!", icon=":material/restart_alt:")
            st.rerun()
            
    st.sidebar.markdown("---")
    
    # Active Dataset Status Badge
    active_dataset = st.session_state.get("uploaded_filename")
    if active_dataset:
        st.sidebar.badge("Custom Dataset", icon=":material/storage:", color="blue")
        st.sidebar.caption(f"Source: {active_dataset}")
    else:
        st.sidebar.badge("Default Dataset", icon=":material/database:", color="green")
        st.sidebar.caption("Source: smartcart_customers.csv")

    st.sidebar.markdown("---")

    # Informational sections
    st.sidebar.markdown("""
    ### 🤖 Algorithms
    - **K-Means Clustering**
    - **Agglomerative Clustering**
    
    ### 🛠️ Tech Stack
    - **Python & Streamlit**
    - **Scikit-Learn**
    - **Plotly Express**
    - **Kneed Library**
    """)
    
    # Custom CSS injection logic to be run on every page for formatting consistency
    try:
        with open("assets/styles.css", "r") as f:
            css_content = f.read()
        st.markdown(f"<style>{css_content}</style>", unsafe_allow_html=True)
    except Exception:
        pass