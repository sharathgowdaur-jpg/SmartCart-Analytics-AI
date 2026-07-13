import streamlit as st
import pandas as pd

# Set page configuration once globally
st.set_page_config(
    page_title="SmartCart Customer Segmentation",
    page_icon=":material/shopping_cart:",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize global state variables
if "df" not in st.session_state:
    try:
        st.session_state.df = pd.read_csv("smartcart_customers.csv")
    except Exception as e:
        # Fallback to empty df if file is missing
        st.session_state.df = pd.DataFrame()
        st.error(f"Error loading smartcart_customers.csv: {e}")

if "uploaded_filename" not in st.session_state:
    st.session_state.uploaded_filename = None

if "kmeans_trained" not in st.session_state:
    st.session_state.kmeans_trained = False

if "agg_trained" not in st.session_state:
    st.session_state.agg_trained = False

# Define multi-page navigation structure
pages = [
    st.Page("pages/1_Home.py", title="Home", icon=":material/home:"),
    st.Page("pages/2_Dataset.py", title="Dataset Preview", icon=":material/database:"),
    st.Page("pages/3_EDA.py", title="Exploratory Analysis", icon=":material/analytics:"),
    st.Page("pages/4_KMeans.py", title="K-Means Clustering", icon=":material/data_thresholding:"),
    st.Page("pages/5_Agglomerative.py", title="Agglomerative Clustering", icon=":material/schema:"),
    st.Page("pages/6_Comparison.py", title="Model Comparison", icon=":material/compare_arrows:"),
    st.Page("pages/7_About.py", title="About Project", icon=":material/info:")
]

# Create navigation
page = st.navigation(pages, position="sidebar")

# Run navigation
page.run()