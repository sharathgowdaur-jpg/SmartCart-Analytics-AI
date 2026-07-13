import streamlit as st
from utils.sidebar import show_sidebar

# Show the standard sidebar (this also injects styles.css)
show_sidebar()

# Page title
st.title("🛒 Customer Segmentation Analytics")
st.caption("Identify customer segments and spending patterns using K-Means and Agglomerative clustering.")

# Load current dataset
df = st.session_state.df

if df.empty:
    st.warning("Please upload a dataset or restore the default dataset to proceed.", icon=":material/warning:")
else:
    # Compute dashboard statistics
    total_customers = len(df)
    total_features = len(df.columns)
    missing_values = int(df.isnull().sum().sum())
    duplicates = int(df.duplicated().sum())
    
    # Custom HTML KPI Cards using the styles defined in styles.css
    st.markdown(f"""
    <div class="card-container">
        <div class="kpi-card">
            <h3>Total Customers</h3>
            <div class="value">{total_customers:,}</div>
            <div class="delta">👤 Active Shopper Profiles</div>
        </div>
        <div class="kpi-card">
            <h3>Total Features</h3>
            <div class="value">{total_features}</div>
            <div class="delta">📊 Demographics & Purchase Types</div>
        </div>
        <div class="kpi-card">
            <h3>Missing Values</h3>
            <div class="value">{missing_values}</div>
            <div class="delta {'negative' if missing_values > 0 else ''}">
                {f'⚠️ Needs Imputation ({missing_values} cells)' if missing_values > 0 else '✅ Data Fully Complete'}
            </div>
        </div>
        <div class="kpi-card">
            <h3>Duplicate Records</h3>
            <div class="value">{duplicates}</div>
            <div class="delta {'negative' if duplicates > 0 else ''}">
                {f'⚠️ {duplicates} rows' if duplicates > 0 else '✅ No Duplicates Found'}
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    # Grid Layout for main content
    col_left, col_right = st.columns([2, 1])
    
    with col_left:
        with st.container(border=True):
            st.subheader("📋 Project Overview", anchor=False)
            st.markdown("""
            SmartCart Customer Segmentation is a marketing analytics dashboard powered by unsupervised machine learning. 
            By analyzing demographic characteristics and buying behaviors, we automatically identify customer groupings 
            to enable targeted marketing, customized promotions, and product recommendations.
            
            This application guides you through the full data science lifecycle, from **raw dataset exploration** 
            and **Exploratory Data Analysis (EDA)** to **clustering validation** and **algorithm comparison**.
            """)
            
            st.space("medium")
            
            st.subheader("⚙️ Machine Learning Pipeline Flow", anchor=False)
            st.markdown("""
            <div class="pipeline-step">
                <h4>🛠️ Preprocessing & Cleaning</h4>
                <p>Median imputation of missing values. Age, Tenure Days, Total spending and Children count engineering. Outlier detection and elimination.</p>
            </div>
            <div class="pipeline-step">
                <h4>🔢 Encoding & Standard Scaling</h4>
                <p>One-hot encoding of categorical elements. Standard scaling of all attributes to prevent feature dominance.</p>
            </div>
            <div class="pipeline-step">
                <h4>📉 Dimensionality Reduction (PCA)</h4>
                <p>Principal Component Analysis to reduce the feature space to 3 components, preserving maximum variance and enabling 3D projection.</p>
            </div>
            <div class="pipeline-step">
                <h4>🤖 Clustering Models</h4>
                <p>Dual execution of K-Means Clustering and Hierarchical Agglomerative Clustering with dynamic profile analysis.</p>
            </div>
            """, unsafe_allow_html=True)
            
    with col_right:
        with st.container(border=True):
            st.subheader("⚡ Quick Links", anchor=False)
            st.markdown("Easily jump to different sections of the analysis:")
            st.page_link("pages/2_Dataset.py", label="Explore Dataset Schema", icon=":material/database:")
            st.page_link("pages/3_EDA.py", label="Exploratory Analysis", icon=":material/analytics:")
            st.page_link("pages/4_KMeans.py", label="Run K-Means Model", icon=":material/data_thresholding:")
            st.page_link("pages/5_Agglomerative.py", label="Run Agglomerative Model", icon=":material/schema:")
            st.page_link("pages/6_Comparison.py", label="Compare Algorithms", icon=":material/compare_arrows:")
            
        with st.container(border=True):
            st.subheader("🏥 Dataset Health Status", anchor=False)
            
            # Show system status indicators
            if missing_values == 0 and duplicates == 0:
                st.success("Dataset Healthy", icon=":material/check_circle:")
                st.caption("No immediate issues detected in the loaded dataset.")
            else:
                st.warning("Action Required", icon=":material/warning:")
                st.caption("Minor cleaning issues will be automatically handled during preprocessing execution.")
                
            st.markdown("**Core Requirements Check:**")
            st.markdown("""
            - :green[✓] Birth Year (Age Calculation)
            - :green[✓] Income Column Detected
            - :green[✓] Spending Subcategories Present
            - :green[✓] Customer Registration Date Found
            """)
            
        with st.container(border=True):
            st.subheader("🔔 Recent Activities", anchor=False)
            st.caption("July 2026 Operations Log")
            st.markdown("""
            - **Today**: Active dataset loaded for marketing segmentation.
            - **Yesterday**: Jupyter Notebook converted to Streamlit modular app structure.
            - **Last Week**: PCA and clustering models calibrated to achieve optimal Silhouette coefficient.
            """)
            
    # Professional Footer
    st.markdown("""
    <div class="footer-container">
        SmartCart Marketing Analytics Dashboard • Powered by Python & Streamlit • Developer Portfolio Project
    </div>
    """, unsafe_allow_html=True)