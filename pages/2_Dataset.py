import streamlit as st
import pandas as pd
from utils.sidebar import show_sidebar

# Show standard sidebar (this also injects styles.css)
show_sidebar()

# Page title
st.title("📂 Dataset Explorer")
st.caption("Inspect columns, datatypes, missing values, duplicates, and perform searches on the raw dataset.")

# Load active dataset
df = st.session_state.df

if df.empty:
    st.warning("Please upload a dataset or restore the default dataset to proceed.", icon=":material/warning:")
else:
    # Summary Metrics Row
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Rows", f"{df.shape[0]:,}", help="Number of customer records")
    with col2:
        st.metric("Total Columns", df.shape[1], help="Number of demographic/purchase features")
    with col3:
        missing_count = df.isnull().sum().sum()
        st.metric("Missing Values", f"{missing_count:,}", help="Total missing data cells")
    with col4:
        dup_count = df.duplicated().sum()
        st.metric("Duplicate Rows", f"{dup_count:,}", help="Identical duplicate records")
        
    st.space("medium")
    
    # 🔍 Search Customer Feature
    with st.container(border=True):
        st.subheader("🔍 Search Customer Records", anchor=False)
        col_search_field, col_search_val = st.columns([1, 2])
        
        with col_search_field:
            search_col = st.selectbox(
                "Select Search Column",
                options=df.columns.tolist(),
                index=df.columns.get_loc("ID") if "ID" in df.columns else 0
            )
        with col_search_val:
            search_term = st.text_input(
                f"Enter query for {search_col}...",
                placeholder=f"Type search terms (e.g. Graduation, Married, 58138)..."
            )
            
        # Filter dataframe based on search term
        if search_term:
            try:
                # Find matching rows
                filtered_df = df[df[search_col].astype(str).str.contains(search_term, case=False, na=False)]
                st.info(f"Found {len(filtered_df):,} matching record(s) out of {len(df):,}.", icon=":material/search:")
            except Exception as e:
                st.error(f"Search failed: {e}")
                filtered_df = df
        else:
            filtered_df = df
            
    # Dataset Display Table
    st.subheader("Preview Dataset Table", anchor=False)
    # Streamlit dataframe stretches to container width automatically, use width="stretch" or omit width to default
    st.dataframe(filtered_df, height=350)
    
    # Download Button
    csv = df.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="⬇ Download Raw Dataset (CSV)",
        data=csv,
        file_name=st.session_state.get("uploaded_filename", "smartcart_customers.csv"),
        mime="text/csv",
        icon=":material/download:",
        type="primary"
    )
    
    st.space("large")
    
    # Tabs for Metadata & Stats
    st.subheader("📊 Dataset Metadata & Summary Statistics", anchor=False)
    tab_dtypes, tab_missing, tab_stats = st.tabs([
        "Data Schema", 
        "Missing Data Analysis", 
        "Summary Statistics"
    ])
    
    with tab_dtypes:
        st.markdown("**Data Types & Complete Counts:**")
        dtypes_df = pd.DataFrame({
            "Column Name": df.columns,
            "Pandas Dtype": df.dtypes.astype(str).values,
            "Non-Null Count": df.notnull().sum().values,
            "Unique Values": df.nunique().values
        })
        st.dataframe(dtypes_df, height=300)
        
    with tab_missing:
        st.markdown("**Missing Cells per Column:**")
        null_counts = df.isnull().sum()
        null_pct = (df.isnull().sum() / len(df) * 100).round(2)
        missing_df = pd.DataFrame({
            "Column Name": df.columns,
            "Null Count": null_counts.values,
            "Null Percentage (%)": null_pct.values
        }).sort_values("Null Count", ascending=False)
        st.dataframe(missing_df, height=300)
        
    with tab_stats:
        st.markdown("**Numeric Attributes Descriptive Statistics:**")
        numeric_desc = df.describe().round(2)
        st.dataframe(numeric_desc, height=300)
        
    # Footer
    st.markdown("""
    <div class="footer-container">
        SmartCart Marketing Analytics Dashboard • Powered by Python & Streamlit • Developer Portfolio Project
    </div>
    """, unsafe_allow_html=True)