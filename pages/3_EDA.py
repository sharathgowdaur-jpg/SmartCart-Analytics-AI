import streamlit as st
import pandas as pd
from utils.sidebar import show_sidebar
from utils.preprocessing import preprocess_pipeline
from utils.visualization import (
    plot_distribution,
    plot_boxplot,
    plot_scatterplot2d,
    plot_correlation_heatmap
)

# Show standard sidebar (this also injects styles.css)
show_sidebar()

# Page title
st.title("📊 Exploratory Data Analysis")
st.caption("Interact with features, distributions, correlation coefficients, and customer demographic attributes.")

# Check active dataset
df_raw = st.session_state.df

if df_raw.empty:
    st.warning("Please upload a dataset or restore the default dataset to proceed.", icon=":material/warning:")
else:
    # Run the exact notebook preprocessing to get engineered columns (imputed, outliers removed, etc.)
    with st.spinner("Preparing dataset features for EDA..."):
        df_cleaned, _, _, _, _, _ = preprocess_pipeline(df_raw)
        
    # Get numeric columns for plotting selectors
    numeric_cols = df_cleaned.select_dtypes(include=["number"]).columns.tolist()
    # Categorical columns
    cat_cols = ["Education", "Living_With"]
    
    # 🛠️ Interactive Top-Level Filters
    with st.expander("🛠️ Interactive Global Filters", expanded=True, icon=":material/tune:"):
        col_f1, col_f2, col_f3 = st.columns(3)
        
        with col_f1:
            min_age = int(df_cleaned["Age"].min())
            max_age = int(df_cleaned["Age"].max())
            age_range = st.slider(
                "Filter by Age Range",
                min_value=min_age,
                max_value=max_age,
                value=(min_age, max_age),
                step=1
            )
            
        with col_f2:
            min_income = float(df_cleaned["Income"].min())
            max_income = float(df_cleaned["Income"].max())
            income_range = st.slider(
                "Filter by Income Range ($)",
                min_value=min_income,
                max_value=max_income,
                value=(min_income, max_income),
                step=1000.0,
                format="$%.0f"
            )
            
        with col_f3:
            unique_educations = df_cleaned["Education"].unique().tolist()
            selected_education = st.multiselect(
                "Filter by Education",
                options=unique_educations,
                default=unique_educations
            )
            
    # Apply filters to cleaned dataset
    filtered_df = df_cleaned[
        (df_cleaned["Age"] >= age_range[0]) & (df_cleaned["Age"] <= age_range[1]) &
        (df_cleaned["Income"] >= income_range[0]) & (df_cleaned["Income"] <= income_range[1]) &
        (df_cleaned["Education"].isin(selected_education))
    ]
    
    # Check if filters left any data
    if filtered_df.empty:
        st.error("No data matching the selected filters. Please adjust the slider values.", icon=":material/error:")
    else:
        st.info(f"Showing {len(filtered_df):,} out of {len(df_cleaned):,} records based on active filters.", icon=":material/info:")
        
        # 📈 Visualizations Tabs
        tab_dist, tab_box, tab_scatter, tab_corr = st.tabs([
            "📈 Feature Distributions",
            "📦 Spreads & Boxplots",
            "📉 Bivariate Scatter Plots",
            "🔥 Feature Correlations"
        ])
        
        # Determine theme for plotly matching (light/dark)
        is_dark = st.context.theme.type == "dark"
        
        with tab_dist:
            st.subheader("Distribution Plotting", anchor=False)
            dist_col = st.selectbox(
                "Select Feature for Distribution Analysis",
                options=numeric_cols,
                index=numeric_cols.index("Total_spending") if "Total_spending" in numeric_cols else 0,
                key="dist_select"
            )
            
            fig_dist = plot_distribution(filtered_df, dist_col, dark_mode=is_dark)
            st.plotly_chart(fig_dist, width="stretch")
            
        with tab_box:
            st.subheader("Feature Range Spreads & Outliers", anchor=False)
            box_col = st.selectbox(
                "Select Feature for Box Plot Analysis",
                options=numeric_cols,
                index=numeric_cols.index("Income") if "Income" in numeric_cols else 0,
                key="box_select"
            )
            
            fig_box = plot_boxplot(filtered_df, box_col, dark_mode=is_dark)
            st.plotly_chart(fig_box, width="stretch")
            
        with tab_scatter:
            st.subheader("Bivariate Pairwise Relationships", anchor=False)
            col_sc1, col_sc2, col_sc3 = st.columns(3)
            
            with col_sc1:
                scatter_x = st.selectbox(
                    "X-axis Feature",
                    options=numeric_cols,
                    index=numeric_cols.index("Total_spending") if "Total_spending" in numeric_cols else 0,
                    key="scatter_x"
                )
            with col_sc2:
                scatter_y = st.selectbox(
                    "Y-axis Feature",
                    options=numeric_cols,
                    index=numeric_cols.index("Income") if "Income" in numeric_cols else 0,
                    key="scatter_y"
                )
            with col_sc3:
                scatter_color = st.selectbox(
                    "Group Color By (Optional)",
                    options=["None"] + cat_cols + ["Total_children"],
                    index=1,
                    key="scatter_color"
                )
                
            color_param = None if scatter_color == "None" else scatter_color
            fig_scatter = plot_scatterplot2d(filtered_df, scatter_x, scatter_y, color_param, dark_mode=is_dark)
            st.plotly_chart(fig_scatter, width="stretch")
            
        with tab_corr:
            st.subheader("Feature Multi-Correlation Matrix", anchor=False)
            st.caption("Select numeric columns to include in the correlation matrix:")
            
            # Select columns to include
            selected_corr_cols = st.multiselect(
                "Correlation features",
                options=numeric_cols,
                default=["Income", "Age", "Recency", "Total_spending", "Total_children", "NumWebPurchases", "NumStorePurchases"],
                label_visibility="collapsed"
            )
            
            if len(selected_corr_cols) < 2:
                st.warning("Please select at least 2 features to compute correlation matrix.", icon=":material/warning:")
            else:
                fig_corr = plot_correlation_heatmap(filtered_df, selected_corr_cols, dark_mode=is_dark)
                st.plotly_chart(fig_corr, width="stretch")
                
    # Footer
    st.markdown("""
    <div class="footer-container">
        SmartCart Marketing Analytics Dashboard • Powered by Python & Streamlit • Developer Portfolio Project
    </div>
    """, unsafe_allow_html=True)