import streamlit as st
import pandas as pd
import numpy as np
import time
from utils.sidebar import show_sidebar
from utils.preprocessing import preprocess_pipeline
from utils.clustering import run_agglomerative
from utils.visualization import (
    plot_scatterplot3d,
    plot_scatterplot2d,
    plot_cluster_distribution,
    plot_cluster_profiles
)

# Show standard sidebar (which also injects styles.css)
show_sidebar()

# Page title
st.title("🌳 Agglomerative Clustering")
st.caption("Apply Hierarchical Agglomerative Clustering (Ward Linkage) and analyze demographic profile subdivisions.")

# Load active dataset
df_raw = st.session_state.df

if df_raw.empty:
    st.warning("Please upload a dataset or restore the default dataset to proceed.", icon=":material/warning:")
else:
    # Run preprocessing to get clean and scaled data
    with st.spinner("Preprocessing customer records..."):
        df_cleaned, df_encoded, X_scaled, X_pca, scaler, pca = preprocess_pipeline(df_raw)
        
    is_dark = st.context.theme.type == "dark"
    
    # ⚙️ Sidebar model settings specific to Agglomerative
    st.sidebar.markdown("---")
    st.sidebar.subheader("🌳 Agglomerative Settings")
    k = st.sidebar.slider(
        "Select Number of Clusters",
        min_value=2,
        max_value=10,
        value=st.session_state.get("agg_k", 4),
        step=1
    )
    
    # Reset training state if K value changes
    if st.session_state.get("agg_k") != k:
        st.session_state.agg_trained = False
        st.session_state.agg_k = k
        
    # Tab layout
    tab_train, tab_profiles, tab_inspect = st.tabs([
        "🚀 Model Training",
        "📊 Cluster Demographics & Profiles",
        "🔍 Customer Search & Inspection"
    ])
    
    with tab_train:
        col_btn, col_info = st.columns([1, 2])
        with col_btn:
            train_clicked = st.button("🚀 Train Agglomerative Model", type="primary", use_container_width=True)
            
        with col_info:
            if not st.session_state.agg_trained:
                st.caption("Click the button to fit hierarchical Agglomerative clustering (Ward linkage).")
            else:
                st.badge("Model Trained", icon=":material/check_circle:", color="green")
                
        # Trigger model training
        if train_clicked:
            with st.spinner("Running Agglomerative Clustering pipeline..."):
                # Simulate training progress bar
                progress_bar = st.progress(0)
                for i in range(100):
                    time.sleep(0.005)
                    progress_bar.progress(i + 1)
                
                # Fit Agglomerative
                model, labels, score, elapsed_time = run_agglomerative(X_pca, k)
                
                # Save to session state
                st.session_state.agg_model = model
                st.session_state.agg_labels = labels
                st.session_state.agg_score = score
                st.session_state.agg_time = elapsed_time
                
                # Add cluster labels to dataframe
                df_clustered = df_cleaned.copy()
                df_clustered["Cluster"] = labels
                st.session_state.agg_df = df_clustered
                
                st.session_state.agg_trained = True
                st.toast("Model trained successfully!", icon=":material/done_all:")
                st.rerun()
                
        # If model is already trained, display results
        if st.session_state.agg_trained:
            # Load trained elements
            labels = st.session_state.agg_labels
            score = st.session_state.agg_score
            df_clustered = st.session_state.agg_df
            elapsed_time = st.session_state.get("agg_time", 0.0)
            
            # Show Metrics
            col_m1, col_m2, col_m3 = st.columns(3)
            with col_m1:
                st.metric("Silhouette Score", f"{score:.4f}", help="Indicates the clustering quality (-1 to 1)")
            with col_m2:
                st.metric("Clusters Fitted (K)", k)
            with col_m3:
                st.metric("Training Execution Time", f"{elapsed_time * 1000:.1f} ms", help="Time taken to fit Agglomerative model")
                
            st.space("medium")
            
            # Show Plotly 3D PCA chart and size distribution
            col_chart3d, col_dist = st.columns([2, 1])
            
            with col_chart3d:
                st.subheader("3D PCA Cluster Projection", anchor=False)
                fig_3d = plot_scatterplot3d(X_pca, labels, dark_mode=is_dark)
                st.plotly_chart(fig_3d, width="stretch")
                
            with col_dist:
                st.subheader("Cluster Sizes", anchor=False)
                fig_dist = plot_cluster_distribution(labels, dark_mode=is_dark)
                st.plotly_chart(fig_dist, width="stretch")
                
            # Clustered dataset download button
            csv = df_clustered.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="⬇ Download Clustered Dataset (CSV)",
                data=csv,
                file_name="agglomerative_clustered_customers.csv",
                mime="text/csv",
                icon=":material/download:",
                key="download_agg_csv"
            )
            
        else:
            st.info("Agglomerative Model is not trained yet. Click 'Train Agglomerative Model' to start.", icon=":material/info:")
            
    with tab_profiles:
        if st.session_state.agg_trained:
            st.subheader("Group Demographics Profiling", anchor=False)
            
            # Render Group profiles comparison
            fig_profiles = plot_cluster_profiles(df_clustered, labels, dark_mode=is_dark)
            st.plotly_chart(fig_profiles, width="stretch")
            
            st.space("medium")
            
            # Cluster Summary Table
            st.subheader("Numerical Attributes Cluster Means", anchor=False)
            summary_cols = ["Age", "Income", "Total_spending", "Total_children", "Recency", "NumWebPurchases", "NumStorePurchases"]
            summary_df = df_clustered.groupby("Cluster")[summary_cols].mean().round(2).reset_index()
            st.dataframe(summary_df, width="stretch")
            
            # Dynamic Cluster Insights
            st.subheader("💡 Dynamic Segment Insights", anchor=False)
            overall_income = df_clustered["Income"].median()
            overall_spending = df_clustered["Total_spending"].median()
            
            for c_id in sorted(df_clustered["Cluster"].unique()):
                sub_df = df_clustered[df_clustered["Cluster"] == c_id]
                c_income = sub_df["Income"].mean()
                c_spending = sub_df["Total_spending"].mean()
                c_children = sub_df["Total_children"].mean()
                c_age = sub_df["Age"].mean()
                
                income_status = "High-income" if c_income > overall_income * 1.15 else ("Low-income" if c_income < overall_income * 0.85 else "Medium-income")
                spending_status = "High-spending" if c_spending > overall_spending * 1.15 else ("Low-spending" if c_spending < overall_spending * 0.85 else "Average-spending")
                family_status = "families" if c_children > 1.0 else "individual shoppers"
                age_status = "mature" if c_age > 50 else "younger"
                
                st.markdown(f"""
                - **Cluster {c_id}** ({len(sub_df):,} customers): Characterized by **{income_status}**, **{spending_status}** **{age_status}** **{family_status}** (Average Income: `${c_income:,.0f}`, Average Spending: `${c_spending:,.0f}`, Avg Children: `{c_children:.1f}`).
                """)
        else:
            st.info("Please train the model first to display demographic profiles.", icon=":material/info:")
            
    with tab_inspect:
        if st.session_state.agg_trained:
            st.subheader("Customer Record Inspection & Segmentation Search", anchor=False)
            
            # Filtering options
            col_sel_c, col_sel_x, col_sel_y = st.columns(3)
            with col_sel_c:
                filter_c = st.selectbox(
                    "Filter by Cluster Group",
                    options=["All"] + [f"Cluster {c}" for c in sorted(df_clustered["Cluster"].unique())]
                )
            with col_sel_x:
                scatter_x = st.selectbox("X-axis (Feature Compare)", summary_cols, index=1, key="agg_scatter_x")
            with col_sel_y:
                scatter_y = st.selectbox("Y-axis (Feature Compare)", summary_cols, index=2, key="agg_scatter_y")
                
            # Filter df
            if filter_c != "All":
                selected_cluster_int = int(filter_c.split(" ")[1])
                sub_df_filtered = df_clustered[df_clustered["Cluster"] == selected_cluster_int]
            else:
                sub_df_filtered = df_clustered
                
            # Interactive 2D scatter plot colored by cluster
            fig_agg_2d = plot_scatterplot2d(sub_df_filtered, scatter_x, scatter_y, "Cluster", dark_mode=is_dark)
            st.plotly_chart(fig_agg_2d, width="stretch")
            
            st.space("medium")
            
            # Show list of records
            st.subheader("📋 Segment Data Table", anchor=False)
            st.dataframe(sub_df_filtered, height=300)
        else:
            st.info("Please train the model first to inspect clustered customer records.", icon=":material/info:")
            
    # Footer
    st.markdown("""
    <div class="footer-container">
        SmartCart Marketing Analytics Dashboard • Powered by Python & Streamlit • Developer Portfolio Project
    </div>
    """, unsafe_allow_html=True)