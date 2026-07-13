import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from utils.sidebar import show_sidebar
from utils.preprocessing import preprocess_pipeline
from utils.clustering import run_kmeans, run_agglomerative

# Show standard sidebar (which also injects styles.css)
show_sidebar()

# Page title
st.title("📈 Model Comparison")
st.caption("Compare K-Means and Agglomerative Clustering performance side-by-side using separation scores and training speeds.")

# Load active dataset
df_raw = st.session_state.df

if df_raw.empty:
    st.warning("Please upload a dataset or restore the default dataset to proceed.", icon=":material/warning:")
else:
    # Run preprocessing to get clean and scaled data
    with st.spinner("Preprocessing customer records..."):
        df_cleaned, df_encoded, X_scaled, X_pca, scaler, pca = preprocess_pipeline(df_raw)
        
    is_dark = st.context.theme.type == "dark"
    
    # ⚙️ Sidebar model settings specific to Comparison
    st.sidebar.markdown("---")
    st.sidebar.subheader("📈 Comparison Settings")
    k = st.sidebar.slider(
        "Compare at K Clusters",
        min_value=2,
        max_value=10,
        value=st.session_state.get("kmeans_k", st.session_state.get("agg_k", 4)),
        step=1
    )
    
    # Auto-train models in background if not already trained at current K
    # If the user changed K in the comparison page, reset trained state
    if st.session_state.get("comp_k") != k:
        st.session_state.kmeans_trained = False
        st.session_state.agg_trained = False
        st.session_state.comp_k = k
        
    # Fit KMeans in background if needed
    if not st.session_state.kmeans_trained:
        with st.spinner("Training K-Means in background..."):
            model, labels, score, elapsed_time = run_kmeans(X_pca, k)
            st.session_state.kmeans_model = model
            st.session_state.kmeans_labels = labels
            st.session_state.kmeans_score = score
            st.session_state.kmeans_time = elapsed_time
            
            df_clustered = df_cleaned.copy()
            df_clustered["Cluster"] = labels
            st.session_state.kmeans_df = df_clustered
            st.session_state.kmeans_k = k
            st.session_state.kmeans_trained = True
            
    # Fit Agglomerative in background if needed
    if not st.session_state.agg_trained:
        with st.spinner("Training Agglomerative in background..."):
            model, labels, score, elapsed_time = run_agglomerative(X_pca, k)
            st.session_state.agg_model = model
            st.session_state.agg_labels = labels
            st.session_state.agg_score = score
            st.session_state.agg_time = elapsed_time
            
            df_clustered = df_cleaned.copy()
            df_clustered["Cluster"] = labels
            st.session_state.agg_df = df_clustered
            st.session_state.agg_k = k
            st.session_state.agg_trained = True

    # Retrieve values
    km_score = st.session_state.kmeans_score
    km_time = st.session_state.kmeans_time
    agg_score = st.session_state.agg_score
    agg_time = st.session_state.agg_time
    
    # RENDER COMPONENT
    st.subheader(f"Performance Metrics Comparison (K={k})", anchor=False)
    
    col_km, col_agg = st.columns(2)
    
    with col_km:
        with st.container(border=True):
            st.markdown("### 🤖 K-Means Clustering")
            st.metric("Silhouette Score", f"{km_score:.4f}", help="Score closer to 1 implies better grouping separation")
            st.metric("Execution Time", f"{km_time * 1000:.1f} ms", help="Compute execution speed in milliseconds")
            st.metric("Clusters Fitted", k)
            
    with col_agg:
        with st.container(border=True):
            st.markdown("### 🌳 Agglomerative Clustering")
            st.metric("Silhouette Score", f"{agg_score:.4f}", help="Score closer to 1 implies better grouping separation")
            st.metric("Execution Time", f"{agg_time * 1000:.1f} ms", help="Compute execution speed in milliseconds")
            st.metric("Clusters Fitted", k)
            
    st.space("medium")
    
    # Plotly comparison charts
    st.subheader("Performance Visualizations", anchor=False)
    
    # Prepare comparison dataframe
    df_comp = pd.DataFrame({
        "Algorithm": ["K-Means", "Agglomerative", "K-Means", "Agglomerative"],
        "Metric": ["Silhouette Score", "Silhouette Score", "Execution Time (ms)", "Execution Time (ms)"],
        "Value": [km_score, agg_score, km_time * 1000, agg_time * 1000]
    })
    
    col_c1, col_c2 = st.columns(2)
    
    with col_c1:
        # Silhouette Comparison
        df_sil = df_comp[df_comp["Metric"] == "Silhouette Score"]
        fig_sil = px.bar(
            df_sil,
            x="Algorithm",
            y="Value",
            color="Algorithm",
            color_discrete_sequence=["#2563EB", "#10B981"],
            labels={"Value": "Silhouette Score"}
        )
        fig_sil.update_layout(showlegend=False)
        fig_sil.update_layout(
            title={
                'text': "Silhouette Score (Higher is Better)",
                'x': 0.5,
                'xanchor': 'center'
            },
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)'
        )
        st.plotly_chart(fig_sil, width="stretch")
        
    with col_c2:
        # Speed Comparison
        df_speed = df_comp[df_comp["Metric"] == "Execution Time (ms)"]
        fig_speed = px.bar(
            df_speed,
            x="Algorithm",
            y="Value",
            color="Algorithm",
            color_discrete_sequence=["#2563EB", "#10B981"],
            labels={"Value": "Time (milliseconds)"}
        )
        fig_speed.update_layout(showlegend=False)
        fig_speed.update_layout(
            title={
                'text': "Execution Time (Lower is Better)",
                'x': 0.5,
                'xanchor': 'center'
            },
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)'
        )
        st.plotly_chart(fig_speed, width="stretch")
        
    st.space("medium")
    
    # Summary Table Comparison
    st.subheader("Comparison Summary Table", anchor=False)
    summary_df = pd.DataFrame({
        "Metric Attribute": ["Clusters Count (K)", "Silhouette Coefficient", "Training Time (ms)"],
        "K-Means Model": [k, f"{km_score:.5f}", f"{km_time * 1000:.2f} ms"],
        "Agglomerative Model": [k, f"{agg_score:.5f}", f"{agg_time * 1000:.2f} ms"]
    })
    st.dataframe(summary_df, width="stretch")
    
    st.space("medium")
    
    # 💡 Smart Recommendation Card
    st.subheader("💡 Dynamic Model Recommendation", anchor=False)
    
    # Recommendation logic
    better_score_model = "Agglomerative Clustering" if agg_score > km_score else "K-Means Clustering"
    worse_score_model = "K-Means Clustering" if agg_score > km_score else "Agglomerative Clustering"
    score_diff = abs(agg_score - km_score)
    
    faster_model = "K-Means" if km_time < agg_time else "Agglomerative"
    speed_ratio = agg_time / km_time if km_time < agg_time else km_time / agg_time
    
    recommendation_text = f"""
    Based on mathematical metrics computed on the active dataset:
    
    1. **Silhouette Separation Quality**: **{better_score_model}** performed better with a score of `{max(km_score, agg_score):.4f}` 
       (which is `{score_diff:.4f}` higher than {worse_score_model}'s score of `{min(km_score, agg_score):.4f}`).
       This indicates that **{better_score_model}** created more cohesive and distinct customer segments.
       
    2. **Computational Speed**: **{faster_model}** was `{speed_ratio:.1f}x` faster, training in `{min(km_time, agg_time)*1000:.1f} ms` 
       compared to `{max(km_time, agg_time)*1000:.1f} ms`.
       
    ### 🏆 Final Verdict
    For this customer segmentation profile, we recommend using **{better_score_model}** for the marketing database because it provides more statistically reliable customer partitions. 
    However, if deploying to a massive real-time streaming pipeline where sub-millisecond fitting speed is critical, K-Means is a highly viable alternative due to its rapid execution profile.
    """
    
    st.info(recommendation_text, icon=":material/workspace_premium:")

    # Footer
    st.markdown("""
    <div class="footer-container">
        SmartCart Marketing Analytics Dashboard • Powered by Python & Streamlit • Developer Portfolio Project
    </div>
    """, unsafe_allow_html=True)