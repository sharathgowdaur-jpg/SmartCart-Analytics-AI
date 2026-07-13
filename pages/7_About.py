import streamlit as st
from utils.sidebar import show_sidebar

# Show standard sidebar (which also injects styles.css)
show_sidebar()

# Page title
st.title("ℹ About Project")
st.caption("Background context, mathematical algorithms, technology architecture, and author profiles.")

st.space("medium")

# Grid layout for descriptions
col_left, col_right = st.columns([2, 1])

with col_left:
    with st.container(border=True):
        st.subheader("🛒 Project Overview", anchor=False)
        st.markdown("""
        The **SmartCart Customer Segmentation Dashboard** is an interactive web-based marketing analytics platform. 
        It leverages unsupervised machine learning to group customers based on their purchase transaction profiles, 
        demographics (age, education level, living arrangements), and interaction behaviors (web purchases, complaints, store visits).
        
        Using the customer segments discovered here, marketing teams can design hyper-targeted email campaigns, 
        optimize seasonal inventory allocations, and implement personalized discount codes.
        """)
        
    with st.container(border=True):
        st.subheader("💼 Business Problem Statement", anchor=False)
        st.markdown("""
        In modern retail, a **one-size-fits-all** marketing strategy is highly inefficient and expensive. 
        Some customers are high-spending bargain hunters, while others are low-income families looking for daily basic needs. 
        Sending identical marketing pitches to everyone leads to lower conversion rates and customer fatigue.
        
        **Objective:** Group the customer base into distinct clusters using mathematical similarities in behavior. 
        This enables the marketing department to understand customer demographics and allocate resources to segments with the highest return on investment.
        """)
        
    with st.container(border=True):
        st.subheader("📐 Unsupervised Clustering Algorithms", anchor=False)
        
        st.markdown("#### 1. K-Means Clustering")
        st.markdown("""
        K-Means is a centroid-based clustering algorithm. It works by:
        1. Initializing $K$ cluster centroids randomly.
        2. Assigning each customer to the nearest centroid based on Euclidean distance.
        3. Recalculating the centroids as the mean of all customers assigned to that cluster.
        4. Repeating steps 2-3 until centroids stabilize.
        
        *Validation used:* The **Elbow Method** (minimizing Within-Cluster Sum of Squares) and **Silhouette Scores** are analyzed to determine the optimal $K$.
        """)
        
        st.markdown("#### 2. Agglomerative Hierarchical Clustering")
        st.markdown("""
        Agglomerative Clustering is a bottom-up hierarchical clustering method. It works by:
        1. Initializing each customer profile as its own individual cluster.
        2. Finding the two closest clusters and merging them.
        3. Repeating step 2 until all points are merged into a single cluster hierarchical tree (dendrogram).
        
        *Linkage criteria used:* **Ward's Linkage**, which minimizes the variance of the clusters being merged.
        """)

with col_right:
    with st.container(border=True):
        st.subheader("🛠️ Technical Architecture", anchor=False)
        st.markdown("""
        **Core Programming:**
        - **Python 3.10+**
        - **Streamlit** (App UI)
        
        **Machine Learning:**
        - **Scikit-Learn** (StandardScaler, OneHotEncoder, PCA, KMeans, AgglomerativeClustering)
        - **Kneed** (Automated elbow detection)
        
        **Interactive Visualizations:**
        - **Plotly Express**
        - **Plotly Graph Objects**
        
        **Data Processing:**
        - **Pandas & NumPy**
        """)
        
    with st.container(border=True):
        st.subheader("👤 Author & Portfolio", anchor=False)
        st.markdown("""
        **Developer:** Sharath U R
        
        **Role:** Student learning Python and Data Science
        
        If you have any feedback or would like to collaborate, connect with me via the links below:
        """)
        
        # Social links buttons
        st.link_button(
            "🌐 View GitHub Profile",
            "https://github.com/",
            icon=":material/code:",
            use_container_width=True
        )
        st.link_button(
            "💼 Connect on LinkedIn",
            "https://linkedin.com/in/sharath-u-r",
            icon=":material/work:",
            use_container_width=True
        )

# Footer
st.markdown("""
<div class="footer-container">
    SmartCart Marketing Analytics Dashboard • Powered by Python & Streamlit • Developer Portfolio Project
</div>
""", unsafe_allow_html=True)