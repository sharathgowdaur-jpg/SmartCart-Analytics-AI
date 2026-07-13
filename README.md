# 🛒 SmartCart Customer Segmentation Dashboard

An interactive, production-ready, and responsive Streamlit analytics dashboard that performs customer segmentation using machine learning.

This project converts raw demographic and transaction data into actionable marketing cohorts using two algorithms: **K-Means Clustering** and **Hierarchical Agglomerative Clustering**.

---

## 🌟 Key Features

1. **Modular ML Preprocessing Pipeline**: Complete data cleaning, imputation, and feature engineering (calculating Age, Customer Tenure Days, Total Spending, and Total Children).
2. **Dimensionality Reduction (PCA)**: Leverages Principal Component Analysis (PCA) to reduce 18 preprocessed attributes down to 3 components for 3D visual cluster projection.
3. **Interactive Exploratory Data Analysis**: Zoomable Plotly distributions, boxplots, multi-variate scatter plots, and correlation heatmaps with live dataset filters.
4. **Optimal Cluster Selection Diagnostics**: Visual diagnostic curves showing the Elbow Method (WCSS) and Silhouette Coefficients for $K \in [2, 10]$ to support empirical cluster count decisions.
5. **Interactive 3D Cluster Visualizations**: Beautiful 3D PCA cluster scattering that updates interactively with custom data loads.
6. **Detailed Segment Profiling & Demographics**: Group summaries, dynamic segment profiling descriptions, top customer listings, and cluster-based record filters.
7. **Cross-Algorithm Comparison**: Side-by-side analysis of Silhouette coefficients, compute speeds (ms), and automatic data-driven model recommendations.
8. **Robust Data Validation & File Handling**: Global sidebar uploader supporting custom customer datasets with automated schema verification and clustered output downloads (CSV).
9. **Universal Theme Compatibility**: Full support for both light and dark mode modes via native Streamlit CSS tokens.

---

## 🛠️ Technology Stack

- **Application Framework**: Streamlit
- **Machine Learning & Pipeline**: Scikit-Learn (StandardScaler, OneHotEncoder, PCA, KMeans, AgglomerativeClustering)
- **Mathematical Optimization**: Kneed (Automated Elbow point detection)
- **Data Engineering**: Pandas, NumPy
- **Interactive Plotting**: Plotly Express, Plotly Graph Objects

---

## 📂 Project Structure

```text
SmartCart/
├── app.py                      # Main entry point and page navigation router
├── requirements.txt            # Project dependencies
├── README.md                   # Project documentation
├── smartcart_customers.csv     # Default baseline dataset
│
├── pages/                      # Multi-page views
│   ├── 1_Home.py               # KPI summary and ML pipeline overview
│   ├── 2_Dataset.py            # Data table inspector and search utility
│   ├── 3_EDA.py                # Plotly exploratory data analysis
│   ├── 4_KMeans.py             # K-Means diagnostics and profiling
│   ├── 5_Agglomerative.py      # Agglomerative diagnostics and profiling
│   ├── 6_Comparison.py         # Performance, speed comparison and recommendation
│   └── 7_About.py              # Technical definitions and author profile
│
├── utils/                      # Modular backend code
│   ├── preprocessing.py        # Numerical transformations & PCA pipeline
│   ├── clustering.py           # KMeans, Agglomerative clustering functions
│   ├── visualization.py        # Reusable Plotly graphing elements
│   └── sidebar.py              # Stateful sidebar and CSV uploading
│
├── assets/                     # Media & Styling
│   ├── logo.png                # Brand logo
│   └── styles.css              # Custom card, shadows, and hover layouts
│
└── .streamlit/
    └── config.toml             # Custom Light/Dark theme configuration
```

---

## 🚀 Running the App Locally

### 1. Clone the repository
```bash
git clone https://github.com/your-username/smartcart-segmentation.git
cd smartcart-segmentation
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Launch the Streamlit server
```bash
streamlit run app.py
```

The app will launch in your browser at `http://localhost:8501`.