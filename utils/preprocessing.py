import pandas as pd
import numpy as np
import streamlit as st
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.decomposition import PCA

@st.cache_data(ttl="1h", max_entries=10)
def load_data(path_or_buffer):
    """
    Load the CSV dataset and return as a pandas DataFrame.
    """
    return pd.read_csv(path_or_buffer)

def preprocess_pipeline(df_raw: pd.DataFrame):
    """
    Applies the exact preprocessing pipeline from the Jupyter Notebook:
    1. Impute Income missing values with the median.
    2. Feature engineering:
       - Age = 2026 - Year_Birth
       - Dt_Customer converted to datetime
       - customer_Tenure_Days relative to max date
       - Total_spending (sum of spending categories)
       - Total_children (Kidhome + Teenhome)
       - Education grouping
       - Living_With grouping based on Marital_Status
    3. Outlier removal:
       - Age < 90
       - Income < 600,000
    4. One-hot encoding of categorical variables with fixed category levels.
    5. Standard Scaling.
    6. PCA (n_components=3).
    
    Returns:
        df_cleaned: The unencoded dataframe with engineered features and outliers removed.
        df_encoded: The one-hot encoded features.
        X_scaled: Scaled feature array.
        X_pca: 3-component PCA projection array.
        scaler: The fitted StandardScaler.
        pca: The fitted PCA model.
    """
    df = df_raw.copy()
    
    # 1. Impute missing Income values
    median_income = df["Income"].median()
    df["Income"] = df["Income"].fillna(median_income)
    
    # 2. Feature engineering
    df["Age"] = 2026 - df["Year_Birth"]
    df["Dt_Customer"] = pd.to_datetime(df["Dt_Customer"], dayfirst=True)
    reference_date = df["Dt_Customer"].max()
    df["customer_Tenure_Days"] = (reference_date - df["Dt_Customer"]).dt.days
    
    spending_cols = ["MntWines", "MntFruits", "MntMeatProducts", "MntFishProducts", "MntSweetProducts", "MntGoldProds"]
    df["Total_spending"] = df[spending_cols].sum(axis=1)
    df["Total_children"] = df["Kidhome"] + df["Teenhome"]
    
    df["Education"] = df["Education"].replace({
        "Basic": "UnderGraduate", "2n Cycle": "UnderGraduate",
        "Graduation": "Graduate",
        "Master": "PostGraduate", "PhD": "PostGraduate"
    })
    
    df["Living_With"] = df["Marital_Status"].replace({
        "Married": "Partner", "Together": "Partner",
        "Single": "Alone", "Divorced": "Alone",
        "Widow": "Alone", "Absurd": "Alone", "YOLO": "Alone",
        "Alone": "Alone"  # handle case if already mapped
    })
    
    # Clean up any unmapped Marital_Status to default 'Alone'
    known_statuses = ["Partner", "Alone"]
    df["Living_With"] = df["Living_With"].apply(lambda x: x if x in known_statuses else "Alone")
    
    # 3. Outlier removal
    df_cleaned = df[(df["Age"] < 90) & (df["Income"] < 600000)].copy()
    
    # Columns to drop for encoding features
    drop_cols = ["ID", "Year_Birth", "Marital_Status", "Kidhome", "Teenhome", "Dt_Customer"] + spending_cols
    df_features = df_cleaned.drop(columns=drop_cols)
    
    # 4. One-hot encoding (Fixed category sorting to ensure deterministic shape)
    cat_cols = ["Education", "Living_With"]
    ohe = OneHotEncoder(
        categories=[
            ["Graduate", "PostGraduate", "UnderGraduate"],
            ["Alone", "Partner"]
        ],
        sparse_output=False
    )
    
    enc_cols = ohe.fit_transform(df_features[cat_cols])
    enc_df = pd.DataFrame(
        enc_cols, 
        columns=ohe.get_feature_names_out(cat_cols), 
        index=df_features.index
    )
    
    df_encoded = pd.concat([df_features.drop(columns=cat_cols), enc_df], axis=1)
    
    # 5. Scaling
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df_encoded)
    
    # 6. PCA (Dimensionality Reduction)
    pca = PCA(n_components=3, random_state=42)
    X_pca = pca.fit_transform(X_scaled)
    
    return df_cleaned, df_encoded, X_scaled, X_pca, scaler, pca