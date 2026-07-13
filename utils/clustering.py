import streamlit as st
import numpy as np
import time
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score
from kneed import KneeLocator

@st.cache_data(ttl="1h", max_entries=10)
def compute_elbow_wcss(data):
    """
    Computes KMeans WCSS (Within-Cluster Sum of Squares) for k in 1 to 10.
    Used for the Elbow Method.
    """
    wcss = []
    k_range = range(1, 11)
    for k in k_range:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        kmeans.fit(data)
        wcss.append(kmeans.inertia_)
    return list(k_range), wcss

@st.cache_data(ttl="1h", max_entries=10)
def compute_silhouette_scores(data):
    """
    Computes KMeans silhouette scores for k in 2 to 10.
    """
    scores = []
    k_range = range(2, 11)
    for k in k_range:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = kmeans.fit_predict(data)
        score = silhouette_score(data, labels)
        scores.append(score)
    return list(k_range), scores

def run_kmeans(data, k):
    """
    Trains KMeans model on data and returns model, labels, silhouette score, and training time.
    """
    start_time = time.time()
    model = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = model.fit_predict(data)
    elapsed_time = time.time() - start_time
    
    # Calculate silhouette score (only possible if clusters > 1)
    if k > 1:
        score = silhouette_score(data, labels)
    else:
        score = 0.0
        
    return model, labels, score, elapsed_time

def run_agglomerative(data, k):
    """
    Trains Agglomerative Clustering on data and returns model, labels, silhouette score, and training time.
    """
    start_time = time.time()
    model = AgglomerativeClustering(n_clusters=k, linkage='ward')
    labels = model.fit_predict(data)
    elapsed_time = time.time() - start_time
    
    if k > 1:
        score = silhouette_score(data, labels)
    else:
        score = 0.0
        
    return model, labels, score, elapsed_time

def find_elbow_point(k_values, wcss):
    """
    Finds the optimal number of clusters using KneeLocator.
    """
    try:
        knee = KneeLocator(k_values, wcss, curve="convex", direction="decreasing")
        return knee.elbow
    except Exception:
        return None