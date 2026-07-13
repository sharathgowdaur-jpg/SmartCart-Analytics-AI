import plotly.express as px
import plotly.figure_factory as ff
import plotly.graph_objects as go
import pandas as pd
import numpy as np

# A professional blue/slate-centric palette
PALETTE = ["#2563EB", "#10B981", "#F59E0B", "#EC4899", "#8B5CF6", "#EF4444", "#06B6D4", "#64748B"]

def apply_layout_styles(fig, title_text, dark_mode=False):
    """
    Applies custom styling to a Plotly figure to make it look premium and responsive.
    """
    bg_color = "#0F172A" if dark_mode else "#ffffff"
    text_color = "#F8FAFC" if dark_mode else "#0F172A"
    grid_color = "rgba(255, 255, 255, 0.1)" if dark_mode else "rgba(0, 0, 0, 0.05)"
    
    fig.update_layout(
        title={
            'text': title_text,
            'y': 0.95,
            'x': 0.5,
            'xanchor': 'center',
            'yanchor': 'top',
            'font': {'size': 16, 'weight': 'bold'}
        },
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(
            family="Inter, sans-serif",
            size=11,
            color=text_color
        ),
        margin=dict(l=40, r=40, t=60, b=40),
        xaxis=dict(
            gridcolor=grid_color,
            zerolinecolor=grid_color,
            linecolor=grid_color
        ),
        yaxis=dict(
            gridcolor=grid_color,
            zerolinecolor=grid_color,
            linecolor=grid_color
        )
    )
    # Enable zoom & pan but disable unnecessary double-click reset behaviors that can be annoying
    fig.update_layout(dragmode="pan")
    return fig

def plot_distribution(df, column, dark_mode=False):
    """
    Plot interactive histogram.
    """
    fig = px.histogram(
        df,
        x=column,
        nbins=30,
        color_discrete_sequence=[PALETTE[0]],
        marginal="box", # Adds a box plot on top
        opacity=0.85
    )
    apply_layout_styles(fig, f"Distribution of {column.replace('_', ' ').title()}", dark_mode)
    fig.update_layout(bargap=0.05)
    return fig

def plot_boxplot(df, column, dark_mode=False):
    """
    Plot interactive box plot.
    """
    fig = px.box(
        df,
        y=column,
        color_discrete_sequence=[PALETTE[1]]
    )
    apply_layout_styles(fig, f"Box Plot of {column.replace('_', ' ').title()}", dark_mode)
    return fig

def plot_scatterplot2d(df, x, y, color_col=None, dark_mode=False):
    """
    Plot interactive 2D scatter plot.
    """
    # Convert color column to string categorical if present
    color_series = df[color_col].astype(str) if color_col else None
    color_title = color_col.replace('_', ' ').title() if color_col else None
    
    fig = px.scatter(
        df,
        x=x,
        y=y,
        color=color_series,
        color_discrete_sequence=PALETTE,
        hover_data=["ID"] if "ID" in df.columns else None,
        opacity=0.75,
        labels={color_col: color_title} if color_col else {}
    )
    title = f"{x.replace('_', ' ').title()} vs {y.replace('_', ' ').title()}"
    if color_col:
        title += f" by {color_title}"
    apply_layout_styles(fig, title, dark_mode)
    fig.update_traces(marker=dict(size=7, line=dict(width=0.5, color='white')))
    return fig

def plot_scatterplot3d(pca_data, labels, dark_mode=False):
    """
    Plot interactive 3D PCA scatter plot.
    """
    df_pca = pd.DataFrame(pca_data, columns=["PCA1", "PCA2", "PCA3"])
    df_pca["Cluster"] = labels.astype(str)
    
    fig = px.scatter_3d(
        df_pca,
        x="PCA1",
        y="PCA2",
        z="PCA3",
        color="Cluster",
        color_discrete_sequence=PALETTE,
        opacity=0.8,
        height=700
    )
    
    bg_color = "rgba(0,0,0,0)"
    text_color = "#F8FAFC" if dark_mode else "#0F172A"
    grid_color = "rgba(255, 255, 255, 0.1)" if dark_mode else "rgba(0, 0, 0, 0.08)"
    
    fig.update_layout(
        title={
            'text': "3D Principal Component Projection",
            'y': 0.95,
            'x': 0.5,
            'xanchor': 'center'
        },
        paper_bgcolor=bg_color,
        font=dict(family="Inter, sans-serif", size=11, color=text_color),
        scene=dict(
            xaxis=dict(backgroundcolor=bg_color, gridcolor=grid_color, showbackground=False),
            yaxis=dict(backgroundcolor=bg_color, gridcolor=grid_color, showbackground=False),
            zaxis=dict(backgroundcolor=bg_color, gridcolor=grid_color, showbackground=False)
        ),
        margin=dict(l=0, r=0, t=40, b=0)
    )
    fig.update_traces(marker=dict(size=5, line=dict(width=0.1, color='white')))
    return fig

def plot_correlation_heatmap(df, numeric_cols, dark_mode=False):
    """
    Plot correlation matrix annotated heatmap.
    """
    corr = df[numeric_cols].corr().round(2)
    
    # We create heatmap with Plotly graph objects or express for better layout styling
    fig = px.imshow(
        corr,
        text_auto=True,
        color_continuous_scale="RdBu",
        zmin=-1.0,
        zmax=1.0
    )
    apply_layout_styles(fig, "Correlation Heatmap", dark_mode)
    fig.update_layout(coloraxis_colorbar=dict(title="Corr"))
    return fig

def plot_cluster_distribution(labels, dark_mode=False):
    """
    Plot bar chart showing cluster size distribution.
    """
    unique, counts = np.unique(labels, return_counts=True)
    df_dist = pd.DataFrame({
        "Cluster": [f"Cluster {u}" for u in unique],
        "Customers": counts,
        "Percentage": (counts / len(labels) * 100).round(1)
    })
    
    fig = px.bar(
        df_dist,
        x="Cluster",
        y="Customers",
        text="Percentage",
        color="Cluster",
        color_discrete_sequence=PALETTE,
        labels={"Customers": "Number of Customers"}
    )
    fig.update_traces(
        texttemplate='%{text}%', 
        textposition='outside',
        cliponaxis=False
    )
    apply_layout_styles(fig, "Cluster Distribution", dark_mode)
    return fig

def plot_cluster_profiles(df_cleaned, cluster_labels, dark_mode=False):
    """
    Generates a grouped bar chart comparing key features across clusters.
    """
    df = df_cleaned.copy()
    df["Cluster"] = [f"Cluster {c}" for c in cluster_labels]
    
    features = ["Age", "Income", "Total_spending", "Total_children"]
    df_grouped = df.groupby("Cluster")[features].mean().reset_index()
    
    # Melt dataframe for plotting
    df_melted = df_grouped.melt(id_vars="Cluster", value_vars=features, var_name="Feature", value_name="Average Value")
    
    fig = px.bar(
        df_melted,
        x="Feature",
        y="Average Value",
        color="Cluster",
        barmode="group",
        color_discrete_sequence=PALETTE,
        title="Clustering Feature Profiles (Averages)"
    )
    apply_layout_styles(fig, "Feature Averages by Cluster", dark_mode)
    return fig

def plot_elbow_curve(k_range, wcss, elbow_k=None, dark_mode=False):
    """
    Plot the Elbow Curve.
    """
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=k_range,
        y=wcss,
        mode='lines+markers',
        marker=dict(size=8, color=PALETTE[0]),
        line=dict(width=3, color=PALETTE[0]),
        name='WCSS'
    ))
    
    if elbow_k:
        # Highlight elbow
        elbow_wcss = wcss[k_range.index(elbow_k)]
        fig.add_trace(go.Scatter(
            x=[elbow_k],
            y=[elbow_wcss],
            mode='markers',
            marker=dict(size=14, color=PALETTE[5], symbol='star'),
            name=f'Elbow Point (K={elbow_k})'
        ))
        
    apply_layout_styles(fig, "Elbow Method for Optimal K", dark_mode)
    fig.update_layout(
        xaxis=dict(title="Number of Clusters (K)", tickmode='linear', tick0=1, dtick=1),
        yaxis=dict(title="WCSS (Inertia)")
    )
    return fig

def plot_silhouette_curve(k_range, scores, dark_mode=False):
    """
    Plot the Silhouette Score Curve.
    """
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=k_range,
        y=scores,
        mode='lines+markers',
        marker=dict(size=8, color=PALETTE[1]),
        line=dict(width=3, color=PALETTE[1]),
        name='Silhouette Score'
    ))
    
    # Highlight max score
    max_idx = np.argmax(scores)
    max_k = k_range[max_idx]
    max_score = scores[max_idx]
    
    fig.add_trace(go.Scatter(
        x=[max_k],
        y=[max_score],
        mode='markers',
        marker=dict(size=14, color=PALETTE[5], symbol='star'),
        name=f'Optimal (K={max_k}, Score={max_score:.3f})'
    ))
    
    apply_layout_styles(fig, "Silhouette Coefficient by K", dark_mode)
    fig.update_layout(
        xaxis=dict(title="Number of Clusters (K)", tickmode='linear', tick0=2, dtick=1),
        yaxis=dict(title="Silhouette Score")
    )
    return fig