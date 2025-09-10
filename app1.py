import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler
# Add any other necessary imports

# --- 1. DATA LOADING AND ANALYSIS ---
# (Place your code here to load and clean the data, run DBSCAN, and get the final 'df_clean' DataFrame)
# Example placeholder:
# df_clean = pd.read_csv('chicago_crime_clean.csv')
# scaler = StandardScaler()
# df_spatial_scaled = scaler.fit_transform(df_clean[['Longitude', 'Latitude']])
# db = DBSCAN(eps=0.015, min_samples=4).fit(df_spatial_scaled)
# df_clean['Cluster'] = db.labels_

df_clean = pd.read_csv("C:/Users/Aman/Downloads/chicago_crime_clean.csv")
spatial_features = ['Longitude', 'Latitude']
df_spatial = df_clean[spatial_features].copy()

# 2. Scale the features
# This is crucial for distance-based algorithms like DBSCAN to work correctly.
# It ensures that longitude and latitude are treated with equal importance.
scaler = StandardScaler()
df_spatial_scaled = scaler.fit_transform(df_spatial)
db = DBSCAN(eps=0.015, min_samples=4).fit(df_spatial_scaled)
df_clean['Cluster'] = db.labels_


# --- 2. STREAMLIT DASHBOARD CODE ---

st.title("Chicago Crime Pattern Analysis")
st.write("This dashboard analyzes crime data to identify hotspots and uncover behavioral patterns using DBSCAN clustering and Association Rule Mining.")

# --- Section 1: Hotspot Map ---
st.header("1. Identifying Crime Hotspots with DBSCAN")
st.write("The map below shows 1,406 crime hotspots identified. Each color represents a distinct high-crime area.")

if st.checkbox("Show Chicago Crime Hotspot Map"):
    fig, ax = plt.subplots(figsize=(10, 10))
    sns.scatterplot(
        data=df_clean[df_clean['Cluster'] != -1],
        x='Longitude',
        y='Latitude',
        hue='Cluster',
        palette='tab20',
        s=5,
        legend=None,
        ax=ax
    )
    st.pyplot(fig)

# --- Section 2: Interactive Analyzer ---
st.header("2. Interactive Hotspot Analyzer")
st.write("Select a specific hotspot from the dropdown to see its unique crime signature.")

top_hotspots = df_clean[df_clean['Cluster'] != -1]['Cluster'].value_counts().head(20).index
selected_cluster = st.selectbox('Select a Hotspot (by Cluster ID):', top_hotspots)

if selected_cluster is not None:
    hotspot_df = df_clean[df_clean['Cluster'] == selected_cluster]
    st.subheader(f"Top Crime Types in Hotspot {selected_cluster}")
    
    fig, ax = plt.subplots()
    top_crimes = hotspot_df['Primary Type'].value_counts().head(5)
    sns.barplot(x=top_crimes.values, y=top_crimes.index, ax=ax)
    st.pyplot(fig)

# --- Section 3: Advanced Insights ---
st.header("3. Uncovering Deeper Patterns")

st.subheader("Key Behavioral Rules (from Association Rule Mining)")
st.write("Using Association Rule Mining, we found specific patterns. For example:")
st.text("RULE: IF a crime is in the 'background' area (Cluster 1) at 2 PM, THEN it's 1.3x more likely to be a THEFT.")
# Optional: st.dataframe(rules.head(5))

st.subheader("Advanced Model Comparison: DBSCAN vs. HDBSCAN")
st.write("""
**DBSCAN:** Found 1,406 clusters and only 1,710 noise points. It was very inclusive.
**HDBSCAN:** Found 1,225 clusters but classified over 370,000 points as noise. It was much stricter, identifying only the most dense and stable hotspots.
""")
st.write("**Conclusion:** This shows that while crime is widespread, only a subset of areas represent persistent, high-density hotspots.")