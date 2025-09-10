# pages/3_🗺️_Interactive_Map.py
import streamlit as st
import pandas as pd
import numpy as np
import hdbscan
from sklearn.neighbors import NearestNeighbors
import folium
from streamlit_folium import st_folium
import matplotlib.pyplot as plt
import seaborn as sns

st.title("🗺️ Interactive Hotspot Map & Classifier")

# Retrieve data from session state
if 'df_clean' not in st.session_state:
    st.warning("Please run the Home page first to load data.")
    st.stop()

df_clean = st.session_state.df_clean
df_spatial_scaled = st.session_state.df_spatial_scaled
scaler = st.session_state.scaler
db_model = st.session_state.db_model
hdb_model = st.session_state.hdb_model

# --- App Layout ---
st.write("Explore the crime hotspots identified by the different models. Click on the map to analyze a specific location.")

# Sidebar for controls and analysis results
st.sidebar.header("Map Controls")
model_choice = st.sidebar.radio("Choose a model to display:", ("DBSCAN", "HDBSCAN"))

# --- Interactive Map ---
chicago_map = folium.Map(location=[41.8781, -87.6298], zoom_start=10)
cluster_col = 'DBSCAN_Cluster' if model_choice == 'DBSCAN' else 'HDBSCAN_Cluster'
df_display = df_clean[df_clean[cluster_col] != -1].copy()

if len(df_display) > 20000:
    df_display = df_display.sample(n=20000, random_state=42)

unique_labels = df_display[cluster_col].unique()
colors = plt.get_cmap('tab20')(np.linspace(0, 1, len(unique_labels)))
color_dict = {label: f"#{int(r*255):02x}{int(g*255):02x}{int(b*255):02x}" for label, (r, g, b, a) in zip(unique_labels, colors)}

for index, row in df_display.iterrows():
    folium.CircleMarker(
        location=[row['Latitude'], row['Longitude']], radius=2,
        color=color_dict.get(row[cluster_col], 'gray'), fill=True, fill_opacity=0.7
    ).add_to(chicago_map)

map_data = st_folium(chicago_map, width=1000, height=600)

# --- Analysis Sidebar ---
st.sidebar.header("Location Analysis")
if map_data['last_clicked']:
    lat, lon = map_data['last_clicked']['lat'], map_data['last_clicked']['lng']
    st.sidebar.write(f"**Selected:** Lat: `{lat:.4f}`, Lon: `{lon:.4f}`")
    
    new_point_scaled = scaler.transform(pd.DataFrame({'Longitude': [lon], 'Latitude': [lat]}))
    
    if model_choice == 'DBSCAN':
        neighbors = NearestNeighbors(radius=db_model.eps).fit(df_spatial_scaled)
        distances, indices = neighbors.radius_neighbors(new_point_scaled)
        cluster_id = db_model.labels_[indices[0][0]] if len(indices[0]) > 0 else -1
    else: # HDBSCAN
        cluster_id, _ = hdbscan.approximate_predict(hdb_model, new_point_scaled)
        cluster_id = cluster_id[0]
        
    if cluster_id == -1:
        st.sidebar.warning("This location is considered **Noise** (an isolated point) by the model.")
    else:
        st.sidebar.success(f"This location belongs to **Hotspot {cluster_id}**.")
        hotspot_df = df_clean[df_clean[cluster_col] == cluster_id]
        st.sidebar.subheader("Hotspot Crime Profile:")
        
        fig, ax = plt.subplots()
        top_crimes = hotspot_df['Primary Type'].value_counts().head(5)
        sns.barplot(x=top_crimes.values, y=top_crimes.index, ax=ax)
        ax.set_title("Top 5 Crime Types")
        ax.set_xlabel("Count")
        st.sidebar.pyplot(fig)
else:
    st.sidebar.info("Click on a location on the map to analyze it.")