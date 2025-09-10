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
from scipy.spatial import ConvexHull

st.title("🗺️ Interactive Hotspot Map & Classifier")

# --- Retrieve data from session state ---
if 'df_clean' not in st.session_state:
    st.warning("Please run the Home page first to load data.")
    st.stop()

df_clean = st.session_state.df_clean
df_spatial_scaled = st.session_state.df_spatial_scaled
scaler = st.session_state.scaler
db_model = st.session_state.db_model
hdb_model = st.session_state.hdb_model

# --- App Layout ---
st.sidebar.header("Map Controls")
model_choice = st.sidebar.radio("Choose a model to display:", ("DBSCAN", "HDBSCAN"))
# NEW: Mode toggle
interaction_mode = st.sidebar.radio("Choose an interaction mode:", ("Analyze Hotspots", "Live Classifier"))

cluster_col = 'DBSCAN_Cluster' if model_choice == 'DBSCAN' else 'HDBSCAN_Cluster'

# --- Interactive Map ---
chicago_map = folium.Map(location=[41.8781, -87.6298], zoom_start=10)

# Only draw the hotspot boundaries in "Analyze Hotspots" mode
if interaction_mode == "Analyze Hotspots":
    st.info("Interaction Mode: Click on a colored hotspot area to see its details.")
    df_display = df_clean[df_clean[cluster_col] != -1].copy()
    top_clusters = df_display[cluster_col].value_counts().nlargest(50).index
    df_display = df_display[df_display[cluster_col].isin(top_clusters)]
    
    unique_labels = df_display[cluster_col].unique()
    colors = plt.get_cmap('tab20')(np.linspace(0, 1, len(unique_labels)))
    color_dict = {label: f"#{int(r*255):02x}{int(g*255):02x}{int(b*255):02x}" for label, (r, g, b, a) in zip(unique_labels, colors)}
    
    for cluster_id in df_display[cluster_col].unique():
        points = df_display[df_display[cluster_col] == cluster_id][['Latitude', 'Longitude']].values
        if len(points) > 2:
            try:
                hull = ConvexHull(points)
                hull_points = points[hull.vertices]
                folium.Polygon(
                    locations=hull_points,
                    color=color_dict.get(cluster_id, 'gray'),
                    fill=True,
                    fill_color=color_dict.get(cluster_id, 'gray'),
                    fill_opacity=0.5,
                    popup=f"Hotspot ID: {cluster_id}"
                ).add_to(chicago_map)
            except Exception:
                pass
else: # Live Classifier mode
    st.info("Interaction Mode: Click anywhere on the map to classify the location.")


# Display map and capture clicks
map_data = st_folium(chicago_map, width=1000, height=600)

# --- Analysis Sidebar ---
st.sidebar.header("Analysis Results")

if interaction_mode == "Analyze Hotspots":
    if map_data['last_object_clicked_popup']:
        try:
            cluster_id = int(map_data['last_object_clicked_popup'].split(":")[-1].strip())
            st.sidebar.success(f"Displaying details for Hotspot {cluster_id}")
            
            hotspot_df = df_clean[df_clean[cluster_col] == cluster_id]
            
            # --- NEW: More insights ---
            st.sidebar.subheader("Crime Profile:")
            fig_type, ax_type = plt.subplots()
            top_crimes = hotspot_df['Primary Type'].value_counts().head(5)
            sns.barplot(x=top_crimes.values, y=top_crimes.index, ax=ax_type)
            ax_type.set_title("Top 5 Crime Types")
            st.sidebar.pyplot(fig_type)

            fig_day, ax_day = plt.subplots()
            sns.countplot(data=hotspot_df, x='DayOfWeek', order=['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday'], ax=ax_day)
            ax_day.set_title("Crimes by Day of Week")
            plt.xticks(rotation=45)
            st.sidebar.pyplot(fig_day)

        except (ValueError, IndexError):
            st.sidebar.info("Click on a colored hotspot area.")
    else:
        st.sidebar.info("Click on a colored hotspot area to see its details.")

elif interaction_mode == "Live Classifier":
    if map_data['last_clicked']:
        lat, lon = map_data['last_clicked']['lat'], map_data['last_clicked']['lng']
        st.sidebar.write(f"**Selected:** Lat: `{lat:.4f}`, Lon: `{lon:.4f}`")
        
        new_point_scaled = scaler.transform(pd.DataFrame({'Longitude': [lon], 'Latitude': [lat]}))
        
        # DBSCAN Prediction
        neighbors = NearestNeighbors(radius=db_model.eps).fit(df_spatial_scaled)
        _, indices = neighbors.radius_neighbors(new_point_scaled)
        db_cluster_id = db_model.labels_[indices[0][0]] if len(indices[0]) > 0 else -1
        
        # HDBSCAN Prediction
        hdb_cluster_id, strength = hdbscan.approximate_predict(hdb_model, new_point_scaled)
        hdb_cluster_id = hdb_cluster_id[0]
        
        st.sidebar.subheader("Classification Results:")
        st.sidebar.metric(label="DBSCAN Hotspot ID", value=f"{db_cluster_id}" if db_cluster_id != -1 else "Noise")
        st.sidebar.metric(label="HDBSCAN Hotspot ID", value=f"{hdb_cluster_id}" if hdb_cluster_id != -1 else "Noise", delta=f"Confidence: {strength[0]:.0%}")
    else:
        st.sidebar.info("Click on a location on the map to classify it.")