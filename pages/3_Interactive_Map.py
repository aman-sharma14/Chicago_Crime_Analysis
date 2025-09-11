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

# --- Analysis Section ---
if interaction_mode == "Analyze Hotspots":
    if map_data['last_object_clicked_popup']:
        try:
            cluster_id = int(map_data['last_object_clicked_popup'].split(":")[-1].strip())
            st.success(f"### 🔍 Analysis for Hotspot {cluster_id}")
            
            hotspot_df = df_clean[df_clean[cluster_col] == cluster_id]
            
            # Create two columns for the visualizations
            col1, col2 = st.columns(2)
            
            with col1:
                st.write("#### 🚨 Top 5 Crime Types")
                fig_type, ax_type = plt.subplots(figsize=(8, 4))
                top_crimes = hotspot_df['Primary Type'].value_counts().head(5)
                sns.barplot(x=top_crimes.values, y=top_crimes.index, ax=ax_type, palette="viridis")
                plt.tight_layout()
                st.pyplot(fig_type)

            with col2:
                st.write("#### 📅 Crimes by Day of Week")
                fig_day, ax_day = plt.subplots(figsize=(8, 4))
                sns.countplot(data=hotspot_df, x='DayOfWeek', 
                            order=['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday'], 
                            ax=ax_day, palette="viridis")
                plt.xticks(rotation=45)
                plt.tight_layout()
                st.pyplot(fig_day)

            # Add hourly analysis
            st.write("#### ⏰ Crime Patterns by Hour")
            fig_hour, ax_hour = plt.subplots(figsize=(10, 4))
            try:
                # Convert to datetime if not already
                if not pd.api.types.is_datetime64_any_dtype(hotspot_df['Date']):
                    hotspot_df['Date'] = pd.to_datetime(hotspot_df['Date'], errors='coerce')
                
                hourly_crimes = hotspot_df['Date'].dt.hour.value_counts().sort_index()
                sns.lineplot(x=hourly_crimes.index, y=hourly_crimes.values, marker='o', ax=ax_hour)
                plt.xlabel('Hour of Day')
                plt.ylabel('Number of Crimes')
                plt.xticks(range(0, 24))
                plt.grid(True, linestyle='--', alpha=0.7)
                plt.tight_layout()
                st.pyplot(fig_hour)
            except Exception as e:
                st.error(f"Error generating hourly analysis: {str(e)}")
                st.warning("Could not generate hourly crime patterns. The 'Date' column might be missing or in an unexpected format.")
            
            # Add summary statistics
            st.write("#### 📊 Hotspot Statistics")
            col3, col4, col5, col6 = st.columns(4)
            with col3:
                st.metric("Total Crimes", len(hotspot_df))
            with col4:
                st.metric("Most Common Crime", hotspot_df['Primary Type'].mode()[0])
            with col5:
                st.metric("Most Common Day", hotspot_df['DayOfWeek'].mode()[0])
            with col6:
                peak_hour = hourly_crimes.idxmax() if not hourly_crimes.empty else "N/A"
                if peak_hour != "N/A":
                    st.metric("Peak Hour", f"{peak_hour}:00 - {peak_hour+1}:00")
                else:
                    st.metric("Peak Hour", "N/A")

        except (ValueError, IndexError):
            st.info("Click on a colored hotspot area to see detailed analysis.")
    else:
        st.info("👈 Click on any colored hotspot area to see detailed analysis")

elif interaction_mode == "Live Classifier":
    if map_data['last_clicked']:
        lat, lon = map_data['last_clicked']['lat'], map_data['last_clicked']['lng']
        st.write(f"**Selected:** Lat: `{lat:.4f}`, Lon: `{lon:.4f}`")
        
        new_point_scaled = scaler.transform(pd.DataFrame({'Longitude': [lon], 'Latitude': [lat]}))
        
        # DBSCAN Prediction
        neighbors = NearestNeighbors(radius=db_model.eps).fit(df_spatial_scaled)
        _, indices = neighbors.radius_neighbors(new_point_scaled)
        db_cluster_id = db_model.labels_[indices[0][0]] if len(indices[0]) > 0 else -1
        
        # HDBSCAN Prediction
        hdb_cluster_id, strength = hdbscan.approximate_predict(hdb_model, new_point_scaled)
        hdb_cluster_id = hdb_cluster_id[0]
        
        st.write("### 🔍 Classification Results")
        
        # Create two columns for the metrics
        col1, col2 = st.columns(2)
        
        with col1:
            st.metric(label="DBSCAN Hotspot ID", 
                     value=f"{db_cluster_id}" if db_cluster_id != -1 else "Noise",
                     help="DBSCAN cluster assignment for the selected location")
        
        with col2:
            st.metric(label="HDBSCAN Hotspot ID", 
                     value=f"{hdb_cluster_id}" if hdb_cluster_id != -1 else "Noise", 
                     delta=f"Confidence: {strength[0]:.0%}" if hdb_cluster_id != -1 else None,
                     help="HDBSCAN cluster assignment with prediction confidence")
        
        # Add some context about the results
        st.write("#### ℹ️ About the Classifier")
        st.markdown("""
        - **DBSCAN**: Identifies dense regions of points. Points not in a cluster are marked as "Noise".
        - **HDBSCAN**: A more advanced version that finds clusters of varying densities and provides confidence scores.
        - **Confidence**: Shows how certain the model is about the HDBSCAN cluster assignment.
        """)
    else:
        st.info("👆 Click anywhere on the map to classify the location.")

# Clean up the sidebar by removing the Analysis Results header
if st.sidebar.button("Clear Selection"):
    st.experimental_rerun()