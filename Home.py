# 🏠_Home.py
import streamlit as st
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import DBSCAN
import hdbscan

# --- Page Configuration ---
st.set_page_config(page_title="Chicago Crime Analysis", layout="wide")

# --- Caching Functions to run models only once ---
@st.cache_resource
def load_and_prep_data():
    df = pd.read_csv('chicago_crime_clean.csv')
    scaler = StandardScaler().fit(df[['Longitude', 'Latitude']])
    df_spatial_scaled = scaler.transform(df[['Longitude', 'Latitude']])
    return df, df_spatial_scaled, scaler

@st.cache_resource
def run_models(_df_spatial_scaled):
    db_model = DBSCAN(eps=0.015, min_samples=4).fit(_df_spatial_scaled)
    hdb_model = hdbscan.HDBSCAN(min_cluster_size=100, prediction_data=True).fit(_df_spatial_scaled)
    return db_model, hdb_model

# Load data and run models
df_clean, df_spatial_scaled, scaler = load_and_prep_data()
db_model, hdb_model = run_models(df_spatial_scaled)

# Store results in Streamlit's session state to share across pages
st.session_state.df_clean = df_clean
st.session_state.df_spatial_scaled = df_spatial_scaled
st.session_state.scaler = scaler
st.session_state.db_model = db_model
st.session_state.hdb_model = hdb_model
st.session_state.df_clean['DBSCAN_Cluster'] = db_model.labels_
st.session_state.df_clean['HDBSCAN_Cluster'] = hdb_model.labels_

# --- App Content ---
st.title("Crime Pattern Detection and Analysis in Chicago")
st.sidebar.success("Select a page above to explore the analysis.")

st.header("Project Objective")
st.write("""
To identify geographic crime hotspots and uncover underlying behavioral patterns in urban areas using DBSCAN, HDBSCAN, and Association Rule Mining.
This dashboard presents the methodology, findings, and an interactive tool to classify new crime locations.
""")

with st.expander("1. Data Preparation (ETL)"):
    st.write("""
    - **Dataset:** Chicago Crime Data (2023-2025).
    - **Cleaning:** Handled missing values, converted data types.
    - **Feature Engineering:** Extracted 'Hour' and 'DayOfWeek' from the date to enable temporal analysis.
    """)

with st.expander("2. Data Modeling"):
    st.write("""
    - **Feature Selection:** Focused on geographic coordinates ('Longitude', 'Latitude') for clustering to identify spatial hotspots.
    - **Scaling:** Used `StandardScaler` to normalize the coordinates, ensuring the distance metric works correctly.
    """)