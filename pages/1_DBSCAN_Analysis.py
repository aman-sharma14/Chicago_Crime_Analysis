# pages/1_🔎_DBSCAN_Analysis.py
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

st.title("DBSCAN Hotspot Analysis")

# Retrieve the data from session state
if 'df_clean' not in st.session_state:
    st.warning("Please run the Home page first to load data.")
    st.stop()

df_clean = st.session_state.df_clean

with st.expander("Methodology: How Parameters Were Chosen"):
    st.write("The optimal `eps` parameter was chosen using a k-distance graph. The 'elbow' in the plot points to the best value for identifying clusters.")
    # Make sure you have this image saved in your project folder
    st.image('k_distance_graph.png', caption='K-Distance Graph showing the elbow at eps=0.015')

st.header("Chicago Crime Hotspot Map (DBSCAN)")

st.header("Chicago Crime Hotspot Map (DBSCAN)")
st.write(f"The model identified **{df_clean['DBSCAN_Cluster'].nunique() - 1}** distinct crime hotspots.")
fig, ax = plt.subplots(figsize=(10, 10))
sns.scatterplot(
    data=df_clean[df_clean['DBSCAN_Cluster'] != -1],
    x='Longitude',
    y='Latitude',
    hue='DBSCAN_Cluster',
    palette='tab20', s=5, legend=None, ax=ax
)
st.pyplot(fig)

st.header("Behavioral Patterns: Interactive Hotspot Analyzer")
top_hotspots = df_clean[df_clean['DBSCAN_Cluster'] != -1]['DBSCAN_Cluster'].value_counts().head(20).index
selected_cluster = st.selectbox('Select a DBSCAN Hotspot to Analyze:', top_hotspots)

if selected_cluster is not None:
    hotspot_df = df_clean[df_clean['DBSCAN_Cluster'] == selected_cluster]
    st.subheader(f"Top Crime Types in Hotspot {selected_cluster}")
    fig_bar, ax_bar = plt.subplots()
    top_crimes = hotspot_df['Primary Type'].value_counts().head(5)
    sns.barplot(x=top_crimes.values, y=top_crimes.index, ax=ax_bar)
    st.pyplot(fig_bar)