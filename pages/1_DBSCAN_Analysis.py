# pages/1_🔎_DBSCAN_Analysis.py
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

st.title("DBSCAN Hotspot Analysis")

# Retrieve the data from session state
if 'df_clean' not in st.session_state:
    st.warning("Please run the Home page first to load data.")
    st.stop()

df_clean = st.session_state.df_clean

with st.expander("Methodology: How Parameters Were Chosen"):
    st.write("The optimal `eps` parameter was chosen using a k-distance graph. The 'elbow' in the plot points to the best value for identifying clusters.")
    st.image('k_distance_graph.png', caption='K-Distance Graph showing the elbow at eps=0.015')

st.header("Chicago Crime Hotspot Map (DBSCAN)")

st.write(f"The model identified **{df_clean['DBSCAN_Cluster'].nunique() - 1}** distinct crime hotspots.")
st.image('dbscan_map.png', caption='DBSCAN Hotspot Map of Chicago')

st.header("Behavioral Patterns: Interactive Hotspot Analyzer")
top_hotspots = df_clean[df_clean['DBSCAN_Cluster'] != -1]['DBSCAN_Cluster'].value_counts().head(20).index
selected_cluster = st.selectbox('Select a DBSCAN Hotspot to Analyze:', top_hotspots)

if selected_cluster is not None:
    hotspot_df = df_clean[df_clean['DBSCAN_Cluster'] == selected_cluster]
    
    # Create columns for better layout
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader(f"🔍 Top Crime Types")
        fig_bar, ax_bar = plt.subplots(figsize=(8, 4))
        top_crimes = hotspot_df['Primary Type'].value_counts().head(5)
        sns.barplot(x=top_crimes.values, y=top_crimes.index, ax=ax_bar, palette="viridis")
        plt.tight_layout()
        st.pyplot(fig_bar)
    
    with col2:
        st.subheader(f"📅 Crimes by Day of Week")
        fig_day, ax_day = plt.subplots(figsize=(8, 4))
        day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
        sns.countplot(data=hotspot_df, x='DayOfWeek', order=day_order, ax=ax_day, palette="viridis")
        plt.xticks(rotation=45)
        plt.tight_layout()
        st.pyplot(fig_day)
    
    # Add hourly analysis
    st.subheader("⏰ Crime Patterns by Hour")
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
    st.subheader("📊 Hotspot Statistics")
    col3, col4, col5 = st.columns(3)
    with col3:
        st.metric("Total Crimes", len(hotspot_df))
    with col4:
        st.metric("Most Common Crime", hotspot_df['Primary Type'].mode()[0])
    with col5:
        peak_hour = hourly_crimes.idxmax() if not hourly_crimes.empty else "N/A"
        if peak_hour != "N/A":
            st.metric("Peak Hour", f"{peak_hour}:00 - {peak_hour+1}:00")
        else:
            st.metric("Peak Hour", "N/A")