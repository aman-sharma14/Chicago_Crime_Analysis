# pages/2_🔬_Advanced_Analysis.py
import streamlit as st
import pandas as pd
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, association_rules
import matplotlib.pyplot as plt
import seaborn as sns

st.title("Advanced Analysis & Key Findings")

if 'df_clean' not in st.session_state:
    st.warning("Please run the Home page first to load data.")
    st.stop()

df_clean = st.session_state.df_clean
hdb_model = st.session_state.hdb_model

st.header("HDBSCAN: A More Advanced Model")
st.write("HDBSCAN was used for comparison. It is stricter and can find clusters of varying densities, leading to a cleaner separation of core hotspots.")

with st.expander("Methodology: How Parameters Were Chosen"):
    st.write("Different `min_cluster_size` values were tested. A value of 100 was chosen because it produced a reasonable number of clusters (1,225), similar to DBSCAN, allowing for a fair comparison.")
    # You can show the test results table here if you like

st.subheader("HDBSCAN Hotspot Map")
st.image('hdbscan_map.png', caption='HDBSCAN Hotspot Map')



st.header("Model Evaluation Metrics")
st.write("HDBSCAN achieved significantly better scores by filtering out background noise and isolating only the most well-defined core hotspots.")
scores_data = {
    'Metric': ['Silhouette Score', 'Davies-Bouldin Index', 'Calinski-Harabasz Score'],
    'DBSCAN (Sample)': [0.052, 0.478, 117.869],
    'HDBSCAN (Sample)': [0.672, 0.413, 80021.767]
}
st.table(pd.DataFrame(scores_data).set_index('Metric'))

st.header("Key Findings from Association Rules")
st.write("Association Rule Mining uncovered specific patterns within the data. Here are the top rules found:")

# Association Rule Mining Logic
@st.cache_data
def get_association_rules(_df):
    top_clusters = _df[_df['DBSCAN_Cluster'] != -1]['DBSCAN_Cluster'].value_counts().head(20).index
    df_rules = _df[_df['DBSCAN_Cluster'].isin(top_clusters)].copy()
    df_rules['Cluster_Item'] = 'C-' + df_rules['DBSCAN_Cluster'].astype(str)
    transactions = df_rules[['Cluster_Item', 'DayOfWeek', 'Primary Type']].values.tolist()
    te = TransactionEncoder()
    te_ary = te.fit(transactions).transform(transactions)
    df_encoded = pd.DataFrame(te_ary, columns=te.columns_)
    frequent_itemsets = apriori(df_encoded, min_support=0.01, use_colnames=True)
    rules = association_rules(frequent_itemsets, metric="lift", min_threshold=1)
    return rules.sort_values(by='lift', ascending=False)

rules = get_association_rules(df_clean)
# Convert frozenset columns to a readable string format for display
rules_display = rules.copy()
rules_display['antecedents'] = rules_display['antecedents'].apply(lambda x: ', '.join(list(x)))
rules_display['consequents'] = rules_display['consequents'].apply(lambda x: ', '.join(list(x)))

# Display the corrected DataFrame
st.dataframe(rules_display.head(10))