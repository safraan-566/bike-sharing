import pandas as pd
import streamlit as st

st.set_page_config(page_title="Bike Sharing Dashboard", layout="wide")
st.title("Bike Sharing Dashboard")

df = pd.read_csv("Bike_sharing.csv")
df["timestamp"] = pd.to_datetime(df["timestamp"])

seasons = sorted(df["season"].dropna().unique().tolist())
selected_season = st.multiselect("Select Season", seasons, default=seasons)

filtered = df[df["season"].isin(selected_season)]

col1, col2, col3 = st.columns(3)
col1.metric("Total Rides", f"{int(filtered['cnt'].sum()):,}")
col2.metric("Average Rides / Hr", f"{filtered['cnt'].mean():.1f}")
col3.metric("Avg Temp (°C)", f"{filtered['t1'].mean():.1f}")

st.subheader("Rides Over Time")
st.line_chart(filtered.set_index("timestamp")["cnt"])

st.subheader("Data Preview")
st.dataframe(filtered.head(100), use_container_width=True)