import pandas as pd
import streamlit as st

st.set_page_config(page_title="Bike Sharing Dashboard", layout="wide")
st.title("Bike Sharing Dashboard")

df = pd.read_csv("Bike_sharing.csv")
df["timestamp"] = pd.to_datetime(df["timestamp"])

season_map = {
    0.0: "Spring",
    1.0: "Summer",
    2.0: "Fall",
    3.0: "Winter",
}
df["season_name"] = df["season"].map(season_map).fillna(df["season"].astype(str))

seasons = [s for s in ["Spring", "Summer", "Fall", "Winter"] if s in df["season_name"].unique()]
selected_season = st.multiselect("Select Season", seasons, default=seasons)

filtered = df[df["season_name"].isin(selected_season)]

col1, col2, col3 = st.columns(3)
col1.metric("Total Rides", f"{int(filtered['cnt'].sum()):,}")
col2.metric("Average Rides / Hr", f"{filtered['cnt'].mean():.1f}")
col3.metric("Avg Temp (°C)", f"{filtered['t1'].mean():.1f}")

st.subheader("Rides Over Time")
st.line_chart(filtered.set_index("timestamp")["cnt"])

st.subheader("Data Preview")
friendly_df = filtered.rename(
    columns={
        "timestamp": "Timestamp",
        "cnt": "Rides",
        "t1": "Actual Temp (°C)",
        "t2": "Feels Like Temp (°C)",
        "hum": "Humidity (%)",
        "wind_speed": "Wind Speed (km/h)",
        "weather_code": "Weather Code",
        "is_holiday": "Holiday",
        "is_weekend": "Weekend",
        "season_name": "Season",
    }
)[
    [
        "Timestamp",
        "Season",
        "Rides",
        "Actual Temp (°C)",
        "Feels Like Temp (°C)",
        "Humidity (%)",
        "Wind Speed (km/h)",
        "Weather Code",
        "Holiday",
        "Weekend",
    ]
]
st.dataframe(friendly_df.head(100), use_container_width=True)
