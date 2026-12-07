import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

st.set_page_config(page_title="Bike Sharing Dashboard", layout="wide")
st.title("Bike Sharing Dashboard")
st.caption(
    "Explore hourly bike-sharing demand across seasons, weather conditions, and times of day. "
    "Use the filters on the left to narrow down the data, or open the Predict Rides tab to estimate demand."
)

df = pd.read_csv("Bike_sharing.csv")
df["timestamp"] = pd.to_datetime(df["timestamp"])
df["hour"] = df["timestamp"].dt.hour
df["date"] = df["timestamp"].dt.date

season_map = {
    0.0: "Spring",
    1.0: "Summer",
    2.0: "Fall",
    3.0: "Winter",
}
season_reverse_map = {v: k for k, v in season_map.items()}
df["season_name"] = df["season"].map(season_map).fillna(df["season"].astype(str))

weather_map = {
    1.0: "Clear",
    2.0: "Few Clouds",
    3.0: "Broken Clouds",
    4.0: "Cloudy",
    7.0: "Light Rain",
    10.0: "Rain with Thunderstorm",
    26.0: "Snowfall",
    94.0: "Freezing Fog",
}
df["weather_name"] = df["weather_code"].map(weather_map).fillna(
    df["weather_code"].apply(lambda x: f"Code {int(x)}" if pd.notna(x) else "Unknown")
)
df["holiday_label"] = df["is_holiday"].map({0: "No", 1: "Yes"}).fillna("No")
df["weekend_label"] = df["is_weekend"].map({0: "No", 1: "Yes"}).fillna("No")

# Sidebar filters
st.sidebar.header("Filter Data")
st.sidebar.caption("Selections below update all metrics, charts, and the data table.")

seasons = [s for s in ["Spring", "Summer", "Fall", "Winter"] if s in df["season_name"].unique()]
selected_season = st.sidebar.multiselect("Season", seasons, default=seasons)

day_type = st.sidebar.selectbox(
    "Day Type",
    ["All Days", "Weekday (Non-Holiday)", "Weekend", "Holiday"],
)

min_date, max_date = df["date"].min(), df["date"].max()
selected_dates = st.sidebar.date_input(
    "Date Range",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date,
)

# Apply filters
filtered = df[df["season_name"].isin(selected_season)]

if day_type == "Weekday (Non-Holiday)":
    filtered = filtered[(filtered["is_weekend"] == 0) & (filtered["is_holiday"] == 0)]
elif day_type == "Weekend":
    filtered = filtered[filtered["is_weekend"] == 1]
elif day_type == "Holiday":
    filtered = filtered[filtered["is_holiday"] == 1]

if isinstance(selected_dates, tuple) and len(selected_dates) == 2:
    start_d, end_d = selected_dates
    filtered = filtered[(filtered["date"] >= start_d) & (filtered["date"] <= end_d)]

if filtered.empty:
    st.warning("No records match your current filters. Try selecting more seasons or expanding the date range.")
    st.stop()

tab1, tab2, tab3 = st.tabs(["Overview & Charts", "Data Table", "Predict Rides"])

with tab1:
    col1, col2, col3 = st.columns(3)
    col1.metric("Total Rides", f"{int(filtered['cnt'].sum()):,}", help="Sum of all bike rides in the filtered period.")
    col2.metric("Average Rides / Hr", f"{filtered['cnt'].mean():.1f}", help="Average number of bikes rented per hour.")
    col3.metric("Avg Temp (°C)", f"{filtered['t1'].mean():.1f}", help="Average recorded air temperature in Celsius.")

    st.subheader("Rides Over Time")
    st.caption("Hourly bike ride counts across the selected date range.")
    st.line_chart(filtered.set_index("timestamp")["cnt"])

    c_left, c_right = st.columns(2)
    with c_left:
        st.subheader("Average Rides by Hour of Day")
        st.caption("Peak usage typically appears during morning (8 AM) and evening (5–6 PM) commute hours.")
        hourly_avg = filtered.groupby("hour")["cnt"].mean()
        st.bar_chart(hourly_avg)

    with c_right:
        st.subheader("Average Rides by Season")
        st.caption("Compares average hourly demand across each season.")
        season_order = [s for s in ["Spring", "Summer", "Fall", "Winter"] if s in filtered["season_name"].unique()]
        season_avg = filtered.groupby("season_name")["cnt"].mean().reindex(season_order)
        st.bar_chart(season_avg)

with tab2:
    st.subheader("Data Preview")
    st.caption("Showing the first 100 rows of your filtered dataset with readable labels. Download the full filtered CSV below.")

    friendly_df = filtered.rename(
        columns={
            "timestamp": "Timestamp",
            "cnt": "Rides",
            "t1": "Actual Temp (°C)",
            "t2": "Feels Like Temp (°C)",
            "hum": "Humidity (%)",
            "wind_speed": "Wind Speed (km/h)",
            "weather_name": "Weather",
            "holiday_label": "Holiday",
            "weekend_label": "Weekend",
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
            "Weather",
            "Holiday",
            "Weekend",
        ]
    ]

    st.dataframe(friendly_df.head(100), use_container_width=True)

    csv_data = friendly_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Filtered Data (CSV)",
        data=csv_data,
        file_name="filtered_bike_sharing.csv",
        mime="text/csv",
    )

with tab3:
    st.subheader("Predict Hourly Bike Rides")
    st.caption("Pick a quick preset scenario below or adjust the sliders manually to estimate expected rides for that hour.")

    @st.cache_resource
    def train_model(data: pd.DataFrame):
        features = ["hour", "t1", "t2", "hum", "wind_speed", "weather_code", "is_holiday", "is_weekend", "season"]
        clean = data.dropna(subset=features + ["cnt"])
        X = clean[features]
        y = clean["cnt"]

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
        model.fit(X_train, y_train)

        preds = model.predict(X_test)
        mae = mean_absolute_error(y_test, preds)
        r2 = r2_score(y_test, preds)
        return model, mae, r2

    model, mae, r2 = train_model(df)

    available_weather_codes = sorted(df["weather_code"].dropna().unique().tolist())

    def closest_weather(target_code: float) -> float:
        return target_code if target_code in available_weather_codes else available_weather_codes[0]

    # Preset scenarios for easy testing
    if "preset_season" not in st.session_state:
        st.session_state.preset_season = "Summer"
        st.session_state.preset_hour = 8
        st.session_state.preset_temp = 20.0
        st.session_state.preset_feels = 20.0
        st.session_state.preset_hum = 60.0
        st.session
