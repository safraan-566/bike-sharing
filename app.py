from datetime import date, timedelta
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

st.set_page_config(page_title="Bike Sharing Dashboard", layout="wide")
st.title("Bike Sharing Dashboard")
st.caption(
    "Interactive exploration of historical hourly bike-sharing demand and scenario-based 24-hour ride forecasting."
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


def infer_season_from_date(d: date) -> str:
    if d.month in (3, 4, 5):
        return "Spring"
    if d.month in (6, 7, 8):
        return "Summer"
    if d.month in (9, 10, 11):
        return "Fall"
    return "Winter"


def infer_weekend_from_date(d: date) -> int:
    return 1 if d.weekday() >= 5 else 0


# Sidebar filters
st.sidebar.header("Filter Data")
st.sidebar.caption("Selections below update all metrics, charts, and the data table.")

seasons = [s for s in ["Spring", "Summer", "Fall", "Winter"] if s in df["season_name"].unique()]
min_date, max_date = df["date"].min(), df["date"].max()

if st.sidebar.button("Reset Filters"):
    st.session_state["filter_seasons"] = seasons
    st.session_state["filter_day_type"] = "All Days"
    st.session_state["filter_dates"] = (min_date, max_date)

if "filter_seasons" not in st.session_state:
    st.session_state["filter_seasons"] = seasons
if "filter_day_type" not in st.session_state:
    st.session_state["filter_day_type"] = "All Days"
if "filter_dates" not in st.session_state:
    st.session_state["filter_dates"] = (min_date, max_date)

selected_season = st.sidebar.multiselect("Season", seasons, key="filter_seasons")
day_type = st.sidebar.selectbox(
    "Day Type",
    ["All Days", "Weekday (Non-Holiday)", "Weekend", "Holiday"],
    key="filter_day_type",
)
selected_dates = st.sidebar.date_input(
    "Date Range",
    min_value=min_date,
    max_value=max_date,
    key="filter_dates",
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
    st.warning("No records match your current filters. Click 'Reset Filters' or widen your selection.")
    st.stop()

active_seasons_text = ", ".join(selected_season) if selected_season else "None"
if isinstance(selected_dates, tuple) and len(selected_dates) == 2:
    active_range_text = f"{selected_dates[0]} to {selected_dates[1]}"
else:
    active_range_text = f"{min_date} to {max_date}"

st.info(
    f"**Active View:** Seasons: *{active_seasons_text}*  •  "
    f"Day Type: *{day_type}*  •  "
    f"Date Range: *{active_range_text}*  •  "
    f"Records: *{len(filtered):,}*"
)

tab1, tab2, tab3 = st.tabs(["Overview & Charts", "Data Table", "Future Scenario Predictor"])

with tab1:
    peak_hr = int(filtered.groupby("hour")["cnt"].mean().idxmax())

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Rides", f"{int(filtered['cnt'].sum()):,}", help="Sum of all bike rides in the filtered period.")
    col2.metric("Average Rides / Hr", f"{filtered['cnt'].mean():.1f}", help="Average number of bikes rented per hour.")
    col3.metric("Avg Temp (°C)", f"{filtered['t1'].mean():.1f}", help="Average recorded air temperature in Celsius.")
    col4.metric("Peak Hour", f"{peak_hr:02d}:00", help="Hour of day with the highest average ride count.")

    st.subheader("Rides Over Time")
    st.caption(
        f"Historical hourly ride counts from {filtered['date'].min()} to {filtered['date'].max()} "
        "(from the historical CSV dataset)."
    )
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

    st.subheader("Average Rides by Temperature (°C)")
    st.caption("Groups actual temperature into 2°C bands to show how warmer weather affects hourly demand.")
    temp_band = (filtered["t1"] // 2) * 2
    temp_rides = filtered.groupby(temp_band)["cnt"].mean().sort_index()
    temp_rides.index = [f"{int(t)}°C" for t in temp_rides.index]
    st.bar_chart(temp_rides)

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
    st.subheader("Future Scenario Ride Predictor")
    st.caption(
        "Choose a future date and expected weather conditions to estimate both a single hour and a full 24-hour forecast."
    )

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

    today = date.today()
    default_future_date = today + timedelta(days=1)

    if "future_date" not in st.session_state:
        st.session_state.future_date = default_future_date
        st.session_state.preset_hour = 8
        st.session_state.preset_temp = 20.0
        st.session_state.preset_feels = 20.0
        st.session_state.preset_hum = 60.0
        st.session_state.preset_wind = 12.0
        st.session_state.preset_weather = closest_weather(1.0)
        st.session_state.preset_holiday = 0

    b1, b2, b3 = st.columns(3)
    if b1.button("Tomorrow Morning Commute"):
        st.session_state.future_date = today + timedelta(days=1)
        st.session_state.preset_hour = 8
        st.session_state.preset_temp = 21.0
        st.session_state.preset_feels = 21.0
        st.session_state.preset_hum = 55.0
        st.session_state.preset_wind = 10.0
        st.session_state.preset_weather = closest_weather(1.0)
        st.session_state.preset_holiday = 0

    if b2.button("Next Weekend Afternoon"):
        days_until_sat = (5 - today.weekday()) % 7
        days_until_sat = 7 if days_until_sat == 0 else days_until_
