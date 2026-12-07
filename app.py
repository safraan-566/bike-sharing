import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

st.set_page_config(page_title="Bike Sharing Dashboard", layout="wide")
st.title("Bike Sharing Dashboard")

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

# Sidebar filters
st.sidebar.header("Filters")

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
    st.warning("No records match the selected filters. Try widening your filter selection.")
    st.stop()

tab1, tab2, tab3 = st.tabs(["Overview & Charts", "Data Table", "Predict Rides"])

with tab1:
    col1, col2, col3 = st.columns(3)
    col1.metric("Total Rides", f"{int(filtered['cnt'].sum()):,}")
    col2.metric("Average Rides / Hr", f"{filtered['cnt'].mean():.1f}")
    col3.metric("Avg Temp (°C)", f"{filtered['t1'].mean():.1f}")

    st.subheader("Rides Over Time")
    st.line_chart(filtered.set_index("timestamp")["cnt"])

    c_left, c_right = st.columns(2)
    with c_left:
        st.subheader("Average Rides by Hour of Day")
        hourly_avg = filtered.groupby("hour")["cnt"].mean()
        st.bar_chart(hourly_avg)

    with c_right:
        st.subheader("Average Rides by Season")
        season_order = [s for s in ["Spring", "Summer", "Fall", "Winter"] if s in filtered["season_name"].unique()]
        season_avg = filtered.groupby("season_name")["cnt"].mean().reindex(season_order)
        st.bar_chart(season_avg)

with tab2:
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

    csv_data = friendly_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Filtered Data (CSV)",
        data=csv_data,
        file_name="filtered_bike_sharing.csv",
        mime="text/csv",
    )

with tab3:
    st.subheader("Predict Hourly Bike Rides")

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

    p1, p2, p3 = st.columns(3)
    with p1:
        pred_season_name = st.selectbox("Season", ["Spring", "Summer", "Fall", "Winter"])
        pred_hour = st.slider("Hour of Day (0-23)", 0, 23, 8)
        pred_temp = st.slider("Actual Temp (°C)", float(df["t1"].min()), float(df["t1"].max()), 15.0)
    with p2:
        pred_feels = st.slider("Feels Like Temp (°C)", float(df["t2"].min()), float(df["t2"].max()), 15.0)
        pred_hum = st.slider("Humidity (%)", float(df["hum"].min()), float(df["hum"].max()), 65.0)
        pred_wind = st.slider("Wind Speed (km/h)", float(df["wind_speed"].min()), float(df["wind_speed"].max()), 12.0)
    with p3:
        pred_weather = st.selectbox("Weather Code", sorted(df["weather_code"].dropna().unique().tolist()))
        pred_weekend = st.selectbox("Weekend?", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
        pred_holiday = st.selectbox("Holiday?", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")

    input_row = pd.DataFrame(
        [
            {
                "hour": pred_hour,
                "t1": pred_temp,
                "t2": pred_feels,
                "hum": pred_hum,
                "wind_speed": pred_wind,
                "weather_code": pred_weather,
                "is_holiday": pred_holiday,
                "is_weekend": pred_weekend,
                "season": season_reverse_map[pred_season_name],
            }
        ]
    )

    predicted_rides = max(0, int(round(model.predict(input_row)[0])))
    st.metric("Predicted Rides in That Hour", f"{predicted_rides:,}")
    st.caption(f"Model accuracy on test data — R²: {r2:.2f} | Average error (MAE): ~{mae:.0f} rides/hr")
