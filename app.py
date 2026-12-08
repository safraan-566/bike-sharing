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

feature_labels = {
    "hour": "Hour of Day",
    "t1": "Actual Temp (°C)",
    "t2": "Feels Like Temp (°C)",
    "hum": "Humidity (%)",
    "wind_speed": "Wind Speed (km/h)",
    "weather_code": "Weather Condition",
    "is_holiday": "Holiday",
    "is_weekend": "Weekend",
    "season": "Season",
}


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


def classify_demand_level(rides: int, data: pd.DataFrame) -> str:
    q33 = data["cnt"].quantile(0.33)
    q67 = data["cnt"].quantile(0.67)
    if rides < q33:
        return "Low Demand"
    if rides < q67:
        return "Moderate Demand"
    return "High Demand"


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
        "Choose a future date and expected weather conditions, then click Predict Rides to estimate hourly and 24-hour demand."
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

        importance_df = pd.DataFrame(
            {
                "Feature": [feature_labels.get(col, col) for col in features],
                "Importance": model.feature_importances_,
            }
        ).sort_values("Importance", ascending=False)

        return model, mae, r2, importance_df

    model, mae, r2, importance_df = train_model(df)

    available_weather_codes = sorted(df["weather_code"].dropna().unique().tolist())

    def closest_weather(target_code: float) -> float:
        return target_code if target_code in available_weather_codes else available_weather_codes[0]

    today = date.today()
    default_future_date = today + timedelta(days=1)

    def apply_default_scenario():
        st.session_state.future_date = default_future_date
        st.session_state.preset_hour = 8
        st.session_state.preset_temp = 20.0
        st.session_state.preset_feels = 20.0
        st.session_state.preset_hum = 60.0
        st.session_state.preset_wind = 12.0
        st.session_state.preset_weather = closest_weather(1.0)
        st.session_state.preset_holiday = 0

    if "future_date" not in st.session_state:
        apply_default_scenario()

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
        st.session_state["prediction_ready"] = True

    if b2.button("Next Weekend Afternoon"):
        days_until_sat = (5 - today.weekday()) % 7
        days_until_sat = 7 if days_until_sat == 0 else days_until_sat
        st.session_state.future_date = today + timedelta(days=days_until_sat)
        st.session_state.preset_hour = 14
        st.session_state.preset_temp = 22.0
        st.session_state.preset_feels = 22.0
        st.session_state.preset_hum = 50.0
        st.session_state.preset_wind = 11.0
        st.session_state.preset_weather = closest_weather(1.0)
        st.session_state.preset_holiday = 0
        st.session_state["prediction_ready"] = True

    if b3.button("Cool Rainy Evening (Next Week)"):
        st.session_state.future_date = today + timedelta(days=7)
        st.session_state.preset_hour = 19
        st.session_state.preset_temp = 11.0
        st.session_state.preset_feels = 9.0
        st.session_state.preset_hum = 85.0
        st.session_state.preset_wind = 20.0
        st.session_state.preset_weather = closest_weather(7.0)
        st.session_state.preset_holiday = 0
        st.session_state["prediction_ready"] = True

    p1, p2, p3 = st.columns(3)
    with p1:
        target_date = st.date_input(
            "Target Future Date",
            value=st.session_state.future_date,
            min_value=today,
        )
        inferred_season = infer_season_from_date(target_date)
        inferred_weekend = infer_weekend_from_date(target_date)
        st.info(
            f"Inferred from date: **{inferred_season}** | "
            f"**{'Weekend' if inferred_weekend == 1 else 'Weekday'}**"
        )
        pred_hour = st.slider("Selected Hour (0-23)", 0, 23, st.session_state.preset_hour)

    with p2:
        pred_temp = st.slider(
            "Expected Actual Temp (°C)",
            float(df["t1"].min()),
            float(df["t1"].max()),
            float(min(max(st.session_state.preset_temp, df["t1"].min()), df["t1"].max())),
        )
        pred_feels = st.slider(
            "Expected Feels Like Temp (°C)",
            float(df["t2"].min()),
            float(df["t2"].max()),
            float(min(max(st.session_state.preset_feels, df["t2"].min()), df["t2"].max())),
        )
        pred_hum = st.slider(
            "Expected Humidity (%)",
            float(df["hum"].min()),
            float(df["hum"].max()),
            float(min(max(st.session_state.preset_hum, df["hum"].min()), df["hum"].max())),
        )

    with p3:
        pred_wind = st.slider(
            "Expected Wind Speed (km/h)",
            float(df["wind_speed"].min()),
            float(df["wind_speed"].max()),
            float(min(max(st.session_state.preset_wind, df["wind_speed"].min()), df["wind_speed"].max())),
        )
        default_weather_idx = (
            available_weather_codes.index(st.session_state.preset_weather)
            if st.session_state.preset_weather in available_weather_codes
            else 0
        )
        pred_weather = st.selectbox(
            "Expected Weather Condition",
            available_weather_codes,
            index=default_weather_idx,
            format_func=lambda code: weather_map.get(code, f"Code {int(code)}"),
        )
        pred_holiday = st.selectbox(
            "Public Holiday?",
            [0, 1],
            index=st.session_state.preset_holiday,
            format_func=lambda x: "Yes" if x == 1 else "No",
        )

    act1, act2, act3 = st.columns(3)
    if act1.button("Predict Rides", type="primary"):
        st.session_state["prediction_ready"] = True

    if act2.button("Reset Scenario"):
        apply_default_scenario()
        st.session_state["prediction_ready"] = True
        st.rerun()

    if st.session_state.get("prediction_ready", True):
        forecast_rows = [
            {
                "hour": h,
                "t1": pred_temp,
                "t2": pred_feels,
                "hum": pred_hum,
                "wind_speed": pred_wind,
                "weather_code": pred_weather,
                "is_holiday": pred_holiday,
                "is_weekend": inferred_weekend,
                "season": season_reverse_map[inferred_season],
            }
            for h in range(24)
        ]
        forecast_X = pd.DataFrame(forecast_rows)
        raw_preds = model.predict(forecast_X)

        forecast_df = pd.DataFrame(
            {
                "Hour": [f"{h:02d}:00" for h in range(24)],
                "Date": [target_date.isoformat()] * 24,
                "Season": [inferred_season] * 24,
                "Weather": [weather_map.get(pred_weather, "Weather")] * 24,
                "Predicted Rides": [max(0, int(round(val))) for val in raw_preds],
            }
        )

        selected_hr_rides = int(forecast_df.loc[pred_hour, "Predicted Rides"])
        peak_forecast_row = forecast_df.loc[forecast_df["Predicted Rides"].idxmax()]
        total_24h_rides = int(forecast_df["Predicted Rides"].sum())
        demand_label = classify_demand_level(selected_hr_rides, df)

        if act3.button("Save Current as Baseline"):
            st.session_state["saved_baseline"] = {
                "label": f"{target_date} ({pred_hour:02d}:00, {weather_map.get(pred_weather, 'Weather')})",
                "hour_rides": selected_hr_rides,
                "total_24h": total_24h_rides,
            }

        st.markdown(
            f"**Scenario Summary:** `{target_date}` ({inferred_season}, {weather_map.get(pred_weather, 'Weather')}) — "
            f"Peak hour expected around **{peak_forecast_row['Hour']}** (~{int(peak_forecast_row['Predicted Rides']):,} rides)"
        )

        res1, res2, res3, res4, res5 = st.columns(5)
        res1.metric(
            f"Rides at {pred_hour:02d}:00",
            f"{selected_hr_rides:,}",
            help="Predicted rides for your selected hour on the target date.",
        )
        res2.metric(
            "Demand Level",
            demand_label,
            help="Compares predicted hourly rides against historical Low (bottom 33%), Moderate (middle 34%), and High (top 33%) tiers.",
        )
        res3.metric(
            "24-Hr Forecast Total",
            f"{total_24h_rides:,}",
            help="Sum of predicted hourly rides across all 24 hours for this scenario.",
        )
        res4.metric(
            "Model Fit (R²)",
            f"{r2:.2f}",
            help="Closer to 1.00 means the model explains more of the variation in hourly bike rides.",
        )
        res5.metric(
            "Typical Error (MAE)",
            f"±{mae:.0f} rides",
            help="Average difference between predicted and actual hourly rides on unseen test data.",
        )

        if "saved_baseline" in st.session_state:
            base = st.session_state["saved_baseline"]
            diff_hr = selected_hr_rides - base["hour_rides"]
            diff_24h = total_24h_rides - base["total_24h"]
            st.success(
                f"**Comparison vs. Saved Baseline ({base['label']}):** "
                f"Selected hour change: **{diff_hr:+,} rides** ({base['hour_rides']:,} → {selected_hr_rides:,})  •  "
                f"24-hr total change: **{diff_24h:+,} rides** ({base['total_24h']:,} → {total_24h_rides:,})"
            )

        st.subheader(f"24-Hour Predicted Rides for {target_date}")
        st.caption("Hourly forecast curve across 00:00 to 23:00 using your selected future date and weather inputs.")
        st.line_chart(forecast_df.set_index("Hour")["Predicted Rides"])

        with st.expander("Top Model Drivers (Feature Importance)"):
            st.caption("Shows how much each input feature contributes to Random Forest split decisions.")
            st.bar_chart(importance_df.set_index("Feature")["Importance"])

        with st.expander("View & Download 24-Hour Forecast Table"):
            st.dataframe(forecast_df, use_container_width=True)
            st.download_button(
                label="Download 24-Hour Forecast (CSV)",
                data=forecast_df.to_csv(index=False).encode("utf-8"),
                file_name=f"forecast_{target_date.isoformat()}.csv",
                mime="text/csv",
            )

st.divider()
st.caption(
    "Note: Historical charts use Bike_sharing.csv; future forecasts are scenario-based estimates generated by a Random Forest model rather than live weather feeds."
)
