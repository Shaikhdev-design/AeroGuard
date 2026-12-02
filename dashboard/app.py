
from pathlib import Path
import json
import urllib.request
import urllib.error

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


# ============================================================
# AEROGUARD
# Predictive Aircraft Engine Health Monitoring
# NASA C-MAPSS FD001 Research Prototype
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "models" / "aeroguard_best_model.joblib"
FEATURE_PATH = ROOT / "models" / "model_features.json"

TEST_DATA_PATH = (
    ROOT / "data" / "processed" / "test_fd001_features.csv"
)

RAW_TEST_DATA_PATH = (
    ROOT / "data" / "processed" / "test_fd001_labeled.csv"
)

PREDICTIONS_PATH = (
    ROOT / "reports" / "official_test_predictions.csv"
)

IMPORTANCE_PATH = (
    ROOT / "reports" / "shap_feature_importance.csv"
)

SHAP_IMAGE_PATH = (
    ROOT / "reports" / "figures" / "shap_summary.png"
)

IMPORTANCE_IMAGE_PATH = (
    ROOT / "reports" / "figures" / "shap_feature_importance.png"
)

RAW_COLUMNS = (
    ["cycle", "setting_1", "setting_2", "setting_3"]
    + [f"sensor_{i}" for i in range(1, 22)]
)

DEFAULT_API_URL = "http://127.0.0.1:8000"


# ------------------------------------------------------------
# PAGE CONFIGURATION
# ------------------------------------------------------------

st.set_page_config(
    page_title="AeroGuard | Engine Intelligence",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ------------------------------------------------------------
# CUSTOM DESIGN
# ------------------------------------------------------------

st.markdown("""
<style>
    .stApp {
        background-color: #0b0d10;
        color: #f3f4f6;
    }

    [data-testid="stSidebar"] {
        background-color: #111419;
        border-right: 1px solid #292d34;
    }

    h1, h2, h3 {
        color: #f8fafc !important;
    }

    p, label, span {
        color: #cbd5e1;
    }

    [data-testid="stMetric"] {
        background: #151a20;
        border: 1px solid #2a3039;
        padding: 18px;
        border-radius: 12px;
    }

    [data-testid="stMetricValue"] {
        color: #ffffff;
    }

    [data-testid="stMetricLabel"] {
        color: #aeb8c5;
    }

    div[data-testid="stVerticalBlockBorderWrapper"] {
        border-color: #2a3039;
        border-radius: 12px;
    }

    .hero {
        background: linear-gradient(120deg, #151a20, #202630);
        border: 1px solid #303844;
        padding: 28px;
        border-radius: 16px;
        margin-bottom: 22px;
    }

    .hero-label {
        color: #94a3b8;
        font-size: 12px;
        letter-spacing: 3px;
        font-weight: 600;
    }

    .hero-title {
        color: #ffffff;
        font-size: 36px;
        font-weight: 750;
        margin-top: 8px;
    }

    .hero-description {
        color: #aab5c4;
        font-size: 14px;
        margin-top: 8px;
    }

    .section-label {
        color: #94a3b8;
        font-size: 11px;
        letter-spacing: 2px;
        font-weight: 700;
        margin-bottom: 8px;
    }

    .status-good {
        color: #a7f3d0;
        background: #123329;
        padding: 7px 12px;
        border-radius: 7px;
        font-weight: 600;
    }

    .status-warning {
        color: #fde68a;
        background: #423414;
        padding: 7px 12px;
        border-radius: 7px;
        font-weight: 600;
    }

    .status-critical {
        color: #fca5a5;
        background: #451b20;
        padding: 7px 12px;
        border-radius: 7px;
        font-weight: 600;
    }

    .small-muted {
        color: #8793a3;
        font-size: 12px;
    }

    hr {
        border-color: #292f38;
    }
</style>
""", unsafe_allow_html=True)


# ------------------------------------------------------------
# LOAD FILES
# ------------------------------------------------------------

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_features():
    with open(FEATURE_PATH, "r") as file:
        return json.load(file)


@st.cache_data
def load_test_data():
    return pd.read_csv(TEST_DATA_PATH)


@st.cache_data
def load_raw_test_data():
    return pd.read_csv(RAW_TEST_DATA_PATH)


@st.cache_data
def load_official_predictions():
    return pd.read_csv(PREDICTIONS_PATH)


@st.cache_data
def load_importance():
    return pd.read_csv(IMPORTANCE_PATH)


def validate_files():

    required = [
        MODEL_PATH,
        FEATURE_PATH,
        TEST_DATA_PATH,
        PREDICTIONS_PATH,
        IMPORTANCE_PATH
    ]

    missing = [
        str(path)
        for path in required
        if not path.exists()
    ]

    if missing:
        st.error("Required project files are missing:")
        for path in missing:
            st.write(f"- {path}")
        st.stop()


validate_files()

model = load_model()
feature_columns = load_features()
test_data = load_test_data()
official_predictions = load_official_predictions()
importance_df = load_importance()


# ------------------------------------------------------------
# DATA PREPARATION
# ------------------------------------------------------------

missing_features = [
    col for col in feature_columns
    if col not in test_data.columns
]

if missing_features:
    st.error(f"Missing model features: {missing_features}")
    st.stop()

test_data = test_data.sort_values(
    ["engine_id", "cycle"]
).copy()

X_test = (
    test_data[feature_columns]
    .replace([np.inf, -np.inf], np.nan)
    .fillna(0)
)

test_data["predicted_rul"] = np.maximum(
    model.predict(X_test),
    0
)


def classify_risk(rul):

    if rul <= 20:
        return "Critical"

    elif rul <= 50:
        return "Warning"

    return "Healthy"


def risk_class(risk):

    return {
        "Healthy": "status-good",
        "Warning": "status-warning",
        "Critical": "status-critical"
    }.get(risk, "status-good")


test_data["risk"] = test_data["predicted_rul"].apply(
    classify_risk
)

latest_observations = (
    test_data.sort_values("cycle")
    .groupby("engine_id")
    .tail(1)
    .sort_values("engine_id")
    .copy()
)

fleet = official_predictions.copy()

fleet["risk"] = fleet["predicted_rul"].apply(
    classify_risk
)

fleet["risk"] = pd.Categorical(
    fleet["risk"],
    categories=["Critical", "Warning", "Healthy"],
    ordered=True
)


# ------------------------------------------------------------
# API HELPER FUNCTIONS
# ------------------------------------------------------------

def call_api(method, endpoint, payload=None):

    api_url = st.session_state.get(
        "api_url",
        DEFAULT_API_URL
    ).rstrip("/")

    url = api_url + endpoint

    data = None
    headers = {}

    if payload is not None:

        data = json.dumps(payload).encode("utf-8")

        headers["Content-Type"] = "application/json"

    request = urllib.request.Request(
        url,
        data=data,
        headers=headers,
        method=method
    )

    try:

        with urllib.request.urlopen(
            request,
            timeout=30
        ) as response:

            return json.loads(
                response.read().decode("utf-8")
            )

    except urllib.error.HTTPError as error:

        error_body = error.read().decode(
            "utf-8",
            errors="replace"
        )

        try:
            error_detail = json.loads(error_body)
        except json.JSONDecodeError:
            error_detail = error_body

        raise RuntimeError(
            f"API returned HTTP {error.code}: {error_detail}"
        )

    except urllib.error.URLError as error:

        raise RuntimeError(
            f"Cannot connect to AeroGuard API: {error.reason}"
        )


def get_engine_readings(raw_data, engine_id):

    engine = (
        raw_data[
            raw_data["engine_id"] == engine_id
        ]
        .sort_values("cycle")
        .copy()
    )

    if engine.empty:
        return pd.DataFrame()

    return engine[RAW_COLUMNS].copy()


def get_monitoring_status(engine_id):

    return call_api(
        "GET",
        f"/monitor/{engine_id}"
    )


def render_monitoring_chart(history):

    history_df = pd.DataFrame(history)

    if history_df.empty:

        st.info("No prediction history is available yet.")

        return

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=history_df["cycle"],
            y=history_df["predicted_rul_cycles"],
            mode="lines+markers",
            name="Predicted RUL",
            line=dict(
                color="#60a5fa",
                width=3
            ),
            marker=dict(size=8)
        )
    )

    fig.add_hline(
        y=20,
        line_dash="dash",
        line_color="#ef4444",
        annotation_text="Critical threshold"
    )

    fig.add_hline(
        y=50,
        line_dash="dash",
        line_color="#f59e0b",
        annotation_text="Warning threshold"
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0b0d10",
        plot_bgcolor="#0b0d10",
        xaxis_title="Operating Cycle",
        yaxis_title="Predicted RUL (cycles)",
        hovermode="x unified"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


# ------------------------------------------------------------
# SIDEBAR
# ------------------------------------------------------------

with st.sidebar:

    st.markdown("## ✈️ AEROGUARD")

    st.caption("ENGINE INTELLIGENCE PLATFORM")

    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Fleet Overview",
            "Engine Monitoring",
            "Live Monitoring",
            "Sensor Analytics",
            "Model Explainability",
            "About AeroGuard"
        ]
    )

    st.divider()

    st.markdown("### MODEL INFORMATION")

    st.write("**Dataset:** NASA C-MAPSS FD001")
    st.write("**Model:** Linear Regression")
    st.write("**Features:** 172")
    st.write("**Test engines:** 100")

    st.divider()

    st.markdown("### API CONNECTION")

    if "api_url" not in st.session_state:
        st.session_state.api_url = DEFAULT_API_URL

    st.text_input(
        "FastAPI URL",
        key="api_url"
    )

    st.caption(
        "Start FastAPI separately before using Live Monitoring."
    )

    st.divider()

    st.caption(
        "Research prototype · Not certified for aviation use"
    )


# ------------------------------------------------------------
# HEADER
# ------------------------------------------------------------

st.markdown("""
<div class="hero">
    <div class="hero-label">PREDICTIVE MAINTENANCE INTELLIGENCE</div>
    <div class="hero-title">AeroGuard</div>
    <div class="hero-description">
        Aircraft engine health monitoring, remaining useful life
        estimation and sensor-driven predictive analytics.
    </div>
</div>
""", unsafe_allow_html=True)


# ============================================================
# PAGE 1: FLEET OVERVIEW
# ============================================================

if page == "Fleet Overview":

    st.markdown("### Fleet Overview")

    st.caption(
        "Retrospective demonstration using the 100 official "
        "NASA FD001 test engines."
    )

    total_engines = len(fleet)

    average_rul = fleet["predicted_rul"].mean()

    critical_count = (
        fleet["risk"] == "Critical"
    ).sum()

    warning_count = (
        fleet["risk"] == "Warning"
    ).sum()

    healthy_count = (
        fleet["risk"] == "Healthy"
    ).sum()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Engines", f"{total_engines:,}")

    col2.metric(
        "Average Predicted RUL",
        f"{average_rul:.1f} cycles"
    )

    col3.metric(
        "Critical Risk",
        critical_count
    )

    col4.metric(
        "Healthy Engines",
        healthy_count
    )

    st.divider()

    left, right = st.columns([1.2, 1])

    with left:

        st.markdown("#### Fleet Health Distribution")

        risk_counts = pd.DataFrame({
            "Risk": ["Critical", "Warning", "Healthy"],
            "Engines": [
                critical_count,
                warning_count,
                healthy_count
            ]
        })

        fig = px.pie(
            risk_counts,
            names="Risk",
            values="Engines",
            hole=0.65,
            color="Risk",
            color_discrete_map={
                "Critical": "#ef4444",
                "Warning": "#f59e0b",
                "Healthy": "#10b981"
            }
        )

        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="#0b0d10",
            plot_bgcolor="#0b0d10",
            margin=dict(t=20, b=20, l=10, r=10),
            legend_title=""
        )

        st.plotly_chart(fig, use_container_width=True)

    with right:

        st.markdown("#### Predicted RUL Distribution")

        fig = px.histogram(
            fleet,
            x="predicted_rul",
            nbins=20,
            color_discrete_sequence=["#94a3b8"]
        )

        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="#0b0d10",
            plot_bgcolor="#0b0d10",
            xaxis_title="Predicted RUL (cycles)",
            yaxis_title="Number of engines",
            margin=dict(t=20, b=20, l=10, r=10)
        )

        st.plotly_chart(fig, use_container_width=True)

    st.divider()

    st.markdown("#### Engine Fleet Register")

    display_fleet = fleet[
        [
            "engine_id",
            "actual_rul",
            "predicted_rul",
            "prediction_error",
            "risk"
        ]
    ].copy()

    display_fleet.columns = [
        "Engine ID",
        "Actual RUL (benchmark)",
        "Predicted RUL",
        "Prediction Error",
        "Risk Category"
    ]

    display_fleet["Predicted RUL"] = (
        display_fleet["Predicted RUL"].round(2)
    )

    display_fleet["Prediction Error"] = (
        display_fleet["Prediction Error"].round(2)
    )

    st.dataframe(
        display_fleet,
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "Actual RUL is shown only for retrospective benchmark "
        "analysis. It would not be available in a live deployment."
    )


# ============================================================
# PAGE 2: HISTORICAL ENGINE MONITORING
# ============================================================

elif page == "Engine Monitoring":

    st.markdown("### Individual Engine Monitoring")

    engine_ids = sorted(
        test_data["engine_id"].unique()
    )

    selected_engine = st.selectbox(
        "Select Engine",
        engine_ids
    )

    engine_df = (
        test_data[
            test_data["engine_id"] == selected_engine
        ]
        .sort_values("cycle")
        .copy()
    )

    latest = engine_df.iloc[-1]

    predicted_rul = float(latest["predicted_rul"])
    risk = latest["risk"]
    latest_cycle = int(latest["cycle"])

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Predicted Remaining Useful Life",
        f"{predicted_rul:.1f} cycles"
    )

    col2.metric(
        "Latest Observed Cycle",
        latest_cycle
    )

    col3.metric(
        "Risk Category",
        risk
    )

    st.markdown(
        f'<span class="{risk_class(risk)}">'
        f'{risk} Risk Classification'
        f'</span>',
        unsafe_allow_html=True
    )

    st.caption(
        "Risk bands are illustrative project thresholds: "
        "Critical ≤20 cycles, Warning 21–50 cycles, "
        "Healthy >50 cycles."
    )

    st.divider()

    st.markdown("#### Predicted RUL Across Observed Cycles")

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=engine_df["cycle"],
            y=engine_df["predicted_rul"],
            mode="lines",
            name="Predicted RUL",
            line=dict(color="#60a5fa", width=2)
        )
    )

    fig.add_hline(
        y=20,
        line_dash="dash",
        line_color="#ef4444",
        annotation_text="Critical threshold"
    )

    fig.add_hline(
        y=50,
        line_dash="dash",
        line_color="#f59e0b",
        annotation_text="Warning threshold"
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0b0d10",
        plot_bgcolor="#0b0d10",
        xaxis_title="Operating Cycle",
        yaxis_title="Predicted RUL (cycles)",
        hovermode="x unified"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.markdown("#### Engine Sensor Trends")

    available_sensors = [
        col for col in engine_df.columns
        if col.startswith("sensor_")
        and "_rolling_" not in col
        and "_diff" not in col
    ]

    selected_sensors = st.multiselect(
        "Choose sensors",
        available_sensors,
        default=[
            sensor for sensor in
            ["sensor_8", "sensor_9", "sensor_12", "sensor_13"]
            if sensor in available_sensors
        ]
    )

    if selected_sensors:

        sensor_long = engine_df.melt(
            id_vars=["cycle"],
            value_vars=selected_sensors,
            var_name="Sensor",
            value_name="Reading"
        )

        fig = px.line(
            sensor_long,
            x="cycle",
            y="Reading",
            color="Sensor",
            markers=False
        )

        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="#0b0d10",
            plot_bgcolor="#0b0d10",
            xaxis_title="Operating Cycle",
            yaxis_title="Sensor Reading",
            hovermode="x unified"
        )

        st.plotly_chart(fig, use_container_width=True)

    else:
        st.info("Select at least one sensor to display its trend.")

    st.markdown("#### Latest Engine Readings")

    latest_sensors = engine_df.iloc[-1][available_sensors]

    st.dataframe(
        latest_sensors.rename("Latest Reading").to_frame(),
        use_container_width=True
    )


# ============================================================
# PAGE 3: LIVE MONITORING
# ============================================================

elif page == "Live Monitoring":

    st.markdown("### Live Engine Monitoring")

    st.caption(
        "Register a NASA test engine, add subsequent sensor readings, "
        "and track updated RUL predictions through the FastAPI service."
    )

    if not RAW_TEST_DATA_PATH.exists():

        st.error(
            "Raw engine dataset not found: "
            "data/processed/test_fd001_labeled.csv"
        )

        st.stop()

    raw_data = load_raw_test_data()

    eligible_engines = []

    for engine_id, group in raw_data.groupby("engine_id"):

        cycles = sorted(group["cycle"].astype(int).tolist())

        if len(cycles) >= 20 and cycles == list(
            range(1, len(cycles) + 1)
        ):
            eligible_engines.append(int(engine_id))

    if not eligible_engines:

        st.error("No eligible engines with 20 consecutive readings.")

        st.stop()

    selected_engine = st.selectbox(
        "Select engine to monitor",
        eligible_engines,
        key="live_engine_select"
    )

    engine_readings = get_engine_readings(
        raw_data,
        selected_engine
    )

    max_available_cycle = len(engine_readings)

    st.info(
        f"Engine {selected_engine} has "
        f"{max_available_cycle} available sensor readings "
        "in the NASA test dataset."
    )

    st.divider()

    st.markdown("#### Engine Registration")

    st.caption(
        "Register this engine using its first 20 consecutive readings. "
        "You can then add one new observed cycle at a time."
    )

    if st.button(
        "Register Engine for Live Monitoring",
        type="primary",
        use_container_width=True
    ):

        initial_readings = (
            engine_readings
            .iloc[:20]
            .copy()
        )

        initial_readings["cycle"] = (
            initial_readings["cycle"].astype(int)
        )

        payload = {
            "engine_id": int(selected_engine),
            "readings": initial_readings.to_dict(
                orient="records"
            )
        }

        try:

            result = call_api(
                "POST",
                "/monitor/start",
                payload
            )

            st.success(
                f"Engine {selected_engine} registered successfully."
            )

            st.json(result)

        except RuntimeError as error:

            st.error(str(error))

    st.divider()

    st.markdown("#### Monitoring Controls")

    try:

        status = get_monitoring_status(selected_engine)

        latest_prediction = status["latest_prediction"]

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Current Predicted RUL",
            f'{latest_prediction["predicted_rul_cycles"]:.2f} cycles'
        )

        col2.metric(
            "Latest Cycle",
            latest_prediction["latest_cycle"]
        )

        col3.metric(
            "Readings Received",
            status["total_readings"]
        )

        col4.metric(
            "Risk Category",
            latest_prediction["risk_category"]
        )

        risk = latest_prediction["risk_category"]

        st.markdown(
            f'<span class="{risk_class(risk)}">'
            f'{risk} Risk Classification'
            f'</span>',
            unsafe_allow_html=True
        )

        st.caption(
            "Risk thresholds are project-defined illustrative categories, "
            "not official aviation maintenance limits."
        )

        st.divider()

        st.markdown("#### Add New Sensor Reading")

        current_cycle = int(
            latest_prediction["latest_cycle"]
        )

        next_cycle = current_cycle + 1

        if next_cycle <= max_available_cycle:

            st.write(
                f"Next available observation: Cycle {next_cycle}"
            )

            if st.button(
                f"Process Cycle {next_cycle}",
                type="primary",
                use_container_width=True
            ):

                next_reading = (
                    engine_readings[
                        engine_readings["cycle"] == next_cycle
                    ]
                )

                if len(next_reading) != 1:

                    st.error(
                        "Could not find exactly one reading "
                        "for the next cycle."
                    )

                else:

                    reading = next_reading.iloc[0].to_dict()

                    reading["cycle"] = int(reading["cycle"])

                    try:

                        update_result = call_api(
                            "POST",
                            f"/monitor/{selected_engine}/update",
                            {"reading": reading}
                        )

                        st.success(
                            f"Engine updated through cycle {next_cycle}."
                        )

                        st.json(update_result)

                    except RuntimeError as error:

                        st.error(str(error))

        else:

            st.info(
                "No additional observed cycles are available "
                "for this engine in the current NASA test dataset."
            )

        st.divider()

        st.markdown("#### Predicted RUL History")

        prediction_history = status.get(
            "prediction_history",
            []
        )

        render_monitoring_chart(prediction_history)

        history_df = pd.DataFrame(prediction_history)

        if not history_df.empty:

            st.markdown("#### Prediction History Register")

            history_display = history_df.rename(
                columns={
                    "cycle": "Cycle",
                    "predicted_rul_cycles": "Predicted RUL",
                    "risk_category": "Risk Category"
                }
            )

            history_display["Predicted RUL"] = (
                history_display["Predicted RUL"].round(2)
            )

            st.dataframe(
                history_display,
                use_container_width=True,
                hide_index=True
            )

        st.divider()

        st.markdown("#### Monitoring Management")

        confirm_reset = st.checkbox(
            f"Confirm reset of Engine {selected_engine} monitoring",
            key=f"confirm_reset_{selected_engine}"
        )

        if st.button(
            "Reset Engine Monitoring",
            disabled=not confirm_reset,
            use_container_width=True
        ):

            try:

                reset_result = call_api(
                    "DELETE",
                    f"/monitor/{selected_engine}/reset"
                )

                st.success(reset_result["message"])

            except RuntimeError as error:

                st.error(str(error))

    except RuntimeError as error:

        st.info(
            "This engine is not currently registered for monitoring, "
            "or the API is unavailable."
        )

        st.caption(str(error))

    st.divider()

    st.warning(
        "This is a research prototype using historical NASA C-MAPSS "
        "test trajectories to simulate incremental observations. "
        "It is not connected to a real aircraft or live aircraft sensors."
    )


# ============================================================
# PAGE 4: SENSOR ANALYTICS
# ============================================================

elif page == "Sensor Analytics":

    st.markdown("### Sensor Analytics")

    st.caption(
        "Explore operating sensor distributions across the "
        "NASA FD001 test trajectories."
    )

    raw_sensors = [
        col for col in test_data.columns
        if col.startswith("sensor_")
        and "_rolling_" not in col
        and "_diff" not in col
    ]

    selected_sensor = st.selectbox(
        "Select Sensor",
        raw_sensors
    )

    col1, col2 = st.columns(2)

    with col1:

        fig = px.histogram(
            test_data,
            x=selected_sensor,
            nbins=40,
            color_discrete_sequence=["#60a5fa"]
        )

        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="#0b0d10",
            plot_bgcolor="#0b0d10",
            title=f"{selected_sensor} Distribution"
        )

        st.plotly_chart(fig, use_container_width=True)

    with col2:

        sensor_stats = test_data[selected_sensor].describe()

        st.markdown("#### Sensor Statistics")

        st.dataframe(
            sensor_stats.rename("Value").to_frame(),
            use_container_width=True
        )

    st.divider()

    st.markdown("#### Sensor Behaviour Across Operating Cycles")

    fig = px.scatter(
        test_data,
        x="cycle",
        y=selected_sensor,
        color="predicted_rul",
        color_continuous_scale="RdYlGn",
        opacity=0.45
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0b0d10",
        plot_bgcolor="#0b0d10",
        xaxis_title="Operating Cycle",
        yaxis_title="Sensor Reading"
    )

    st.plotly_chart(fig, use_container_width=True)


# ============================================================
# PAGE 5: MODEL EXPLAINABILITY
# ============================================================

elif page == "Model Explainability":

    st.markdown("### Model Explainability")

    st.caption(
        "Understanding which features influence AeroGuard's "
        "remaining useful life estimates."
    )

    if IMPORTANCE_IMAGE_PATH.exists():

        st.markdown("#### Global Feature Importance")

        st.image(
            str(IMPORTANCE_IMAGE_PATH),
            use_container_width=True
        )

    st.divider()

    if SHAP_IMAGE_PATH.exists():

        st.markdown("#### SHAP Summary Plot")

        st.image(
            str(SHAP_IMAGE_PATH),
            use_container_width=True
        )

    st.divider()

    st.markdown("#### Top 20 Important Features")

    top_features = importance_df.head(20).copy()

    fig = px.bar(
        top_features.sort_values("mean_absolute_shap"),
        x="mean_absolute_shap",
        y="feature",
        orientation="h",
        color="mean_absolute_shap",
        color_continuous_scale="Blues"
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0b0d10",
        plot_bgcolor="#0b0d10",
        xaxis_title="Mean Absolute SHAP Value",
        yaxis_title="Feature",
        coloraxis_showscale=False
    )

    st.plotly_chart(fig, use_container_width=True)

    st.info(
        "SHAP values describe model contributions, not physical "
        "causation or confirmed component failure."
    )


# ============================================================
# PAGE 6: ABOUT
# ============================================================

elif page == "About AeroGuard":

    st.markdown("### About AeroGuard")

    st.markdown("""
    AeroGuard is a predictive maintenance research prototype
    designed to estimate the Remaining Useful Life (RUL) of
    aircraft turbofan engines using multivariate sensor data.

    **Dataset**

    NASA Commercial Modular Aero-Propulsion System Simulation
    (C-MAPSS), FD001 subset.

    **Machine Learning**

    - Linear Regression
    - Random Forest Regressor
    - XGBoost Regressor
    - SHAP model explainability

    **Feature Engineering**

    - Rolling means over 5, 10 and 20 cycles
    - Rolling standard deviations
    - Sensor cycle-to-cycle differences
    - Engine operating cycle and settings

    **Evaluation**

    - Mean Absolute Error
    - Root Mean Squared Error
    - R-squared
    - NASA asymmetric scoring function

    **Technology Stack**

    Python, Pandas, NumPy, Scikit-learn, XGBoost,
    SHAP, FastAPI, Streamlit and Plotly.

    **Incremental Monitoring**

    - Engine registration
    - Sequential sensor reading ingestion
    - Updated RUL estimation
    - Prediction history tracking
    """)

    st.divider()

    st.warning("""
    Research and educational use only.

    AeroGuard is not an aviation-certified system and must not
    be used to make real aircraft maintenance, flight safety,
    dispatch or airworthiness decisions.
    """)

    st.markdown("**Project:** AeroGuard")

    st.markdown("**Dataset:** NASA C-MAPSS FD001")

    st.markdown(
        "**Purpose:** Predictive maintenance research prototype"
    )
