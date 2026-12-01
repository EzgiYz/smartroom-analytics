from datetime import datetime, timezone

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

from dashboard_data import (
    load_predictions,
    load_batch_metrics,
    load_test_metrics
)


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="SmartRoom Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 100%;
}

[data-testid="stMetric"] {
    background-color: #162033;
    border: 1px solid #273449;
    padding: 18px;
    border-radius: 12px;
}

[data-testid="stMetricValue"] {
    font-size: 28px;
}

[data-testid="stSidebar"] {
    border-right: 1px solid #273449;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# CONSTANTS
# ==========================================

FEATURES = {
    "Temperature": ("Temperature", "°C", "#FB923C"),
    "Humidity": ("Relative Humidity", "%", "#A78BFA"),
    "Light": ("Light Intensity", "lux", "#FACC15"),
    "CO2": ("CO₂ Concentration", "ppm", "#38BDF8"),
    "HumidityRatio": ("Humidity Ratio", "kg/kg", "#34D399")
}


# ==========================================
# CHART CONFIGURATION
# ==========================================

def style_chart(fig, height=320):

    fig.update_layout(
        template="plotly_dark",
        height=height,
        paper_bgcolor="#0B1120",
        plot_bgcolor="#111827",
        margin=dict(l=20, r=20, t=55, b=30),
        font=dict(color="#E2E8F0"),
        legend_title_text="",
        hovermode="x unified"
    )

    fig.update_xaxes(
        gridcolor="#263449"
    )

    fig.update_yaxes(
        gridcolor="#263449"
    )

    return fig


def show_chart(fig, key, height=320):

    st.plotly_chart(
        style_chart(fig, height),
        use_container_width=True,
        key=key,
        config={"displaylogo": False}
    )


# ==========================================
# CLASSIFICATION METRICS
# ==========================================

def calculate_metrics(df):

    y_true = df["Occupancy"]
    y_pred = df["prediction"]

    return {

        "accuracy": accuracy_score(
            y_true, y_pred
        ),

        "precision": precision_score(
            y_true, y_pred,
            zero_division=0
        ),

        "recall": recall_score(
            y_true, y_pred,
            zero_division=0
        ),

        "f1": f1_score(
            y_true, y_pred,
            zero_division=0
        )
    }


# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.title("SmartRoom")

    st.caption(
        "REAL-TIME ANALYTICS PLATFORM"
    )

    st.divider()

    auto_refresh = st.toggle(
        "Auto Refresh",
        value=True
    )

    refresh_interval = st.selectbox(
        "Refresh Interval",
        [2, 5, 10, 30],
        index=1,
        format_func=lambda x: f"{x} seconds"
    )

    history_limit = st.selectbox(
        "Chart History",
        [50, 100, 250, 500, 1000],
        index=1
    )

    if st.button(
        "Refresh Now",
        use_container_width=True
    ):
        st.rerun()

    st.divider()

    st.subheader("Architecture")

    st.markdown("""
    - Python Kafka Producer
    - Apache Kafka
    - Spark Structured Streaming
    - Random Forest MLlib
    - Apache Parquet
    - Streamlit & Plotly
    """)

    st.divider()

    st.caption("SmartRoom Analytics v1.0")

    st.caption(
        "Occupancy Detection Dataset — UCI"
    )


# ==========================================
# HEADER
# ==========================================

st.title("SmartRoom Analytics")

st.caption(
    "Real-Time Room Occupancy Intelligence "
    "and Sensor Monitoring"
)

st.divider()


# ==========================================
# AUTO-REFRESH DASHBOARD
# ==========================================

@st.fragment(
    run_every=refresh_interval if auto_refresh else None
)
def render_dashboard():

    try:

        predictions = load_predictions()

        batches = load_batch_metrics()

        offline_metrics = load_test_metrics()

    except Exception as error:

        st.error(
            f"Data loading error: {error}"
        )

        return

    now = datetime.now(timezone.utc)

    st.caption(
        f"Last refresh: "
        f"{now.strftime('%Y-%m-%d %H:%M:%S')} UTC"
    )

    if predictions.empty:

        st.warning(
            "No committed prediction data available. "
            "Start the Kafka producer and Spark consumer."
        )

        return

    # ======================================
    # RUN SELECTION
    # ======================================

    run_order = (
        predictions.groupby("run_id")["sent_at"]
        .max()
        .sort_values(ascending=False)
        .index
        .tolist()
    )

    selected_run = st.selectbox(
        "Analysis Scope",
        ["All Runs", "Latest Run", *run_order],
        index=1,
        format_func=lambda value: (
            value if value in ["All Runs", "Latest Run"]
            else f"Run: {value[:12]}..."
        )
    )

    if selected_run == "All Runs":

        df = predictions.copy()

    elif selected_run == "Latest Run":

        df = predictions[
            predictions["run_id"] == run_order[0]
        ].copy()

    else:

        df = predictions[
            predictions["run_id"] == selected_run
        ].copy()

    df = df.sort_values(
        ["sent_at", "sequence"]
    ).reset_index(drop=True)

    latest = df.iloc[-1]

    history = df.tail(history_limit)

    metrics = calculate_metrics(df)

    latest_age = (
        pd.Timestamp(now) - latest["processed_at"]
    ).total_seconds()

    global_latest = predictions["processed_at"].max()

    stream_age = max(
        (pd.Timestamp(now) - global_latest).total_seconds(),
        0
    )

    if stream_age <= 15:
        st.success(
            f"● LIVE — Latest prediction {stream_age:.0f}s ago"
        )
    else:
        st.info(
            f"● IDLE — No recent predictions ({stream_age:.0f}s)"
        )

    st.caption(
        f"Room: {latest['room_id']} | "
        f"Latest selected event: "
        f"{max(latest_age, 0):.0f} seconds ago | "
        f"Historical sensor replay"
    )

    # ======================================
    # DASHBOARD TABS
    # ======================================

    (
        overview,
        sensors,
        model_tab,
        streaming,
        events
    ) = st.tabs([

        "Overview",
        "Sensor Analytics",
        "Model Performance",
        "Streaming Performance",
        "Event Explorer"

    ])


    # ======================================
    # TAB 1 - OVERVIEW
    # ======================================

    with overview:

        st.subheader("Occupancy Overview")

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Current Room Status",
            latest["room_status"]
        )

        c2.metric(
            "Occupancy Probability",
            f"{latest['occupied_probability']:.2%}"
        )

        c3.metric(
            "Selected Events",
            f"{len(df):,}"
        )

        c4.metric(
            "Average Latency",
            f"{df['latency_ms'].mean() / 1000:.2f} s"
        )

        st.progress(
            float(latest["occupied_probability"])
        )

        st.subheader("Current Sensor Readings")

        columns = st.columns(5)

        for column, (feature, details) in zip(
            columns, FEATURES.items()
        ):

            name, unit, color = details

            value = latest[feature]

            formatted = (
                f"{value:.5f}"
                if feature == "HumidityRatio"
                else f"{value:.2f}"
            )

            column.metric(
                name,
                f"{formatted} {unit}"
            )

        st.subheader("Occupancy Prediction Timeline")

        fig = go.Figure()

        fig.add_trace(go.Scatter(
            x=history["sent_at"],
            y=history["Occupancy"],
            name="Actual",
            mode="lines",
            line=dict(
                color="#94A3B8",
                width=3,
                dash="dot",
                shape="hv"
            )
        ))

        fig.add_trace(go.Scatter(
            x=history["sent_at"],
            y=history["prediction"],
            name="Predicted",
            mode="lines+markers",
            line=dict(
                color="#38BDF8",
                shape="hv"
            ),
            marker=dict(size=5)
        ))

        fig.update_yaxes(
            tickvals=[0, 1],
            ticktext=["Empty", "Occupied"],
            range=[-0.15, 1.15]
        )

        fig.update_xaxes(
            title="Replay Time (UTC)"
        )

        show_chart(
            fig, "occupancy_timeline"
        )

        left, right = st.columns(2)

        with left:

            counts = (
                df["room_status"]
                .value_counts()
                .rename_axis("Status")
                .reset_index(name="Events")
            )

            fig = px.pie(
                counts,
                names="Status",
                values="Events",
                hole=0.65,
                title="Predicted Occupancy Distribution",
                color="Status",
                color_discrete_map={
                    "Occupied": "#38BDF8",
                    "Empty": "#34D399"
                }
            )

            show_chart(
                fig, "occupancy_distribution"
            )

        with right:

            fig = px.line(
                history,
                x="sent_at",
                y="occupied_probability",
                title="Occupancy Probability",
                markers=True
            )

            fig.update_traces(
                line_color="#A78BFA"
            )

            fig.update_yaxes(
                range=[0, 1.05],
                tickformat=".0%"
            )

            show_chart(
                fig, "occupancy_probability"
            )


    # ======================================
    # TAB 2 - SENSOR ANALYTICS
    # ======================================

    with sensors:

        st.subheader("Sensor Time-Series Analysis")

        st.caption(
            "Sensor readings from the selected replay runs."
        )

        sensor_columns = st.columns(2)

        for index, (feature, details) in enumerate(
            FEATURES.items()
        ):

            name, unit, color = details

            with sensor_columns[index % 2]:

                fig = px.line(
                    history,
                    x="sent_at",
                    y=feature,
                    title=name,
                    markers=True
                )

                fig.update_traces(
                    line_color=color,
                    marker_size=4
                )

                fig.update_yaxes(
                    title=unit
                )

                fig.update_xaxes(
                    title="Replay Time"
                )

                show_chart(
                    fig,
                    f"sensor_{feature}",
                    290
                )

        st.subheader("Descriptive Statistics")

        statistics = (
            df[list(FEATURES)]
            .describe()
            .transpose()
        )

        st.dataframe(
            statistics.round(5),
            use_container_width=True
        )

        st.subheader("Sensor Correlation Matrix")

        correlation = df[
            list(FEATURES) + ["Occupancy"]
        ].corr()

        fig = px.imshow(
            correlation,
            text_auto=".2f",
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1,
            aspect="auto"
        )

        show_chart(
            fig, "sensor_correlation", 430
        )


    # ======================================
    # TAB 3 - MODEL PERFORMANCE
    # ======================================

    with model_tab:

        st.subheader("Streaming Classification Metrics")

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Accuracy",
            f"{metrics['accuracy']:.2%}"
        )

        c2.metric(
            "Precision",
            f"{metrics['precision']:.2%}"
        )

        c3.metric(
            "Recall",
            f"{metrics['recall']:.2%}"
        )

        c4.metric(
            "F1 Score",
            f"{metrics['f1']:.2%}"
        )

        if df["Occupancy"].nunique() < 2:

            st.warning(
                "The selected data contains only one "
                "actual class. These metrics do not "
                "represent general model performance."
            )

        left, right = st.columns(2)

        with left:

            cm = confusion_matrix(
                df["Occupancy"],
                df["prediction"],
                labels=[0, 1]
            )

            fig = px.imshow(
                cm,
                x=["Empty", "Occupied"],
                y=["Empty", "Occupied"],
                text_auto=True,
                color_continuous_scale="Blues",
                title="Streaming Confusion Matrix"
            )

            fig.update_xaxes(
                title="Predicted Label"
            )

            fig.update_yaxes(
                title="Actual Label"
            )

            show_chart(
                fig,
                "stream_confusion_matrix",
                350
            )

        with right:

            metric_frame = pd.DataFrame({
                "Metric": [
                    "Accuracy",
                    "Precision",
                    "Recall",
                    "F1 Score"
                ],
                "Score": [
                    metrics["accuracy"],
                    metrics["precision"],
                    metrics["recall"],
                    metrics["f1"]
                ]
            })

            fig = px.bar(
                metric_frame,
                x="Metric",
                y="Score",
                title="Streaming Model Scores",
                text_auto=".1%"
            )

            fig.update_traces(
                marker_color="#38BDF8"
            )

            fig.update_yaxes(
                range=[0, 1.15],
                tickformat=".0%"
            )

            show_chart(
                fig, "model_scores", 350
            )

        st.divider()

        st.subheader(
            "Independent Offline Test Results"
        )

        st.caption(
            "Results from the independent test dataset. "
            "These are separate from streaming metrics."
        )

        if offline_metrics:

            offline = offline_metrics.get(
                "test_metrics", {}
            )

            st.caption(
                f"Selected model: Random Forest | "
                f"Independent samples: "
                f"{offline['records']:,}"
            )

            columns = st.columns(5)

            offline_scores = {
                "Accuracy": offline["accuracy"],
                "Precision": offline["precision"],
                "Recall": offline["recall"],
                "F1 Score": offline["f1"],
                "ROC-AUC": offline["roc_auc"]
            }

            for column, (name, score) in zip(
                columns,
                offline_scores.items()
            ):
                column.metric(
                    name,
                    f"{score:.2%}"
                )

            left, right = st.columns(2)

            with left:

                matrix = offline["confusion_matrix"]

                fig = px.imshow(
                    [
                        [matrix["TN"], matrix["FP"]],
                        [matrix["FN"], matrix["TP"]]
                    ],
                    x=["Empty", "Occupied"],
                    y=["Empty", "Occupied"],
                    text_auto=True,
                    color_continuous_scale="Blues",
                    title="Independent Test Confusion Matrix"
                )

                fig.update_xaxes(
                    title="Predicted Label"
                )

                fig.update_yaxes(
                    title="Actual Label"
                )

                show_chart(
                    fig,
                    "offline_confusion_matrix",
                    350
                )

            with right:

                comparison = pd.DataFrame({
                    "Model": [
                        "Majority Baseline",
                        "Random Forest"
                    ],
                    "Accuracy": [
                        offline["baseline_accuracy"],
                        offline["accuracy"]
                    ]
                })

                fig = px.bar(
                    comparison,
                    x="Model",
                    y="Accuracy",
                    title="Model vs Baseline",
                    text_auto=".2%"
                )

                fig.update_traces(
                    marker_color=[
                        "#64748B",
                        "#38BDF8"
                    ]
                )

                fig.update_yaxes(
                    range=[0, 1.1],
                    tickformat=".0%"
                )

                show_chart(
                    fig,
                    "offline_baseline",
                    350
                )

            with st.expander("Detailed Test Results"):
                st.json(offline_metrics)

        else:

            st.info(
                "Offline metrics are unavailable."
            )


    # ======================================
    # TAB 4 - STREAMING PERFORMANCE
    # ======================================

    with streaming:

        st.subheader("Streaming System Performance")

        st.caption(
            "System-wide metrics across all producer runs."
        )

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Total Processed Events",
            f"{len(predictions):,}"
        )

        c2.metric(
            "Completed Data Batches",
            predictions["batch_id"].nunique()
        )

        c3.metric(
            "Average Event Latency",
            f"{predictions['latency_ms'].mean() / 1000:.2f} s"
        )

        c4.metric(
            "Duplicate Events",
            int(
                predictions["event_id"]
                .duplicated()
                .sum()
            )
        )

        st.subheader("Event Latency")

        latency_history = predictions.tail(
            history_limit
        ).copy()

        latency_history["Run"] = (
            latency_history["run_id"].str[:8]
        )

        fig = px.line(
            latency_history,
            x="sent_at",
            y="latency_ms",
            color="Run",
            title="Replay-to-Processing Latency by Run",
            markers=True
        )

        fig.update_yaxes(
            title="Milliseconds"
        )

        show_chart(
            fig, "event_latency"
        )

        if not batches.empty:

            left, right = st.columns(2)

            with left:

                fig = px.bar(
                    batches,
                    x="batch_id",
                    y="predictions",
                    title="Predictions per Micro-batch",
                    text_auto=True
                )

                fig.update_traces(
                    marker_color="#38BDF8"
                )

                show_chart(
                    fig, "batch_predictions"
                )

            with right:

                fig = px.line(
                    batches,
                    x="batch_id",
                    y="processing_seconds",
                    title="Batch Processing Duration",
                    markers=True
                )

                fig.update_traces(
                    line_color="#34D399"
                )

                fig.update_yaxes(
                    title="Seconds"
                )

                show_chart(
                    fig, "batch_duration"
                )

            left, right = st.columns(2)

            with left:

                fig = px.bar(
                    batches,
                    x="batch_id",
                    y="processing_throughput",
                    title="Processing Throughput"
                )

                fig.update_traces(
                    marker_color="#A78BFA"
                )

                fig.update_yaxes(
                    title="Events / second"
                )

                show_chart(
                    fig, "batch_throughput"
                )

            with right:

                fig = px.line(
                    batches,
                    x="batch_id",
                    y="avg_latency_ms",
                    title="Average Batch Latency",
                    markers=True
                )

                fig.update_traces(
                    line_color="#FACC15"
                )

                fig.update_yaxes(
                    title="Milliseconds"
                )

                show_chart(
                    fig, "batch_latency"
                )

            st.subheader("Micro-batch Logs")

            st.dataframe(
                batches.sort_values(
                    "batch_id",
                    ascending=False
                ),
                use_container_width=True,
                hide_index=True
            )


    # ======================================
    # TAB 5 - EVENT EXPLORER
    # ======================================

    with events:

        st.subheader("Kafka Event Explorer")

        event_filter = st.selectbox(
            "Filter Predictions",
            ["All Events", "Occupied", "Empty",
             "Incorrect Predictions"]
        )

        event_df = df.copy()

        if event_filter == "Occupied":

            event_df = event_df[
                event_df["prediction"] == 1
            ]

        elif event_filter == "Empty":

            event_df = event_df[
                event_df["prediction"] == 0
            ]

        elif event_filter == "Incorrect Predictions":

            event_df = event_df[
                ~event_df["correct"]
            ]

        st.caption(
            f"Matching events: {len(event_df):,}"
        )

        event_columns = [
            "sequence",
            "event_time",
            "Temperature",
            "Humidity",
            "Light",
            "CO2",
            "HumidityRatio",
            "Occupancy",
            "prediction",
            "occupied_probability",
            "room_status",
            "correct",
            "latency_ms",
            "batch_id",
            "kafka_partition",
            "kafka_offset",
            "event_id",
            "run_id"
        ]

        st.dataframe(
            event_df.sort_values(
                "sent_at",
                ascending=False
            )[event_columns],
            use_container_width=True,
            hide_index=True,
            height=450
        )

        st.download_button(
            label="Download Selected Events as CSV",
            data=event_df.to_csv(index=False),
            file_name="smartroom_events.csv",
            mime="text/csv"
        )


# ==========================================
# RENDER APPLICATION
# ==========================================

render_dashboard()
