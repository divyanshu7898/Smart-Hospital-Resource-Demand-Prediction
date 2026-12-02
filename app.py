
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

from src.agent import ask_agent

# --------------------------------------------------
# 1. PROJECT CONFIGURATION
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent
DATA_PATH = PROJECT_DIR / "data" / "hospital_data.csv"
MODEL_PATH = PROJECT_DIR / "models" / "bed_demand_model.joblib"

GENERAL_BED_CAPACITY = 250
ICU_BED_CAPACITY = 40

st.set_page_config(
    page_title="Smart Hospital AI",
    page_icon="🏥",
    layout="wide",
)

# --------------------------------------------------
# 2. LOAD DATA AND MODEL
# --------------------------------------------------

st.title("🏥 Smart Hospital Resource Demand Prediction")
st.caption(
    "Machine Learning Forecasting | Resource Monitoring | AI Agent"
)

if not DATA_PATH.exists():
    st.error(
        "Hospital dataset not found. Please run "
        "'python src/generate_data.py' first."
    )
    st.stop()

if not MODEL_PATH.exists():
    st.error(
        "Trained model not found. Please run "
        "'python src/train_model.py' first."
    )
    st.stop()

try:
    df = pd.read_csv(DATA_PATH)
    df["date"] = pd.to_datetime(df["date"])
    saved = joblib.load(MODEL_PATH)
    model = saved["model"]
    features = saved["features"]
except Exception as exc:
    st.error(f"Could not load dataset or model: {exc}")
    st.stop()

if len(df) < 2:
    st.error("At least two hospital records are required.")
    st.stop()

latest = df.iloc[-1]

# --------------------------------------------------
# 3. NEXT-DAY PATIENT DEMAND PREDICTION
# --------------------------------------------------

input_row = {
    "total_patients": int(latest["total_patients"]),
    "admissions": int(latest["admissions"]),
    "discharges": int(latest["discharges"]),
    "available_beds": int(latest["available_beds"]),
    "icu_patients": int(latest["icu_patients"]),
    "available_icu_beds": int(latest["available_icu_beds"]),
    "staff_on_duty": int(latest["staff_on_duty"]),
    "day": latest["date"].day,
    "day_of_week": latest["date"].dayofweek,
    "month": latest["date"].month,
}

input_df = pd.DataFrame([input_row])[features]
predicted_patients = max(
    0, round(float(model.predict(input_df)[0]))
)

predicted_bed_buffer = GENERAL_BED_CAPACITY - predicted_patients

# --------------------------------------------------
# 4. SIDEBAR
# --------------------------------------------------

st.sidebar.title("🏥 Hospital Panel")
st.sidebar.write("Dashboard Navigation")

page = st.sidebar.radio(
    "Choose Section",
    [
        "Overview",
        "Demand Analysis",
        "Resource Monitoring",
        "AI Hospital Assistant",
        "Dataset",
    ],
)

st.sidebar.divider()
st.sidebar.caption("Demo project using synthetic data.")
st.sidebar.caption("Not validated for real hospital decisions.")

# --------------------------------------------------
# 5. OVERVIEW
# --------------------------------------------------

if page == "Overview":
    st.subheader("📊 Hospital Overview")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Current Patients",
        int(latest["total_patients"]),
    )

    c2.metric(
        "Predicted Next-Day Patients",
        predicted_patients,
    )

    c3.metric(
        "General Beds Available",
        int(latest["available_beds"]),
    )

    c4.metric(
        "ICU Beds Available",
        int(latest["available_icu_beds"]),
    )

    st.info(
        f"Latest record date: {latest['date'].strftime('%d %b %Y')} "
        f"| Forecast target: "
        f"{(latest['date'] + pd.Timedelta(days=1)).strftime('%d %b %Y')}"
    )

    st.subheader("📈 Patient Demand Trend")

    trend_fig = px.line(
        df.tail(60),
        x="date",
        y="total_patients",
        title="Daily Patient Count — Last 60 Records",
        labels={
            "date": "Date",
            "total_patients": "Patients",
        },
    )

    st.plotly_chart(trend_fig, use_container_width=True)

    st.subheader("🚨 Resource Status")

    if predicted_bed_buffer < 0:
        st.error(
            f"Potential capacity gap: predicted demand exceeds "
            f"the configured {GENERAL_BED_CAPACITY}-bed capacity "
            f"by {abs(predicted_bed_buffer)} patients."
        )
    elif predicted_bed_buffer <= 10:
        st.warning(
            f"Low estimated bed buffer: {predicted_bed_buffer} beds."
        )
    else:
        st.success(
            f"Estimated general bed buffer: {predicted_bed_buffer} beds."
        )

    if int(latest["available_icu_beds"]) <= 2:
        st.warning("ICU availability is low in the latest sample record.")
    else:
        st.success("ICU availability is above the demo alert threshold.")

# --------------------------------------------------
# 6. DEMAND ANALYSIS
# --------------------------------------------------

elif page == "Demand Analysis":
    st.subheader("📈 Patient Demand Analysis")

    start_date = df["date"].min().date()
    end_date = df["date"].max().date()

    selected_range = st.date_input(
        "Select date range",
        value=(start_date, end_date),
        min_value=start_date,
        max_value=end_date,
    )

    if isinstance(selected_range, (tuple, list)) and len(selected_range) == 2:
        start, end = selected_range

        filtered = df[
            (df["date"].dt.date >= start)
            & (df["date"].dt.date <= end)
        ]
    else:
        filtered = df.copy()

    if filtered.empty:
        st.warning("No records found for this date range.")
    else:
        fig = px.line(
            filtered,
            x="date",
            y="total_patients",
            title="Patient Demand Over Time",
            labels={
                "date": "Date",
                "total_patients": "Patients",
            },
        )
        st.plotly_chart(fig, use_container_width=True)

        fig2 = px.bar(
            filtered.tail(30),
            x="date",
            y=["admissions", "discharges"],
            barmode="group",
            title="Admissions vs Discharges",
        )
        st.plotly_chart(fig2, use_container_width=True)

        st.write(
            "Average patient count:",
            round(float(filtered["total_patients"].mean()), 2),
        )

# --------------------------------------------------
# 7. RESOURCE MONITORING
# --------------------------------------------------

elif page == "Resource Monitoring":
    st.subheader("🚨 Resource Shortage Monitoring")

    c1, c2 = st.columns(2)

    with c1:
        st.metric(
            "Configured General Bed Capacity",
            GENERAL_BED_CAPACITY,
        )
        st.metric(
            "Predicted Patients",
            predicted_patients,
        )
        st.metric(
            "Estimated Capacity Buffer",
            predicted_bed_buffer,
        )

    with c2:
        st.metric("Configured ICU Capacity", ICU_BED_CAPACITY)
        st.metric(
            "Latest ICU Patients",
            int(latest["icu_patients"]),
        )
        st.metric(
            "Latest Available ICU Beds",
            int(latest["available_icu_beds"]),
        )

    if predicted_bed_buffer < 0:
        st.error("Potential general bed capacity gap detected.")
    elif predicted_bed_buffer <= 10:
        st.warning("General bed buffer is low.")
    else:
        st.success("General bed buffer is above the demo threshold.")

    if int(latest["available_icu_beds"]) <= 2:
        st.warning("Low ICU availability in the latest sample record.")

    st.caption(
        "Alert thresholds are illustrative. Predictions and resource "
        "counts are based on synthetic data, not real hospital operations."
    )

# --------------------------------------------------
# 8. AI HOSPITAL ASSISTANT
# --------------------------------------------------

elif page == "AI Hospital Assistant":
    st.subheader("🤖 Ollama AI Hospital Planning Agent")

    st.write(
        "Ask about predicted patient demand, resource availability, "
        "bed shortages or recent hospital trends."
    )

    st.caption(
        "The agent can use Python tools to retrieve dataset summaries, "
        "run the ML forecast and check resource alerts."
    )

    if "agent_messages" not in st.session_state:
        st.session_state.agent_messages = []

    for message in st.session_state.agent_messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    question = st.chat_input(
        "Example: Predict next-day patient demand"
    )

    if question:
        st.session_state.agent_messages.append(
            {"role": "user", "content": question}
        )

        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Analyzing hospital data..."):
                try:
                    answer = ask_agent(question)
                except Exception as exc:
                    answer = (
                        f"AI Agent error: {exc}\n\n"
                        "Check that Ollama is running, the model is "
                        "installed, and src/agent.py exists."
                    )

            st.markdown(answer)

        st.session_state.agent_messages.append(
            {"role": "assistant", "content": answer}
        )

    if st.button("Clear Chat"):
        st.session_state.agent_messages = []
        st.rerun()

# --------------------------------------------------
# 9. DATASET EXPLORER
# --------------------------------------------------

elif page == "Dataset":
    st.subheader("📋 Hospital Dataset Explorer")

    st.write(f"Total records: {len(df)}")
    st.write(f"Total columns: {len(df.columns)}")

    st.dataframe(
        df.sort_values("date", ascending=False),
        use_container_width=True,
    )

    st.download_button(
        label="⬇️ Download Hospital CSV",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name="hospital_data.csv",
        mime="text/csv",
    )

# --------------------------------------------------
# 10. FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "Smart Hospital Resource Demand Prediction System | "
    "Academic demonstration using synthetic data. "
    "Forecasts and alerts are not validated for real clinical or "
    "hospital operational decisions."
)
