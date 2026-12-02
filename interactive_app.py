
from pathlib import Path
from datetime import timedelta

import joblib
import pandas as pd
import streamlit as st
import plotly.express as px

from src.agent import ask_agent

from src.database import (
    initialize_database,
    save_hospital_record,
    save_actual_outcome,
    get_all_records,
    export_records_csv,
)
from src.retraining import retrain_model

initialize_database()

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "hospital_data.csv"
MODEL_PATH = ROOT / "models" / "bed_demand_model.joblib"

st.set_page_config(
    page_title="Smart Hospital AI",
    page_icon="🏥",
    layout="wide",
)

st.title("🏥 Smart Hospital Resource Demand Prediction")
st.caption("Interactive forecasting • Resource monitoring • Local AI assistant")
st.warning(
    "Academic demo using synthetic data. Predictions and alerts are "
    "not validated for real hospital decisions."
)

if not DATA_PATH.exists() or not MODEL_PATH.exists():
    st.error("Dataset ya trained model missing hai. Pehle data generate aur model train karo.")
    st.stop()

df = pd.read_csv(DATA_PATH)
df["date"] = pd.to_datetime(df["date"], errors="coerce")
df = df.dropna(subset=["date"]).sort_values("date")

saved = joblib.load(MODEL_PATH)
model = saved["model"]
feature_names = list(saved["features"])
latest = df.iloc[-1]
default_date = latest["date"].date() + timedelta(days=1)

st.sidebar.header("🛠️ Hospital Scenario")
st.sidebar.caption("Values change karke apna demo scenario test karo.")

with st.sidebar.form("scenario_form"):
    forecast_date = st.date_input("Forecast date", value=default_date)

    current_patients = st.number_input(
        "Current patients", min_value=0, max_value=100000,
        value=int(latest["total_patients"])
    )
    emergency_patients = st.number_input(
        "Additional emergency patients", min_value=0, max_value=10000, value=0
    )
    admissions = st.number_input(
        "Admissions", min_value=0, max_value=10000,
        value=int(latest["admissions"])
    )
    discharges = st.number_input(
        "Discharges", min_value=0, max_value=10000,
        value=int(latest["discharges"])
    )
    available_beds = st.number_input(
        "Available general beds", min_value=0, max_value=100000,
        value=int(latest["available_beds"])
    )
    icu_patients = st.number_input(
        "ICU patients", min_value=0, max_value=10000,
        value=int(latest["icu_patients"])
    )
    available_icu_beds = st.number_input(
        "Available ICU beds", min_value=0, max_value=10000,
        value=int(latest["available_icu_beds"])
    )
    staff_on_duty = st.number_input(
        "Staff on duty", min_value=0, max_value=10000,
        value=int(latest["staff_on_duty"])
    )

    submitted = st.form_submit_button(
        "🔮 Predict Demand", type="primary", use_container_width=True
    )

# Initial values are the latest record; submitted values override them.
if "scenario" not in st.session_state:
    st.session_state.scenario = {
        "forecast_date": default_date,
        "current_patients": int(latest["total_patients"]),
        "emergency_patients": 0,
        "admissions": int(latest["admissions"]),
        "discharges": int(latest["discharges"]),
        "available_beds": int(latest["available_beds"]),
        "icu_patients": int(latest["icu_patients"]),
        "available_icu_beds": int(latest["available_icu_beds"]),
        "staff_on_duty": int(latest["staff_on_duty"]),
    }

if submitted:
    st.session_state.scenario = {
        "forecast_date": forecast_date,
        "current_patients": current_patients,
        "emergency_patients": emergency_patients,
        "admissions": admissions,
        "discharges": discharges,
        "available_beds": available_beds,
        "icu_patients": icu_patients,
        "available_icu_beds": available_icu_beds,
        "staff_on_duty": staff_on_duty,
    }

scenario = st.session_state.scenario
target_date = pd.Timestamp(scenario["forecast_date"])
total_patients = scenario["current_patients"] + scenario["emergency_patients"]
st.write("Current patients:", scenario["current_patients"])
st.write("Emergency patients:", scenario["emergency_patients"])
st.write("Total patients sent to model:", total_patients)

# Build the model input from the exact feature names saved during training.
feature_date = target_date - timedelta(days=1)

feature_values = {
    "total_patients": total_patients,
    "emergency_patients": scenario["emergency_patients"],
    "admissions": scenario["admissions"],
    "discharges": scenario["discharges"],
    "available_beds": scenario["available_beds"],
    "icu_patients": scenario["icu_patients"],
    "available_icu_beds": scenario["available_icu_beds"],
    "staff_on_duty": scenario["staff_on_duty"],
    "day": feature_date.day,
    "day_of_week": feature_date.dayofweek,
    "month": feature_date.month,
}

missing = [name for name in feature_names if name not in feature_values]

if missing:
    st.error(f"Model features ko map karna baaki hai: {missing}")
    st.stop()

model_input = pd.DataFrame(
    [[feature_values[name] for name in feature_names]],
    columns=feature_names,
)

try:
    predicted_patients = max(0, round(float(model.predict(model_input)[0])))
except Exception as exc:
    st.error(f"Prediction failed: {exc}")
    st.stop()

st.subheader("💾 Save Scenario")

if st.button("Save Record to Database", type="primary"):
    record = {
        "forecast_date": str(target_date.date()),
        "current_patients": int(scenario["current_patients"]),
        "emergency_patients": int(scenario["emergency_patients"]),
        "admissions": int(scenario["admissions"]),
        "discharges": int(scenario["discharges"]),
        "available_beds": int(scenario["available_beds"]),
        "icu_patients": int(scenario["icu_patients"]),
        "available_icu_beds": int(scenario["available_icu_beds"]),
        "staff_on_duty": int(scenario["staff_on_duty"]),
        "predicted_patients": int(predicted_patients),
    }

    record_id = save_hospital_record(record)
    st.success(f"Record saved permanently! Record ID: {record_id}")
st.subheader("📊 Hospital Overview")
a, b, c, d = st.columns(4)
a.metric("Scenario patients", total_patients)
b.metric("Predicted next-day patients", predicted_patients)
c.metric("General beds available", scenario["available_beds"])
d.metric("ICU beds available", scenario["available_icu_beds"])

st.caption(
    f"Latest dataset record: {latest['date'].date()} | "
    f"Scenario forecast date: {target_date.date()}"
)

st.subheader("🚨 Resource Monitoring")
x, y, z = st.columns(3)

with x:
    if scenario["available_beds"] < 10:
        st.error("General bed availability is below the demo threshold.")
    else:
        st.success("General bed availability is above the demo threshold.")

with y:
    if scenario["available_icu_beds"] < 3:
        st.error("ICU availability is below the demo threshold.")
    else:
        st.success("ICU availability is above the demo threshold.")

with z:
    if scenario["staff_on_duty"] < 10:
        st.warning("Staff count is below the demo threshold.")
    else:
        st.success("Staff count is above the demo threshold.")

st.info(
    "Forecast model is trained on synthetic historical data. "
    "Emergency patients are added to the current patient count for this scenario. "
    "The model has not been validated for actual hospital use."
)

st.subheader("📈 Historical Patient Demand")
chart = px.line(
    df.tail(60),
    x="date",
    y="total_patients",
    title="Last 60 available records",
    markers=True,
)
st.plotly_chart(chart, use_container_width=True)

st.subheader("🤖 Ollama AI Hospital Assistant")
st.caption("Local model: qwen2.5:3b (requires Ollama to be running)")

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

for item in st.session_state.chat_history:
    with st.chat_message(item["role"]):
        st.markdown(item["content"])

question = st.chat_input(
    "Ask about patient demand, beds, ICU or the current scenario..."
)

if question:
    st.session_state.chat_history.append(
        {"role": "user", "content": question}
    )
    with st.chat_message("user"):
        st.markdown(question)

    context = (
        f"Answer using this synthetic demo scenario. "
        f"Forecast date: {target_date.date()}. "
        f"Current patients including added emergencies: {total_patients}. "
        f"Emergency patients added: {scenario['emergency_patients']}. "
        f"Admissions: {scenario['admissions']}. "
        f"Discharges: {scenario['discharges']}. "
        f"General beds available: {scenario['available_beds']}. "
        f"ICU patients: {scenario['icu_patients']}. "
        f"ICU beds available: {scenario['available_icu_beds']}. "
        f"Staff on duty: {scenario['staff_on_duty']}. "
        f"Model forecast: {predicted_patients} patients. "
        f"User question: {question}. "
        "Clearly state that this is synthetic data and not medical advice."
    )

    with st.chat_message("assistant"):
        with st.spinner("Ollama is thinking..."):
            try:
                answer = ask_agent(context)
                st.markdown(answer)
            except Exception as exc:
                answer = (
                    f"AI assistant connection failed: {exc}\n\n"
                    "Check that Ollama is running and qwen2.5:3b is installed."
                )
                st.error(answer)

    st.session_state.chat_history.append(
        {"role": "assistant", "content": answer}
    )

st.divider()
st.caption(
    "Smart Hospital Resource Demand Prediction System | "
    "Academic demonstration only"
)


st.divider()
st.header("🗂️ Historical Records & Model Management")

records = get_all_records()

if records:
    records_df = pd.DataFrame(records)
    st.write("DEBUG — Pending records:", [
    r["id"] for r in rsecords if not r["outcome_recorded"]
])
    st.dataframe(records_df, use_container_width=True)

    pending = [
        r for r in records
        if not r["outcome_recorded"]
    ]

    st.subheader("📝 Record Actual Outcome")

    if pending:
        selected_id = st.selectbox(
            "Choose a prediction record",
            options=[r["id"] for r in pending],
            format_func=lambda rid: (
                f"Record #{rid} — "
                f"{next(r['forecast_date'] for r in pending if r['id'] == rid)}"
            ),
        )

        actual_patients = st.number_input(
            "Actual patient count for that forecast date",
            min_value=0,
            max_value=100000,
            value=0,
            step=1,
            key="actual_patients_input",
        )

        if st.button("Save Actual Outcome"):
            updated = save_actual_outcome(
                int(selected_id),
                int(actual_patients),
            )
            if updated:
                st.success("Actual outcome saved.")
                st.rerun()
            else:
                st.error("Record update nahi hua. Record ID check karo.")
    else:
        st.info("Koi pending prediction record nahi hai.")

    csv_data = export_records_csv()

    st.download_button(
        label="📥 Export All Records to CSV",
        data=csv_data,
        file_name="hospital_records_export.csv",
        mime="text/csv",
    )

else:
    st.info("Abhi database mein koi record nahi hai. Pehle scenario save karo.")

st.subheader("🧠 Controlled Model Retraining")
st.caption(
    "Retraining requires verified actual outcomes. "
    "The new model must pass validation before replacing the old model."
)

verified_count = sum(
    1 for r in records if r["outcome_recorded"]
)
st.metric("Records with actual outcomes", verified_count)

if st.button("🔄 Retrain Model"):
    with st.spinner("Training and validating candidate model..."):
        success, message = retrain_model()

    if success:
        st.success(message)
        st.rerun()
    else:
        st.warning(message)

