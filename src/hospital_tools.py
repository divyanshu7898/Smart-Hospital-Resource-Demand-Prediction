
from pathlib import Path

import joblib
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_DIR / "data" / "hospital_data.csv"
MODEL_PATH = PROJECT_DIR / "models" / "bed_demand_model.joblib"


def load_data():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset nahi mila: {DATA_PATH}. "
            "Pehle data generate karo."
        )

    df = pd.read_csv(DATA_PATH)

    if df.empty:
        raise ValueError("Hospital dataset khaali hai.")

    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df = df.sort_values("date")

    return df


def get_hospital_summary():
    df = load_data()
    latest = df.iloc[-1]

    columns = [
        "total_patients",
        "admissions",
        "discharges",
        "available_beds",
        "icu_patients",
        "available_icu_beds",
        "staff_on_duty",
    ]

    summary = {}

    for col in columns:
        if col in df.columns:
            summary[col] = int(latest[col])

    if "date" in df.columns:
        summary["date"] = str(latest["date"].date())

    return summary


def forecast_next_day():
    df = load_data()

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained model nahi mila: {MODEL_PATH}. "
            "Pehle python src/train_model.py run karo."
        )

    saved_data = joblib.load(MODEL_PATH)
    model = saved_data["model"]
    feature_names = saved_data["features"] 
    latest = df.iloc[-1]

    if "date" not in df.columns:
        raise ValueError("Dataset mein date column nahi hai.")

    latest_date = pd.to_datetime(latest["date"])
    next_date = latest_date + pd.Timedelta(days=1)

    features = pd.DataFrame([{
        "total_patients": float(latest["total_patients"]),
        "admissions": float(latest["admissions"]),
        "discharges": float(latest["discharges"]),
        "available_beds": float(latest["available_beds"]),
        "icu_patients": float(latest["icu_patients"]),
        "available_icu_beds": float(latest["available_icu_beds"]),
        "staff_on_duty": float(latest["staff_on_duty"]),
        "day": next_date.day,
        "day_of_week": next_date.dayofweek,
        "month": next_date.month,
    }])

    features = features[feature_names]
    prediction = float(model.predict(features)[0])

    return {
        "forecast_date": str(next_date.date()),
        "predicted_patients": max(0, round(prediction)),
        "note": "Prediction synthetic data par based hai; real hospital decisions ke liye validated nahi hai.",
    }


def check_resource_shortage():
    df = load_data()
    latest = df.iloc[-1]
    shortages = []

    if "available_beds" in df.columns:
        beds = int(latest["available_beds"])
        if beds < 10:
            shortages.append({
                "resource": "General beds",
                "available": beds,
                "message": "Available beds are below the example threshold of 10.",
            })

    if "available_icu_beds" in df.columns:
        icu_beds = int(latest["available_icu_beds"])
        if icu_beds < 3:
            shortages.append({
                "resource": "ICU beds",
                "available": icu_beds,
                "message": "Available ICU beds are below the example threshold of 3.",
            })

    if "staff_on_duty" in df.columns:
        staff = int(latest["staff_on_duty"])
        if staff < 10:
            shortages.append({
                "resource": "Staff",
                "available": staff,
                "message": "Staff count is below the example threshold of 10.",
            })

    return {
        "date": str(latest["date"]) if "date" in df.columns else "Unknown",
        "shortages": shortages,
        "note": "Example thresholds only; these are not clinically validated limits.",
    }


def get_recent_trend():
    df = load_data()

    if "total_patients" not in df.columns:
        raise ValueError("Dataset mein total_patients column nahi hai.")

    recent = df.tail(7)
    values = recent["total_patients"].astype(float)

    change = (
        float(values.iloc[-1] - values.iloc[0])
        if len(values) >= 2
        else 0.0
    )

    return {
        "days_included": len(recent),
        "daily_patient_counts": [
            {
                "date": str(row["date"]),
                "patients": int(row["total_patients"]),
            }
            for _, row in recent.iterrows()
        ],
        "change_from_first_to_last_day": round(change, 2),
        "trend": (
            "Increasing" if change > 0
            else "Decreasing" if change < 0
            else "Stable"
        ),
    }
