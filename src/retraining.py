
from pathlib import Path
import os
import tempfile

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

from src.database import get_verified_training_records

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "bed_demand_model.joblib"


def retrain_model():
    records = get_verified_training_records()

    if len(records) < 30:
        return (
            False,
            f"Abhi {len(records)} verified records hain. "
            "Kam-se-kam 30 actual outcomes chahiye."
        )

    if not MODEL_PATH.exists():
        return False, "Existing trained model file nahi mili."

    saved = joblib.load(MODEL_PATH)
    old_model = saved["model"]
    feature_names = list(saved["features"])

    rows = []

    for record in records:
        forecast_date = pd.Timestamp(record["forecast_date"])

        values = {
            "total_patients": (
                record["current_patients"]
                + record["emergency_patients"]
            ),
            "admissions": record["admissions"],
            "discharges": record["discharges"],
            "available_beds": record["available_beds"],
            "icu_patients": record["icu_patients"],
            "available_icu_beds": record["available_icu_beds"],
            "staff_on_duty": record["staff_on_duty"],
            "day": forecast_date.day,
            "day_of_week": forecast_date.dayofweek,
            "month": forecast_date.month,
        }

        missing = [f for f in feature_names if f not in values]
        if missing:
            return False, f"Model features map nahi hue: {missing}"

        row = {name: values[name] for name in feature_names}
        row["actual_patients"] = record["actual_patients"]
        row["record_id"] = record["id"]
        rows.append(row)

    training_df = (
        pd.DataFrame(rows)
        .sort_values("record_id")
        .reset_index(drop=True)
    )

    X = training_df[feature_names]
    y = training_df["actual_patients"]

    split = int(len(training_df) * 0.8)

    if split < 20 or len(training_df) - split < 10:
        return False, "Validation ke liye aur verified records chahiye."

    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]

    try:
        baseline_mae = mean_absolute_error(
            y_test, old_model.predict(X_test)
        )

        candidate = RandomForestRegressor(
            n_estimators=150,
            random_state=42,
            min_samples_leaf=2,
        )
        candidate.fit(X_train, y_train)

        candidate_mae = mean_absolute_error(
            y_test, candidate.predict(X_test)
        )

        if candidate_mae >= baseline_mae:
            return (
                False,
                f"New model better nahi hai. Existing MAE: "
                f"{baseline_mae:.2f}; candidate MAE: "
                f"{candidate_mae:.2f}. Purana model safe hai."
            )

        temp_path = None

        try:
            with tempfile.NamedTemporaryFile(
                dir=MODEL_PATH.parent,
                suffix=".joblib",
                delete=False,
            ) as temp_file:
                temp_path = Path(temp_file.name)

            joblib.dump(
                {
                    "model": candidate,
                    "features": feature_names,
                    "trained_at": pd.Timestamp.now().isoformat(),
                    "verified_records": len(training_df),
                    "validation_mae": float(candidate_mae),
                },
                temp_path,
            )

            check = joblib.load(temp_path)
            check["model"].predict(X_test.iloc[:1])

            os.replace(temp_path, MODEL_PATH)
            temp_path = None

        finally:
            if temp_path is not None and temp_path.exists():
                temp_path.unlink()

        return (
            True,
            f"Model update hua! Verified records: {len(training_df)}; "
            f"Existing MAE: {baseline_mae:.2f}; "
            f"New MAE: {candidate_mae:.2f}."
        )

    except Exception as exc:
        return False, f"Retraining failed: {exc}"
