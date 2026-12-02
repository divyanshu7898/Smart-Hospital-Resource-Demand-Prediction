
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_DIR / "data" / "hospital_data.csv"
MODEL_PATH = PROJECT_DIR / "models" / "bed_demand_model.joblib"

df = pd.read_csv(DATA_PATH)
df["date"] = pd.to_datetime(df["date"])
df = df.sort_values("date").reset_index(drop=True)

df["day"] = df["date"].dt.day
df["day_of_week"] = df["date"].dt.dayofweek
df["month"] = df["date"].dt.month

# Today's features predict the next day's patient demand.
df["next_day_patients"] = df["total_patients"].shift(-1)
df = df.dropna().copy()

features = [
    "total_patients",
    "emergency_patients",
    "admissions",
    "discharges",
    "available_beds",
    "icu_patients",
    "available_icu_beds",
    "staff_on_duty",
    "day",
    "day_of_week",
    "month",
]

X = df[features]
y = df["next_day_patients"]

split_index = int(len(df) * 0.8)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]
y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

model = RandomForestRegressor(
    n_estimators=200,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1,
)

model.fit(X_train, y_train)

predictions = model.predict(X_test)
mae = mean_absolute_error(y_test, predictions)

MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

joblib.dump(
    {
        "model": model,
        "features": features,
        "test_mae": float(mae),
        "target": "next_day_patients",
    },
    MODEL_PATH,
)

print("Next-day demand model trained successfully!")
print("Training records:", len(X_train))
print("Testing records:", len(X_test))
print(f"Test MAE: {mae:.2f} patients")
print("Features:", features)
print("Model saved at:", MODEL_PATH)
