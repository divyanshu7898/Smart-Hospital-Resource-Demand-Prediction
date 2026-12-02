
from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(42)

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_DIR / "data" / "hospital_data.csv"

dates = pd.date_range(start="2024-01-01", periods=730, freq="D")
rows = []

previous_patients = 130

for i, date in enumerate(dates):
    seasonal = 10 * np.sin(2 * np.pi * i / 30)
    yearly = 8 * np.sin(2 * np.pi * i / 365)
    weekly = 5 if date.dayofweek in [0, 1] else -2
    trend = 0.025 * i

    noise = rng.normal(0, 7)
    patients = int(np.clip(
        135 + trend + seasonal + yearly + weekly + noise,
        70,
        230,
    ))

    # Simulated admissions and discharges
    admissions = int(np.clip(
        20 + 0.14 * patients + rng.normal(0, 4),
        8,
        65,
    ))

    discharges = int(np.clip(
        admissions + previous_patients - patients
        + rng.normal(0, 3),
        5,
        70,
    ))

    # Simulated emergency cases, included as an additional column
    emergency_patients = int(np.clip(
        rng.poisson(max(2, patients * 0.06)),
        0,
        30,
    ))

    icu_patients = int(np.clip(
        patients * 0.16 + rng.normal(0, 3),
        3,
        40,
    ))

    available_beds = max(0, 250 - patients)
    available_icu_beds = max(0, 40 - icu_patients)

    staff_on_duty = int(np.clip(
        25 + patients * 0.15 + rng.normal(0, 3),
        25,
        70,
    ))

    rows.append({
        "date": date.strftime("%Y-%m-%d"),
        "total_patients": patients,
        "emergency_patients": emergency_patients,
        "admissions": admissions,
        "discharges": discharges,
        "available_beds": available_beds,
        "icu_patients": icu_patients,
        "available_icu_beds": available_icu_beds,
        "staff_on_duty": staff_on_duty,
    })

    previous_patients = patients

df = pd.DataFrame(rows)
DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(DATA_PATH, index=False)

print("Improved synthetic dataset generated!")
print("Records:", len(df))
print("Date range:", df["date"].min(), "to", df["date"].max())
print("Patient range:", df["total_patients"].min(), "to", df["total_patients"].max())
print("Saved to:", DATA_PATH)
