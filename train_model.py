from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "electric_vehicles_spec_2025.csv"
DEMO_PATH = ROOT / "data" / "ev_demo_data.csv"
MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(exist_ok=True)

TARGET = "range_km"
NUMERIC = [
    "top_speed_kmh", "battery_capacity_kWh", "number_of_cells", "torque_nm",
    "efficiency_wh_per_km", "acceleration_0_100_s",
    "fast_charging_power_kw_dc", "towing_capacity_kg", "cargo_volume_l",
    "seats", "length_mm", "width_mm", "height_mm"
]
CATEGORICAL = ["battery_type", "fast_charge_port", "drivetrain", "segment", "car_body_type"]

# Prefer the real Kaggle file when present; otherwise use the included demo data.
if DATA_PATH.exists():
    df = pd.read_csv(DATA_PATH)
    source = "Kaggle dataset"
else:
    df = pd.read_csv(DEMO_PATH)
    source = "synthetic demo dataset (replace with Kaggle CSV for project results)"

if TARGET not in df.columns:
    raise ValueError(f"Target column '{TARGET}' not found. Check the CSV column names.")

features = [c for c in NUMERIC + CATEGORICAL if c in df.columns]
if not features:
    raise ValueError("No supported feature columns found in the CSV.")

df = df[features + [TARGET]].copy()
for col in features + [TARGET]:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce") if col in NUMERIC + [TARGET] else df[col]
df = df.dropna(subset=[TARGET])
df = df.drop_duplicates()
if len(df) < 20:
    raise ValueError("At least 20 valid rows are recommended for training.")

numeric_features = [c for c in features if c in NUMERIC]
categorical_features = [c for c in features if c in CATEGORICAL]

numeric_pipe = Pipeline([("imputer", SimpleImputer(strategy="median"))])
categorical_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])
preprocessor = ColumnTransformer([
    ("num", numeric_pipe, numeric_features),
    ("cat", categorical_pipe, categorical_features)
])

X, y = df[features], df[TARGET]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

candidates = {
    "Random Forest": RandomForestRegressor(n_estimators=350, min_samples_leaf=2, random_state=42, n_jobs=-1),
    "Extra Trees": ExtraTreesRegressor(n_estimators=350, min_samples_leaf=2, random_state=42, n_jobs=-1),
}
results = []
best_name, best_pipeline, best_rmse, best_pred = None, None, float("inf"), None

for name, estimator in candidates.items():
    pipe = Pipeline([("preprocessor", preprocessor), ("model", estimator)])
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)
    mae = mean_absolute_error(y_test, pred)
    rmse = np.sqrt(mean_squared_error(y_test, pred))
    r2 = r2_score(y_test, pred)
    results.append({"model": name, "MAE_km": round(mae, 2), "RMSE_km": round(rmse, 2), "R2": round(r2, 3)})
    if rmse < best_rmse:
        best_name, best_pipeline, best_rmse, best_pred = name, pipe, rmse, pred

joblib.dump(best_pipeline, MODEL_DIR / "ev_range_model.joblib")
joblib.dump(best_pipeline, MODEL_DIR / "model.pkl")
metadata = {
    "model_name": best_name,
    "features": features,
    "numeric_features": numeric_features,
    "categorical_features": categorical_features,
    "target": TARGET,
    "dataset_source": source,
    "rows_used": int(len(df)),
    "train_rows": int(len(X_train)),
    "test_rows": int(len(X_test)),
    "metrics": results
}
(MODEL_DIR / "model_metadata.json").write_text(json.dumps(metadata, indent=2))
OUTPUT_DIR = ROOT / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)
pd.DataFrame(results).to_csv(OUTPUT_DIR / "model_comparison.csv", index=False)
pd.DataFrame({
    "actual_range_km": y_test.values,
    "predicted_range_km": np.round(best_pred, 2),
}).to_csv(OUTPUT_DIR / "test_predictions.csv", index=False)

print(f"Dataset: {source}")
print(f"Rows used: {len(df)}")
print(f"Best model: {best_name}")
print(pd.DataFrame(results).to_string(index=False))
print(f"Saved model: {MODEL_DIR / 'ev_range_model.joblib'}")
