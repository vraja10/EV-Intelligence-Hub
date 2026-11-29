"""Core prediction, simulation, and analytics helpers for EV Intelligence Hub."""

from __future__ import annotations

import numpy as np
import pandas as pd

PRESETS: dict[str, dict] = {
    "Custom": {
        "top_speed_kmh": 160,
        "battery_capacity_kWh": 60.0,
        "number_of_cells": 180,
        "torque_nm": 300,
        "efficiency_wh_per_km": 160,
        "acceleration_0_100_s": 7.0,
        "fast_charging_power_kw_dc": 100,
        "towing_capacity_kg": 500,
        "cargo_volume_l": 400,
        "seats": 5,
        "length_mm": 4500,
        "width_mm": 1800,
        "height_mm": 1600,
        "battery_type": "Lithium-ion",
        "fast_charge_port": "CCS",
        "drivetrain": "FWD",
        "segment": "C - Medium",
        "car_body_type": "Hatchback",
    },
    "Compact City EV": {
        "top_speed_kmh": 145,
        "battery_capacity_kWh": 42.0,
        "number_of_cells": 120,
        "torque_nm": 220,
        "efficiency_wh_per_km": 140,
        "acceleration_0_100_s": 8.8,
        "fast_charging_power_kw_dc": 75,
        "towing_capacity_kg": 0,
        "cargo_volume_l": 310,
        "seats": 4,
        "length_mm": 4050,
        "width_mm": 1750,
        "height_mm": 1540,
        "battery_type": "LFP",
        "fast_charge_port": "CCS",
        "drivetrain": "FWD",
        "segment": "B - Compact",
        "car_body_type": "Hatchback",
    },
    "Mid-Size Family SUV": {
        "top_speed_kmh": 180,
        "battery_capacity_kWh": 77.0,
        "number_of_cells": 288,
        "torque_nm": 420,
        "efficiency_wh_per_km": 178,
        "acceleration_0_100_s": 6.2,
        "fast_charging_power_kw_dc": 150,
        "towing_capacity_kg": 1200,
        "cargo_volume_l": 540,
        "seats": 5,
        "length_mm": 4650,
        "width_mm": 1870,
        "height_mm": 1640,
        "battery_type": "NMC",
        "fast_charge_port": "CCS",
        "drivetrain": "AWD",
        "segment": "D - Large",
        "car_body_type": "SUV",
    },
    "Long-Range Executive Sedan": {
        "top_speed_kmh": 225,
        "battery_capacity_kWh": 95.0,
        "number_of_cells": 396,
        "torque_nm": 580,
        "efficiency_wh_per_km": 152,
        "acceleration_0_100_s": 4.2,
        "fast_charging_power_kw_dc": 250,
        "towing_capacity_kg": 1000,
        "cargo_volume_l": 480,
        "seats": 5,
        "length_mm": 4950,
        "width_mm": 1920,
        "height_mm": 1440,
        "battery_type": "NMC",
        "fast_charge_port": "CCS",
        "drivetrain": "AWD",
        "segment": "E - Executive",
        "car_body_type": "Sedan",
    },
}

BATTERY_TYPES = ["Lithium-ion", "LFP", "NMC", "Other"]
CHARGE_PORTS = ["CCS", "Type 2", "CHAdeMO", "Other"]
DRIVETRAINS = ["FWD", "RWD", "AWD"]
SEGMENTS = ["B - Compact", "C - Medium", "D - Large", "E - Executive", "Other"]
BODY_TYPES = ["Hatchback", "SUV", "Sedan", "Station/Estate", "Other"]
SEAT_OPTIONS = [2, 4, 5, 6, 7, 8]


def build_input_df(features: list[str], values: dict) -> pd.DataFrame:
    """Build a single-row DataFrame aligned with the trained model's feature columns."""
    row = {feature: values.get(feature, None) for feature in features}
    return pd.DataFrame([row])


def predict_with_uncertainty(model, features: list[str], values: dict) -> dict:
    """Predict range (km) and compute ensemble tree spread when tree estimators are available."""
    input_df = build_input_df(features, values)
    pred_km = float(model.predict(input_df)[0])

    std_km = None
    p10_km = None
    p90_km = None
    n_trees = 0

    preprocessor = getattr(model, "named_steps", {}).get("preprocessor")
    estimator = getattr(model, "named_steps", {}).get("model")
    if preprocessor is not None and estimator is not None and hasattr(estimator, "estimators_"):
        x_proc = preprocessor.transform(input_df)
        tree_preds = np.array([float(tree.predict(x_proc)[0]) for tree in estimator.estimators_])
        n_trees = len(tree_preds)
        std_km = float(np.std(tree_preds))
        p10_km = float(np.percentile(tree_preds, 10))
        p90_km = float(np.percentile(tree_preds, 90))

    return {
        "pred_km": pred_km,
        "pred_mi": pred_km * 0.621371,
        "std_km": std_km,
        "p10_km": p10_km,
        "p90_km": p90_km,
        "n_trees": n_trees,
    }


def get_feature_importance_df(model, top_n: int = 12) -> pd.DataFrame:
    """Extract sorted feature importances from a fitted sklearn Pipeline."""
    preprocessor = getattr(model, "named_steps", {}).get("preprocessor")
    estimator = getattr(model, "named_steps", {}).get("model")
    if preprocessor is None or estimator is None or not hasattr(estimator, "feature_importances_"):
        return pd.DataFrame()

    raw_names = preprocessor.get_feature_names_out()
    clean_names = [
        name.replace("num__", "").replace("cat__", "").replace("_", " ")
        for name in raw_names
    ]
    df_imp = pd.DataFrame({
        "Feature": clean_names,
        "Importance": estimator.feature_importances_,
    }).sort_values("Importance", ascending=False)
    return df_imp.head(top_n).reset_index(drop=True)


def calculate_trip_plan(
    distance_km: float,
    battery_capacity_kWh: float,
    efficiency_wh_per_km: float,
    predicted_range_km: float,
    start_soc_pct: float,
    reserve_soc_pct: float,
    charger_power_kw: float,
) -> dict:
    """Estimate energy consumption, battery usage, and charging stops for a planned trip."""
    energy_needed_kwh = (distance_km * efficiency_wh_per_km) / 1000.0
    required_pct = (energy_needed_kwh / max(battery_capacity_kWh, 1e-6)) * 100.0
    usable_start_pct = max(start_soc_pct - reserve_soc_pct, 0.0)
    usable_start_range_km = predicted_range_km * (usable_start_pct / 100.0)

    # Usable energy per stop (charging up to 80% SoC from reserve)
    leg_soc_pct = max(80.0 - reserve_soc_pct, 15.0)
    leg_energy_kwh = battery_capacity_kWh * (leg_soc_pct / 100.0)

    if distance_km <= usable_start_range_km:
        stops = 0
        charge_energy_kwh = 0.0
        charge_minutes = 0.0
        arrival_soc_pct = max(start_soc_pct - required_pct, 0.0)
    else:
        remaining_energy_kwh = max(energy_needed_kwh - battery_capacity_kWh * (usable_start_pct / 100.0), 0.0)
        stops = int(np.ceil(remaining_energy_kwh / max(leg_energy_kwh, 1e-6)))
        charge_energy_kwh = remaining_energy_kwh
        # Account for ~90% average DC charging efficiency/taper
        charge_minutes = (charge_energy_kwh / max(charger_power_kw * 0.90, 1.0)) * 60.0
        arrival_soc_pct = reserve_soc_pct

    return {
        "energy_needed_kwh": energy_needed_kwh,
        "required_pct": required_pct,
        "usable_start_range_km": usable_start_range_km,
        "stops": stops,
        "charge_energy_kwh": charge_energy_kwh,
        "charge_minutes": charge_minutes,
        "arrival_soc_pct": arrival_soc_pct,
    }


def calculate_charging_costs(
    battery_capacity_kWh: float,
    efficiency_wh_per_km: float,
    electricity_price: float,
    monthly_km: float,
    petrol_price_per_l: float,
    petrol_km_per_l: float,
) -> dict:
    """Calculate EV charging costs and compare against a user-defined petrol vehicle."""
    kwh_per_100km = (efficiency_wh_per_km / 1000.0) * 100.0
    full_charge_cost = battery_capacity_kWh * electricity_price
    ev_cost_per_100km = kwh_per_100km * electricity_price
    ev_monthly_cost = (monthly_km / 100.0) * ev_cost_per_100km
    ev_yearly_cost = ev_monthly_cost * 12.0

    litres_per_100km = 100.0 / max(petrol_km_per_l, 0.1)
    petrol_cost_per_100km = litres_per_100km * petrol_price_per_l
    petrol_monthly_cost = (monthly_km / 100.0) * petrol_cost_per_100km
    petrol_yearly_cost = petrol_monthly_cost * 12.0

    return {
        "full_charge_cost": full_charge_cost,
        "ev_cost_per_100km": ev_cost_per_100km,
        "ev_monthly_cost": ev_monthly_cost,
        "ev_yearly_cost": ev_yearly_cost,
        "petrol_cost_per_100km": petrol_cost_per_100km,
        "petrol_monthly_cost": petrol_monthly_cost,
        "petrol_yearly_cost": petrol_yearly_cost,
        "yearly_savings": petrol_yearly_cost - ev_yearly_cost,
    }


def simulate_battery_degradation(
    age_years: float,
    annual_km: float,
    fast_charge_pct: float,
    climate_factor: float,
    base_range_km: float,
) -> tuple[float, pd.DataFrame]:
    """
    Simulate battery State of Health (SOH %) and projected range over 0–10 years.
    Note: This is an illustrative degradation model because the dataset lacks BMS telemetry.
    """
    annual_calendar_loss = 0.014 * climate_factor
    annual_cycle_loss = (annual_km / 15000.0) * (0.006 + 0.008 * (fast_charge_pct / 100.0))
    total_annual_rate = annual_calendar_loss + annual_cycle_loss

    def soh_at(year: float) -> float:
        # Slight initial first-year stabilization + steady linear decay bounded at 60%
        if year <= 0:
            return 100.0
        soh = 100.0 - (1.2 + total_annual_rate * 100.0 * year)
        return float(np.clip(soh, 60.0, 100.0))

    current_soh = soh_at(age_years)
    years = list(range(0, 11))
    curve_df = pd.DataFrame({
        "Year": years,
        "Simulated SOH (%)": [round(soh_at(y), 2) for y in years],
        "Simulated Range (km)": [round(base_range_km * (soh_at(y) / 100.0), 1) for y in years],
    })
    return round(current_soh, 1), curve_df
