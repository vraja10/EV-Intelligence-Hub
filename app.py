from datetime import datetime
from pathlib import Path
import json

import altair as alt
import joblib
import pandas as pd
import streamlit as st

from utils.analytics import (
    BATTERY_TYPES,
    BODY_TYPES,
    CHARGE_PORTS,
    DRIVETRAINS,
    PRESETS,
    SEAT_OPTIONS,
    SEGMENTS,
    calculate_charging_costs,
    calculate_trip_plan,
    get_feature_importance_df,
    predict_with_uncertainty,
    simulate_battery_degradation,
)
from utils.pdf_report import generate_pdf_report

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "model.pkl"
META_PATH = ROOT / "models" / "model_metadata.json"
TEST_PRED_PATH = ROOT / "outputs" / "test_predictions.csv"

st.set_page_config(
    page_title="EV Intelligence Hub – Smart Range Prediction & Battery Analytics",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .hub-banner {
        background: linear-gradient(135deg, #0F172A 0%, #111827 60%, #064E3B 100%);
        border: 1px solid #1F2937;
        border-radius: 14px;
        padding: 1.25rem 1.5rem;
        margin-bottom: 1rem;
    }
    .hub-title {
        font-size: 1.75rem;
        font-weight: 700;
        color: #F9FAFB;
        margin: 0;
    }
    .hub-subtitle {
        color: #9CA3AF;
        margin-top: 0.35rem;
        font-size: 0.95rem;
    }
    div[data-testid="stMetric"] {
        background-color: #111827;
        border: 1px solid #1F2937;
        border-radius: 12px;
        padding: 0.85rem 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_artifacts():
    model = joblib.load(MODEL_PATH)
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    return model, meta


def render_sidebar_specs(meta: dict) -> tuple[str, dict, bool]:
    """Render sidebar navigation, vehicle specification inputs, About, and Guide tabs."""
    with st.sidebar:
        st.markdown("### ⚡ EV Intelligence Hub")
        module = st.radio(
            "Navigation",
            [
                "⚡ EV Range Prediction",
                "🗺️ EV Trip Planner",
                "💰 Charging Cost Calculator",
                "🔋 Battery Health Analytics",
                "⚖️ EV Comparison",
                "🧠 AI Prediction Insights",
                "📊 Model Evaluation",
                "📥 Reports & History",
            ],
            label_visibility="collapsed",
        )
        st.divider()

        tab_specs, tab_about, tab_guide = st.tabs(["⚙️ Specs", "ℹ️ About", "📖 Guide"])

        with tab_specs:
            preset_name = st.selectbox("Quick vehicle preset", list(PRESETS.keys()))
            defaults = PRESETS[preset_name]

            with st.expander("🔋 Battery & Charging", expanded=True):
                battery_capacity_kWh = st.number_input(
                    "Battery capacity (kWh)", 10.0, 200.0, float(defaults["battery_capacity_kWh"]), 1.0
                )
                efficiency_wh_per_km = st.number_input(
                    "Efficiency (Wh/km)", 50, 500, int(defaults["efficiency_wh_per_km"])
                )
                number_of_cells = st.number_input(
                    "Number of cells", 1, 1000, int(defaults["number_of_cells"])
                )
                battery_type = st.selectbox(
                    "Battery type", BATTERY_TYPES, index=BATTERY_TYPES.index(defaults["battery_type"])
                )
                fast_charging_power_kw_dc = st.number_input(
                    "Fast charging power (kW DC)", 10, 500, int(defaults["fast_charging_power_kw_dc"])
                )
                fast_charge_port = st.selectbox(
                    "Fast charge port", CHARGE_PORTS, index=CHARGE_PORTS.index(defaults["fast_charge_port"])
                )

            with st.expander("🏎️ Performance & Drivetrain", expanded=False):
                top_speed_kmh = st.number_input(
                    "Top speed (km/h)", 80, 350, int(defaults["top_speed_kmh"])
                )
                torque_nm = st.number_input(
                    "Torque (Nm)", 50, 2000, int(defaults["torque_nm"])
                )
                acceleration_0_100_s = st.number_input(
                    "0–100 km/h acceleration (s)", 1.0, 30.0, float(defaults["acceleration_0_100_s"]), 0.1
                )
                drivetrain = st.selectbox(
                    "Drivetrain", DRIVETRAINS, index=DRIVETRAINS.index(defaults["drivetrain"])
                )
                towing_capacity_kg = st.number_input(
                    "Towing capacity (kg)", 0, 5000, int(defaults["towing_capacity_kg"])
                )

            with st.expander("📐 Dimensions & Body", expanded=False):
                car_body_type = st.selectbox(
                    "Body type", BODY_TYPES, index=BODY_TYPES.index(defaults["car_body_type"])
                )
                segment = st.selectbox(
                    "Vehicle segment", SEGMENTS, index=SEGMENTS.index(defaults["segment"])
                )
                seats = st.selectbox(
                    "Seats", SEAT_OPTIONS, index=SEAT_OPTIONS.index(defaults["seats"])
                )
                length_mm = st.number_input("Length (mm)", 2500, 6000, int(defaults["length_mm"]))
                width_mm = st.number_input("Width (mm)", 1400, 2500, int(defaults["width_mm"]))
                height_mm = st.number_input("Height (mm)", 1200, 2500, int(defaults["height_mm"]))
                cargo_volume_l = st.number_input(
                    "Cargo volume (litres)", 100, 2000, int(defaults["cargo_volume_l"])
                )

            values = {
                "top_speed_kmh": top_speed_kmh,
                "battery_capacity_kWh": battery_capacity_kWh,
                "number_of_cells": number_of_cells,
                "torque_nm": torque_nm,
                "efficiency_wh_per_km": efficiency_wh_per_km,
                "acceleration_0_100_s": acceleration_0_100_s,
                "fast_charging_power_kw_dc": fast_charging_power_kw_dc,
                "towing_capacity_kg": towing_capacity_kg,
                "cargo_volume_l": cargo_volume_l,
                "seats": seats,
                "length_mm": length_mm,
                "width_mm": width_mm,
                "height_mm": height_mm,
                "battery_type": battery_type,
                "fast_charge_port": fast_charge_port,
                "drivetrain": drivetrain,
                "segment": segment,
                "car_body_type": car_body_type,
            }
            log_prediction = st.button("⚡ Predict & Save to History", type="primary", use_container_width=True)

        with tab_about:
            st.subheader("About This Project")
            st.write(
                "**EV Intelligence Hub** is an interactive ML analytics suite that estimates an "
                "electric vehicle's rated driving range and provides trip, cost, and battery analytics."
            )
            st.markdown(
                f"""
                - **Active model:** `{meta.get('model_name', 'N/A')}`
                - **Dataset rows:** `{meta.get('rows_used', 'N/A')}`
                - **Input features:** `{len(meta.get('features', []))}`
                - **Target:** `{meta.get('target', 'range_km')}`
                """
            )
            st.warning(
                "Predictions estimate rated range from vehicle specs. Trip, cost, and SOH analytics "
                "use user-provided inputs and transparent formulas rather than live telemetry."
            )

        with tab_guide:
            st.subheader("Why & How It Works")
            st.markdown(
                """
                **Why it was made:** To turn complex EV spec sheets into clear range, trip, and cost insights.

                **Why it is useful:** Helps buyers compare EVs, plan charging stops, and understand how battery capacity and efficiency shape range.

                **What EV battery range is:** The distance an EV travels on a full charge (km), driven by battery capacity (kWh), efficiency (Wh/km), aerodynamics, and drivetrain.

                **How we predict it:** `train_model.py` cleans the CSV, imputes missing values, one-hot encodes categories, compares Random Forest and Extra Trees on MAE/RMSE/$R^2$, and saves the best pipeline (`model.pkl`).
                """
            )

    return module, preset_name, values, log_prediction


def record_history(preset_name: str, values: dict, pred: dict) -> None:
    if "prediction_history" not in st.session_state:
        st.session_state["prediction_history"] = []
    entry = {
        "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "Preset": preset_name,
        "Battery (kWh)": values["battery_capacity_kWh"],
        "Efficiency (Wh/km)": values["efficiency_wh_per_km"],
        "Battery Type": values["battery_type"],
        "Drivetrain": values["drivetrain"],
        "Predicted Range (km)": round(pred["pred_km"], 1),
        "Predicted Range (mi)": round(pred["pred_mi"], 1),
    }
    st.session_state["prediction_history"].insert(0, entry)


def render_range_prediction(model, meta: dict, preset_name: str, values: dict, pred: dict) -> None:
    st.header("⚡ EV Range Prediction")
    theoretical_km = (values["battery_capacity_kWh"] * 1000.0) / max(values["efficiency_wh_per_km"], 1)
    charge_10_80_min = (values["battery_capacity_kWh"] * 0.70 / max(values["fast_charging_power_kw_dc"], 1)) * 60.0

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("ML Predicted Range", f"{pred['pred_km']:,.0f} km", f"{pred['pred_mi']:,.0f} miles")
    c2.metric("Theoretical (Cap / Eff)", f"{theoretical_km:,.0f} km", f"{pred['pred_km'] - theoretical_km:+.0f} km vs ML")
    c3.metric("Battery & Efficiency", f"{values['battery_capacity_kWh']:.0f} kWh", f"{values['efficiency_wh_per_km']} Wh/km")
    c4.metric("Est. 10–80% DC Charge", f"{charge_10_80_min:,.0f} min", f"{values['fast_charging_power_kw_dc']} kW")

    if pred["std_km"] is not None:
        st.info(
            f"**Ensemble Tree Spread ({pred['n_trees']} trees in {meta.get('model_name')}):** "
            f"10th–90th percentile = **{pred['p10_km']:,.0f} – {pred['p90_km']:,.0f} km** "
            f"(std dev: ±{pred['std_km']:,.1f} km). This reflects tree-ensemble variance on this input, not live trip uncertainty."
        )

    t1, t2 = st.tabs(["📊 Theoretical vs ML & Sensitivity", "📋 Active Vehicle Specs"])
    with t1:
        col_a, col_b = st.columns(2)
        with col_a:
            comp_df = pd.DataFrame({
                "Method": ["ML Predicted Range", "Theoretical (Cap / Eff)"],
                "Range (km)": [round(pred["pred_km"], 1), round(theoretical_km, 1)],
            })
            chart = (
                alt.Chart(comp_df)
                .mark_bar(cornerRadiusTopRight=6, cornerRadiusBottomRight=6)
                .encode(
                    x=alt.X("Range (km):Q", title="Range (km)"),
                    y=alt.Y("Method:N", sort="-x", title=""),
                    color=alt.Color("Method:N", scale=alt.Scale(range=["#00D4AA", "#38BDF8"]), legend=None),
                    tooltip=["Method", "Range (km)"],
                )
                .properties(height=200, title="ML Predicted vs Theoretical Range")
            )
            st.altair_chart(chart, use_container_width=True)

        with col_b:
            caps = list(range(30, 141, 10))
            sweep_df = pd.DataFrame([
                {
                    "Battery Capacity (kWh)": cap,
                    "ML Predicted Range (km)": predict_with_uncertainty(
                        model, meta["features"], {**values, "battery_capacity_kWh": float(cap)}
                    )["pred_km"],
                }
                for cap in caps
            ])
            line = (
                alt.Chart(sweep_df)
                .mark_line(point=True, color="#00D4AA")
                .encode(
                    x="Battery Capacity (kWh):Q",
                    y="ML Predicted Range (km):Q",
                    tooltip=["Battery Capacity (kWh)", alt.Tooltip("ML Predicted Range (km):Q", format=".1f")],
                )
                .properties(height=200, title="Range Sensitivity to Battery Capacity")
            )
            st.altair_chart(line, use_container_width=True)

    with t2:
        spec_df = pd.DataFrame([
            {"Specification": k.replace("_", " ").title(), "Value": str(v)}
            for k, v in values.items()
        ])
        st.dataframe(spec_df, use_container_width=True, hide_index=True)


def render_trip_planner(values: dict, pred: dict) -> None:
    st.header("🗺️ EV Trip Planner")
    st.caption("Estimate trip energy, battery usage, and charging stops from user-entered route distances (not live GPS/traffic data).")

    c1, c2 = st.columns(2)
    origin = c1.text_input("Starting point", "City Center")
    destination = c2.text_input("Destination", "Coastal Hub")

    c3, c4, c5, c6 = st.columns(4)
    distance_km = c3.number_input("Estimated trip distance (km)", 5.0, 3000.0, 420.0, 10.0)
    start_soc = c4.slider("Starting battery (%)", 10, 100, 90)
    reserve_soc = c5.slider("Minimum reserve (%)", 5, 30, 15)
    charger_kw = c6.number_input("Fast charger power (kW)", 20, 350, int(values["fast_charging_power_kw_dc"]))

    plan = calculate_trip_plan(
        distance_km=distance_km,
        battery_capacity_kWh=values["battery_capacity_kWh"],
        efficiency_wh_per_km=values["efficiency_wh_per_km"],
        predicted_range_km=pred["pred_km"],
        start_soc_pct=float(start_soc),
        reserve_soc_pct=float(reserve_soc),
        charger_power_kw=float(charger_kw),
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Est. Energy Needed", f"{plan['energy_needed_kwh']:.1f} kWh")
    m2.metric("Required Battery %", f"{plan['required_pct']:.0f}%")
    m3.metric("Estimated Stops", f"{plan['stops']}")
    m4.metric("Est. Charging Time", f"{plan['charge_minutes']:.0f} min")

    st.markdown(
        f"""
        **Route Summary ({origin} → {destination}, {distance_km:.0f} km)**
        - Usable starting range (from {start_soc}% down to {reserve_soc}% reserve): **{plan['usable_start_range_km']:.0f} km**
        - Estimated energy to add en route: **{plan['charge_energy_kwh']:.1f} kWh**
        - Estimated arrival battery level: **{plan['arrival_soc_pct']:.0f}%**
        """
    )
    if plan["stops"] == 0:
        st.success("Estimated single-charge trip: no charging stop required under rated conditions.")
    else:
        st.warning(f"Estimated **{plan['stops']}** fast-charging stop(s) needed based on rated efficiency and user distance.")


def render_charging_cost(values: dict) -> None:
    st.header("💰 Charging Cost Calculator")
    st.caption("Calculate EV charging expenses and compare them against a user-defined petrol vehicle.")

    c1, c2, c3 = st.columns(3)
    currency = c1.selectbox("Currency", ["$", "₹", "€", "£"])
    elec_price = c2.number_input(f"Electricity price ({currency}/kWh)", 0.01, 100.0, 0.18, 0.01)
    monthly_km = c3.number_input("Monthly driving distance (km)", 50.0, 10000.0, 1200.0, 50.0)

    c4, c5 = st.columns(2)
    petrol_price = c4.number_input(f"Petrol price ({currency}/litre)", 0.10, 500.0, 1.60, 0.05)
    petrol_km_per_l = c5.number_input("Petrol car fuel economy (km/litre)", 3.0, 40.0, 14.0, 0.5)

    costs = calculate_charging_costs(
        battery_capacity_kWh=values["battery_capacity_kWh"],
        efficiency_wh_per_km=values["efficiency_wh_per_km"],
        electricity_price=elec_price,
        monthly_km=monthly_km,
        petrol_price_per_l=petrol_price,
        petrol_km_per_l=petrol_km_per_l,
    )
    st.session_state["last_cost_summary"] = (currency, costs)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Full Charge Cost", f"{currency}{costs['full_charge_cost']:,.2f}")
    m2.metric("EV Cost / 100 km", f"{currency}{costs['ev_cost_per_100km']:,.2f}")
    m3.metric("EV Monthly Cost", f"{currency}{costs['ev_monthly_cost']:,.2f}")
    m4.metric("Est. Yearly Savings vs Petrol", f"{currency}{costs['yearly_savings']:,.2f}")

    comp_df = pd.DataFrame({
        "Powertrain": ["Electric Vehicle", "Petrol Vehicle"],
        "Cost per 100 km": [round(costs["ev_cost_per_100km"], 2), round(costs["petrol_cost_per_100km"], 2)],
        "Yearly Cost": [round(costs["ev_yearly_cost"], 2), round(costs["petrol_yearly_cost"], 2)],
    })
    chart = (
        alt.Chart(comp_df)
        .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6)
        .encode(
            x="Powertrain:N",
            y=alt.Y("Yearly Cost:Q", title=f"Yearly Fuel/Energy Cost ({currency})"),
            color=alt.Color("Powertrain:N", scale=alt.Scale(range=["#00D4AA", "#F97316"]), legend=None),
            tooltip=["Powertrain", "Cost per 100 km", "Yearly Cost"],
        )
        .properties(height=280, title="Annual Running Cost Comparison (EV vs Petrol)")
    )
    st.altair_chart(chart, use_container_width=True)


def render_battery_health(pred: dict) -> None:
    st.header("🔋 Battery Health Analytics")
    st.warning(
        "Simulated Battery Health Model: Actual vehicle BMS telemetry is not included in the dataset. "
        "Values below are illustrative simulations based on your age and usage inputs."
    )

    c1, c2, c3, c4 = st.columns(4)
    age_years = c1.slider("Battery age (years)", 0.0, 10.0, 3.0, 0.5)
    annual_km = c2.number_input("Annual distance (km)", 2000, 80000, 15000, 1000)
    fast_charge_pct = c3.slider("DC fast charging share (%)", 0, 100, 25)
    climate = c4.selectbox("Operating climate", ["Mild (1.0x)", "Warm/Cold Extremes (1.25x)"])
    climate_factor = 1.25 if "1.25" in climate else 1.0

    soh, curve_df = simulate_battery_degradation(
        age_years=age_years,
        annual_km=float(annual_km),
        fast_charge_pct=float(fast_charge_pct),
        climate_factor=climate_factor,
        base_range_km=pred["pred_km"],
    )
    sim_range = pred["pred_km"] * (soh / 100.0)
    status = "Healthy" if soh >= 85 else ("Moderate Wear" if soh >= 75 else "Degraded")

    m1, m2, m3 = st.columns(3)
    m1.metric("Simulated State of Health", f"{soh:.1f}%", status)
    m2.metric("Simulated Current Range", f"{sim_range:,.0f} km", f"{sim_range - pred['pred_km']:,.0f} km vs new")
    m3.metric("Baseline New Range (ML)", f"{pred['pred_km']:,.0f} km")

    chart = (
        alt.Chart(curve_df)
        .mark_line(point=True, color="#38BDF8")
        .encode(
            x="Year:O",
            y=alt.Y("Simulated SOH (%):Q", scale=alt.Scale(domain=[60, 102])),
            tooltip=["Year", "Simulated SOH (%)", "Simulated Range (km)"],
        )
        .properties(height=280, title="Simulated 10-Year Battery SOH Trajectory")
    )
    st.altair_chart(chart, use_container_width=True)

    with st.expander("🛠️ Battery Maintenance Suggestions", expanded=True):
        st.markdown(
            """
            - Keep daily charging between **20% and 80%** for NMC/Lithium-ion packs when full range is not needed.
            - Prefer **AC Level 2 charging** for routine overnight top-ups; reserve high-power DC fast charging for long trips.
            - Avoid leaving the vehicle parked at 100% or near 0% in extreme heat for extended periods.
            """
        )


def render_ev_comparison(model, meta: dict) -> None:
    st.header("⚖️ EV Comparison")
    st.caption("Compare up to 3 EV configurations side-by-side using the trained ML range model.")

    num_configs = st.radio("Configurations to compare", [2, 3], horizontal=True)
    preset_keys = list(PRESETS.keys())
    elec_price = st.number_input("Electricity price for cost comparison ($/kWh)", 0.01, 10.0, 0.18, 0.01)

    cols = st.columns(num_configs)
    configs = []
    default_picks = ["Compact City EV", "Mid-Size Family SUV", "Long-Range Executive Sedan"]

    for i, col in enumerate(cols):
        with col:
            st.subheader(f"EV {chr(65 + i)}")
            base_name = st.selectbox(f"Preset {chr(65 + i)}", preset_keys, index=preset_keys.index(default_picks[i]), key=f"cmp_p_{i}")
            cfg = dict(PRESETS[base_name])
            cfg["battery_capacity_kWh"] = st.number_input("Battery (kWh)", 10.0, 200.0, float(cfg["battery_capacity_kWh"]), 1.0, key=f"cmp_bat_{i}")
            cfg["efficiency_wh_per_km"] = st.number_input("Efficiency (Wh/km)", 50, 500, int(cfg["efficiency_wh_per_km"]), key=f"cmp_eff_{i}")
            cfg["fast_charging_power_kw_dc"] = st.number_input("DC Charge (kW)", 10, 500, int(cfg["fast_charging_power_kw_dc"]), key=f"cmp_dc_{i}")
            pred = predict_with_uncertainty(model, meta["features"], cfg)
            charge_min = (cfg["battery_capacity_kWh"] * 0.70 / max(cfg["fast_charging_power_kw_dc"], 1)) * 60.0
            cost_100 = (cfg["efficiency_wh_per_km"] / 1000.0) * 100.0 * elec_price
            configs.append({
                "Configuration": f"EV {chr(65 + i)} ({base_name})",
                "Battery (kWh)": cfg["battery_capacity_kWh"],
                "ML Range (km)": round(pred["pred_km"], 1),
                "Efficiency (Wh/km)": cfg["efficiency_wh_per_km"],
                "10–80% Charge (min)": round(charge_min, 1),
                "Est. Cost / 100 km ($)": round(cost_100, 2),
            })

    cmp_df = pd.DataFrame(configs)
    st.dataframe(cmp_df, use_container_width=True, hide_index=True)

    chart = (
        alt.Chart(cmp_df)
        .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6)
        .encode(
            x="Configuration:N",
            y="ML Range (km):Q",
            color=alt.Color("Configuration:N", legend=None),
            tooltip=list(cmp_df.columns),
        )
        .properties(height=280, title="ML Predicted Range Comparison")
    )
    st.altair_chart(chart, use_container_width=True)


def render_ai_insights(model, meta: dict, values: dict) -> None:
    st.header("🧠 AI Prediction Insights")
    imp_df = get_feature_importance_df(model, top_n=10)

    c1, c2 = st.columns(2)
    with c1:
        st.subheader(f"Top Feature Importances ({meta.get('model_name', 'Tree Ensemble')})")
        if not imp_df.empty:
            chart = (
                alt.Chart(imp_df)
                .mark_bar(color="#00D4AA", cornerRadiusTopRight=5, cornerRadiusBottomRight=5)
                .encode(
                    x="Importance:Q",
                    y=alt.Y("Feature:N", sort="-x", title=""),
                    tooltip=["Feature", alt.Tooltip("Importance:Q", format=".4f")],
                )
                .properties(height=320)
            )
            st.altair_chart(chart, use_container_width=True)
        else:
            st.info("Feature importances are not exposed by the active model.")

    with c2:
        st.subheader("Why Predicted Range Changes")
        st.markdown(
            """
            - **Battery capacity (kWh):** Larger packs store more energy, directly increasing predicted range.
            - **Energy efficiency (Wh/km):** Lower Wh/km means less energy consumed per kilometre, raising range.
            - **Body size, drivetrain & speed:** Heavier/taller SUVs and AWD powertrains often show higher consumption, reducing range compared to streamlined sedans.
            """
        )
        st.subheader("Practical Efficiency Tips")
        st.markdown(
            """
            - Moderate highway cruising speed (aerodynamic drag grows with speed squared).
            - Maintain proper tyre pressure and minimize unnecessary roof racks or cargo weight.
            - Pre-condition the cabin while plugged in before winter or summer trips.
            """
        )

    st.warning(
        "**Model Limitations:** Trained on vehicle specification sheets (not live telemetry). "
        "It cannot observe weather, road grade, traffic, driving aggression, or battery aging."
    )


def render_model_evaluation(model, meta: dict) -> None:
    st.header("📊 Model Evaluation")
    m1, m2, m3 = st.columns(3)
    m1.metric("Selected Model", str(meta.get("model_name", "N/A")))
    m2.metric("Dataset Rows Used", str(meta.get("rows_used", "N/A")))
    m3.metric("Dataset Source", "Synthetic Demo" if "synthetic" in meta.get("dataset_source", "").lower() else "Kaggle EV Dataset")

    metrics_df = pd.DataFrame(meta.get("metrics", []))
    if not metrics_df.empty:
        st.subheader("Holdout Test Metrics")
        st.dataframe(metrics_df, use_container_width=True, hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Actual vs Predicted Range (Test Split)")
        if TEST_PRED_PATH.exists():
            tp_df = pd.read_csv(TEST_PRED_PATH)
            scatter = (
                alt.Chart(tp_df)
                .mark_circle(size=70, color="#38BDF8", opacity=0.8)
                .encode(
                    x=alt.X("actual_range_km:Q", title="Actual Range (km)"),
                    y=alt.Y("predicted_range_km:Q", title="Predicted Range (km)"),
                    tooltip=["actual_range_km", "predicted_range_km"],
                )
                .properties(height=300)
            )
            st.altair_chart(scatter, use_container_width=True)
        else:
            st.info("Run `python train_model.py` to generate `outputs/test_predictions.csv` for the Actual vs Predicted plot.")

    with c2:
        st.subheader("Feature Importance")
        imp_df = get_feature_importance_df(model, top_n=10)
        if not imp_df.empty:
            bar = (
                alt.Chart(imp_df)
                .mark_bar(color="#00D4AA")
                .encode(
                    x="Importance:Q",
                    y=alt.Y("Feature:N", sort="-x", title=""),
                    tooltip=["Feature", alt.Tooltip("Importance:Q", format=".4f")],
                )
                .properties(height=300)
            )
            st.altair_chart(bar, use_container_width=True)


def render_reports_history(meta: dict, preset_name: str, values: dict, pred: dict) -> None:
    st.header("📥 Reports & Prediction History")
    history = st.session_state.get("prediction_history", [])
    hist_df = pd.DataFrame(history) if history else pd.DataFrame([
        {
            "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "Preset": preset_name,
            "Battery (kWh)": values["battery_capacity_kWh"],
            "Efficiency (Wh/km)": values["efficiency_wh_per_km"],
            "Battery Type": values["battery_type"],
            "Drivetrain": values["drivetrain"],
            "Predicted Range (km)": round(pred["pred_km"], 1),
            "Predicted Range (mi)": round(pred["pred_mi"], 1),
        }
    ])

    c1, c2 = st.columns(2)
    with c1:
        st.download_button(
            "⬇️ Download Prediction History (CSV)",
            data=hist_df.to_csv(index=False).encode("utf-8"),
            file_name="ev_range_predictions.csv",
            mime="text/csv",
            use_container_width=True,
        )

    with c2:
        cost_info = st.session_state.get("last_cost_summary")
        cost_lines = (
            [
                f"Full Charge Cost: {cost_info[0]}{cost_info[1]['full_charge_cost']:.2f}",
                f"EV Cost per 100 km: {cost_info[0]}{cost_info[1]['ev_cost_per_100km']:.2f}",
                f"Yearly Savings vs Petrol: {cost_info[0]}{cost_info[1]['yearly_savings']:.2f}",
            ]
            if cost_info
            else ["Open the Charging Cost Calculator tab to populate custom electricity/petrol cost figures."]
        )
        pdf_bytes = generate_pdf_report(
            "EV Intelligence Hub - Range & Analytics Report",
            [
                ("Prediction Summary", [
                    f"Configuration Preset: {preset_name}",
                    f"ML Predicted Range: {pred['pred_km']:.1f} km ({pred['pred_mi']:.1f} miles)",
                    f"Active Model: {meta.get('model_name', 'N/A')} | Dataset: {meta.get('dataset_source', 'N/A')}",
                ]),
                ("Vehicle Specifications", [
                    f"Battery Capacity: {values['battery_capacity_kWh']} kWh | Type: {values['battery_type']}",
                    f"Efficiency: {values['efficiency_wh_per_km']} Wh/km | Fast Charge: {values['fast_charging_power_kw_dc']} kW",
                    f"Drivetrain: {values['drivetrain']} | Body: {values['car_body_type']} | Segment: {values['segment']}",
                ]),
                ("Charging Cost Summary", cost_lines),
                ("Model Insights & Limitations", [
                    "Predictions reflect rated driving range from static vehicle specifications.",
                    "Actual range varies with speed, temperature, terrain, HVAC usage, and battery SOH.",
                ]),
            ],
        )
        st.download_button(
            "📄 Download PDF Report",
            data=pdf_bytes,
            file_name="ev_intelligence_report.pdf",
            mime="application/pdf",
            use_container_width=True,
        )

    st.subheader("Session Prediction History")
    st.dataframe(hist_df, use_container_width=True, hide_index=True)


def main() -> None:
    st.markdown(
        """
        <div class="hub-banner">
            <p class="hub-title">⚡ EV Intelligence Hub</p>
            <p class="hub-subtitle">Smart Range Prediction &amp; Battery Analytics — Powered by Scikit-learn &amp; Streamlit</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not MODEL_PATH.exists() or not META_PATH.exists():
        st.error("Model artifacts not found (`models/model.pkl` or `models/model_metadata.json`). Run `python train_model.py` first.")
        st.stop()

    try:
        model, meta = load_artifacts()
    except Exception as exc:
        st.error(f"Failed to load model artifacts: {exc}")
        st.stop()

    if "synthetic demo" in meta.get("dataset_source", "").lower():
        st.info(
            "Demo mode: trained on clearly labelled synthetic sample data. "
            "Add `data/electric_vehicles_spec_2025.csv` and run `python train_model.py` for real-world dataset results."
        )
    else:
        st.success(f"Active dataset: {meta.get('dataset_source')} | Rows used: {meta.get('rows_used')}")

    module, preset_name, values, log_prediction = render_sidebar_specs(meta)
    pred = predict_with_uncertainty(model, meta["features"], values)

    if log_prediction:
        record_history(preset_name, values, pred)
        st.toast("Prediction saved to session history.", icon="✅")

    if module == "⚡ EV Range Prediction":
        render_range_prediction(model, meta, preset_name, values, pred)
    elif module == "🗺️ EV Trip Planner":
        render_trip_planner(values, pred)
    elif module == "💰 Charging Cost Calculator":
        render_charging_cost(values)
    elif module == "🔋 Battery Health Analytics":
        render_battery_health(pred)
    elif module == "⚖️ EV Comparison":
        render_ev_comparison(model, meta)
    elif module == "🧠 AI Prediction Insights":
        render_ai_insights(model, meta, values)
    elif module == "📊 Model Evaluation":
        render_model_evaluation(model, meta)
    elif module == "📥 Reports & History":
        render_reports_history(meta, preset_name, values, pred)


if __name__ == "__main__":
    main()
