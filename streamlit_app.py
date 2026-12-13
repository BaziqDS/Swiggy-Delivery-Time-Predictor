from __future__ import annotations

import math
import random
from datetime import date, time

import folium
import matplotlib
import matplotlib.pyplot as plt
import streamlit as st
import streamlit_shadcn_ui as ui
from streamlit_folium import st_folium

from src.explainability.explainer import (
    CombinedExplanation,
    DeliveryExplainer,
    FEATURE_DISPLAY_NAMES,
)
from src.inference import (
    CITIES,
    DeliveryTimePredictor,
    Restaurant,
    derive_time_of_day,
    get_restaurants_by_city,
    haversine_km,
)

matplotlib.use("Agg")

st.set_page_config(
    page_title="Swiggy Delivery Time Predictor",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# shadcn/ui Zinc design tokens: hairline borders, Inter, no gradients, no glow.
ZINC_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

html, body, [class*="css"], .stMarkdown, button, input {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    color: #09090B;
}

/* No sidebar anywhere: hide the panel and its expand control. */
section[data-testid="stSidebar"],
div[data-testid="stSidebarCollapsedControl"],
button[data-testid="stExpandSidebarButton"],
div[data-testid="collapsedControl"] {
    display: none !important;
}

header[data-testid="stHeader"] {
    background: transparent;
    height: 0;
}
.block-container {
    padding-top: 1.1rem;
    padding-bottom: 2rem;
    padding-left: 2rem;
    padding-right: 2rem;
    max-width: 1440px;
}
div[data-testid="stVerticalBlockBorderWrapper"] {
    border: 1px solid #E4E4E7 !important;
    border-radius: 12px !important;
    background: #FFFFFF !important;
    box-shadow: 0 1px 2px rgba(9, 9, 11, 0.04);
}

/* Top bar */
.topbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 1rem;
    flex-wrap: wrap;
    padding-bottom: 0.9rem;
    margin-bottom: 1rem;
    border-bottom: 1px solid #E4E4E7;
}
.brand {
    display: flex;
    align-items: center;
    gap: 0.75rem;
}
.brand-logo {
    width: 34px;
    height: 34px;
    border-radius: 8px;
    background: #18181B;
    color: #FAFAFA;
    font-size: 0.8rem;
    font-weight: 700;
    display: flex;
    align-items: center;
    justify-content: center;
}
.brand-title {
    font-size: 1.2rem;
    font-weight: 600;
    letter-spacing: -0.02em;
    line-height: 1.2;
    color: #09090B;
}
.pill-row {
    display: flex;
    gap: 0.4rem;
    flex-wrap: wrap;
}
.pill {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    border: 1px solid #E4E4E7;
    border-radius: 999px;
    padding: 0.2rem 0.7rem;
    font-size: 0.75rem;
    font-weight: 500;
    color: #3F3F46;
    background: #FFFFFF;
    white-space: nowrap;
}
.pill b {
    color: #09090B;
    font-weight: 600;
}

/* Card headers */
.card-title {
    margin: 0 0 0.5rem 0;
    font-size: 0.95rem;
    font-weight: 600;
    color: #09090B;
    letter-spacing: -0.01em;
}

/* Field label for shadcn controls that only carry an aria label */
.field-label {
    font-size: 0.875rem;
    font-weight: 500;
    color: #09090B;
    line-height: 1.5;
    margin: 0.15rem 0 -0.25rem 0;
    padding-bottom: 0.1rem;
    white-space: nowrap;
}

/* High-contrast shadcn Zinc segmented controls */
div[data-testid="stButtonGroup"] {
    gap: 0.3rem;
}
div[data-testid="stButtonGroup"] button {
    border-radius: 7px !important;
    border: 1px solid #E4E4E7 !important;
    background-color: #FFFFFF !important;
    color: #3F3F46 !important;
    font-size: 0.8rem !important;
    font-weight: 500 !important;
    padding: 0.28rem 0.65rem !important;
    min-height: 2rem !important;
    transition: background-color 0.12s ease, border-color 0.12s ease, color 0.12s ease !important;
}
div[data-testid="stButtonGroup"] button:hover {
    background-color: #F4F4F5 !important;
    border-color: #D4D4D8 !important;
    color: #09090B !important;
}
div[data-testid="stButtonGroup"] button[kind="segmented_controlActive"],
div[data-testid="stButtonGroup"] button[aria-pressed="true"],
div[data-testid="stButtonGroup"] button[aria-checked="true"] {
    background-color: #18181B !important;
    border-color: #18181B !important;
    color: #FAFAFA !important;
    font-weight: 600 !important;
    box-shadow: 0 1px 2px rgba(9, 9, 11, 0.18) !important;
}
div[data-testid="stButtonGroup"] button[kind="segmented_controlActive"] p,
div[data-testid="stButtonGroup"] button[aria-pressed="true"] p,
div[data-testid="stButtonGroup"] button[aria-checked="true"] p {
    color: #FAFAFA !important;
}
div[data-testid="stWidgetLabel"] p {
    font-size: 0.85rem !important;
    font-weight: 500 !important;
    color: #09090B !important;
}

/* Map footer */
.coord-bar {
    font-size: 0.78rem;
    color: #71717A;
    display: flex;
    flex-wrap: wrap;
    gap: 0.3rem 1rem;
    line-height: 1.5;
    padding-top: 0.35rem;
}
.coord-bar b {
    color: #09090B;
    font-weight: 500;
}

/* ETA result block */
.eta-label {
    font-size: 0.8rem;
    font-weight: 500;
    color: #71717A;
}
.eta-value {
    font-size: 2.6rem;
    font-weight: 700;
    letter-spacing: -0.04em;
    line-height: 1.1;
    color: #09090B;
    margin-top: 0.15rem;
}
.eta-value span {
    font-size: 1.05rem;
    font-weight: 500;
    letter-spacing: 0;
    color: #71717A;
    margin-left: 0.2rem;
}
.eta-value.muted {
    color: #A1A1AA;
    font-size: 2rem;
}
.eta-hint {
    font-size: 0.8rem;
    color: #52525B;
    margin-top: 0.2rem;
    line-height: 1.45;
}
.stat-grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    border: 1px solid #E4E4E7;
    border-radius: 8px;
    margin: 0.8rem 0 0.4rem 0;
}
.stat-grid > div {
    padding: 0.5rem 0.7rem;
    border-left: 1px solid #E4E4E7;
    min-width: 0;
}
.stat-grid > div:first-child {
    border-left: none;
}
.stat-grid span {
    display: block;
    font-size: 0.72rem;
    color: #71717A;
    white-space: nowrap;
}
.stat-grid b {
    display: block;
    font-size: 0.9rem;
    font-weight: 600;
    color: #09090B;
    margin-top: 0.1rem;
    overflow-wrap: anywhere;
}

.empty-state {
    border: 1px dashed #D4D4D8;
    border-radius: 12px;
    padding: 1rem 1.2rem;
    font-size: 0.85rem;
    color: #71717A;
    background: #FAFAFA;
}
.empty-state b {
    color: #18181B;
    font-weight: 600;
}
.plain-box {
    background: #FAFAFA;
    border: 1px solid #E4E4E7;
    border-radius: 8px;
    padding: 0.9rem 1rem;
    font-size: 0.88rem;
    line-height: 1.55;
    color: #18181B;
    margin-bottom: 0.75rem;
}
</style>
"""
st.markdown(ZINC_CSS, unsafe_allow_html=True)

WEATHER_LABELS = {
    "sunny": "Sunny",
    "cloudy": "Cloudy",
    "fog": "Fog",
    "windy": "Windy",
    "sandstorms": "Sandstorms",
    "stormy": "Stormy",
}
TRAFFIC_LABELS = {
    "low": "Low",
    "medium": "Medium",
    "high": "High",
    "jam": "Jam",
}
ORDER_LABELS = {
    "meal": "Meal",
    "snack": "Snack",
    "drinks": "Drinks",
    "buffet": "Buffet",
}
VEHICLE_LABELS = {
    "motorcycle": "Motorcycle",
    "scooter": "Scooter",
    "electric_scooter": "Electric Scooter",
}
VEHICLE_COND_LABELS = {
    0: "0 Poor",
    1: "1 Fair",
    2: "2 Good",
}
CITY_TYPE_LABELS = {
    "metropolitian": "Metropolitan",
    "urban": "Urban",
    "semi-urban": "Semi-Urban",
}
HOUR_OPTIONS = list(range(24))


@st.cache_resource(show_spinner="Loading model artifacts...")
def load_predictor() -> DeliveryTimePredictor:
    return DeliveryTimePredictor()


@st.cache_resource(show_spinner="Loading SHAP and LIME explainer artifacts...")
def load_explainer() -> DeliveryExplainer:
    return DeliveryExplainer()


def random_dropoff_near(
    lat: float, lon: float, min_km: float = 2.0, max_km: float = 10.5
) -> tuple[float, float]:
    """Generate a realistic random delivery point within [min_km, max_km] of a restaurant."""
    dist_km = random.uniform(min_km, max_km)
    bearing = random.uniform(0.0, 2.0 * math.pi)
    dlat = (dist_km * math.cos(bearing)) / 111.0
    dlon = (dist_km * math.sin(bearing)) / (111.0 * math.cos(math.radians(lat)))
    return round(lat + dlat, 6), round(lon + dlon, 6)


def build_delivery_map(
    restaurant: Restaurant,
    delivery_coords: tuple[float, float] | None,
) -> folium.Map:
    m = folium.Map(
        location=[restaurant.lat, restaurant.lon],
        zoom_start=13,
        tiles="OpenStreetMap",
        control_scale=True,
    )

    folium.Circle(
        location=[restaurant.lat, restaurant.lon],
        radius=5000,
        color="#18181B",
        weight=1,
        opacity=0.32,
        fill=True,
        fill_color="#18181B",
        fill_opacity=0.04,
        dash_array="5 5",
        tooltip="5 km delivery radius",
    ).add_to(m)

    folium.Circle(
        location=[restaurant.lat, restaurant.lon],
        radius=10000,
        color="#71717A",
        weight=1,
        opacity=0.32,
        fill=False,
        dash_array="6 6",
        tooltip="10 km delivery radius",
    ).add_to(m)

    folium.Marker(
        location=[restaurant.lat, restaurant.lon],
        tooltip=f"{restaurant.name} ({restaurant.area})",
        popup=folium.Popup(
            f"<b>{restaurant.name}</b><br>{restaurant.area}, {restaurant.city_label}<br><i>{restaurant.cuisine}</i>",
            max_width=240,
        ),
        icon=folium.Icon(color="black", icon="utensils", prefix="fa"),
    ).add_to(m)

    if delivery_coords is not None:
        dist_km = haversine_km(
            restaurant.lat, restaurant.lon, delivery_coords[0], delivery_coords[1]
        )
        folium.Marker(
            location=[delivery_coords[0], delivery_coords[1]],
            tooltip=f"Drop-off ({dist_km:.2f} km)",
            popup=folium.Popup(
                f"<b>Delivery Drop-Off</b><br>Lat: {delivery_coords[0]:.5f}<br>Lon: {delivery_coords[1]:.5f}<br>Distance: {dist_km:.2f} km",
                max_width=220,
            ),
            icon=folium.Icon(color="blue", icon="home", prefix="fa"),
        ).add_to(m)

        folium.PolyLine(
            locations=[
                [restaurant.lat, restaurant.lon],
                [delivery_coords[0], delivery_coords[1]],
            ],
            color="#18181B",
            weight=2.5,
            opacity=0.82,
            dash_array="7 5",
            tooltip=f"Haversine distance: {dist_km:.2f} km",
        ).add_to(m)

    return m


def plot_attribution_chart(
    attributions: dict[str, float],
    title: str,
    xlabel: str,
    top_k: int = 8,
    rule_labels: dict[str, str] | None = None,
) -> plt.Figure:
    """Clean diverging horizontal bar chart matching the shadcn Zinc aesthetic."""
    ranked = sorted(attributions.items(), key=lambda kv: abs(kv[1]), reverse=True)[:top_k]
    ranked = list(reversed(ranked))

    labels = []
    values = []
    colors = []
    for feat, val in ranked:
        if rule_labels and feat in rule_labels:
            lbl = rule_labels[feat]
        else:
            lbl = FEATURE_DISPLAY_NAMES.get(feat, feat)
        labels.append(lbl)
        values.append(val)
        colors.append("#DC2626" if val >= 0 else "#2563EB")

    fig, ax = plt.subplots(figsize=(5.6, 3.2), dpi=130)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    bars = ax.barh(labels, values, color=colors, height=0.58, edgecolor="none", alpha=0.9)
    ax.axvline(0.0, color="#71717A", linewidth=0.9)
    ax.grid(axis="x", linestyle="--", linewidth=0.6, color="#E4E4E7", alpha=0.9)
    ax.set_axisbelow(True)

    max_abs = max((abs(v) for v in values), default=1.0)
    pad = max(max_abs * 0.34, 0.5)
    ax.set_xlim(-max_abs - pad, max_abs + pad)

    for bar, val in zip(bars, values):
        offset = max_abs * 0.04 + 0.05
        x_pos = val + offset if val >= 0 else val - offset
        ha = "left" if val >= 0 else "right"
        ax.text(
            x_pos,
            bar.get_y() + bar.get_height() / 2.0,
            f"{val:+.2f}",
            va="center",
            ha=ha,
            fontsize=8,
            color="#27272A",
            fontweight="normal",
        )

    ax.set_title(title, fontsize=9.5, fontweight="bold", color="#09090B", loc="left", pad=8)
    ax.set_xlabel(xlabel, fontsize=8, color="#71717A")
    ax.tick_params(axis="both", labelsize=8, colors="#3F3F46", length=0)
    for spine in ["top", "right", "left"]:
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color("#E4E4E7")

    fig.tight_layout()
    return fig


def init_state() -> None:
    defaults = {
        "active_city": "MUM",
        "active_restaurant_id": None,
        "delivery_coords": None,
        "last_clicked_raw": None,
        "prediction_result": None,
        "prediction_context": None,
        "explanation_result": None,
        "prediction_signature": None,
        "map_nonce": 0,
        "in_weather": "sunny",
        "in_city_type": "metropolitian",
        "in_traffic": "medium",
        "in_festival": False,
        "in_order_type": "meal",
        "in_multiple": 1,
        "in_order_date": date(2026, 3, 18),
        "in_order_hour": 19,
        "in_pickup_min": 10,
        "in_age": 30,
        "in_ratings": 4.7,
        "in_vehicle": "motorcycle",
        "in_vehicle_cond": 2,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def field_label(text: str) -> None:
    """Visible label above shadcn controls (toggle groups) that only render an aria label."""
    st.markdown(f'<div class="field-label">{text}</div>', unsafe_allow_html=True)


def clear_prediction() -> None:
    st.session_state.prediction_result = None
    st.session_state.explanation_result = None
    st.session_state.prediction_signature = None


def render_order_controls(selected_restaurant: Restaurant) -> None:
    """Order and environment inputs, laid out as a compact 2-column grid."""
    c1, c2 = st.columns(2, gap="medium")
    with c1:
        w_val = ui.select(
            "Weather",
            options=list(WEATHER_LABELS.keys()),
            value=st.session_state.in_weather,
            format_func=lambda k: WEATHER_LABELS[k],
            key="in_weather_select",
            width="stretch",
        )
        if w_val is not None:
            st.session_state.in_weather = w_val
    with c2:
        ct_val = ui.select(
            "City Area",
            options=list(CITY_TYPE_LABELS.keys()),
            value=st.session_state.in_city_type,
            format_func=lambda k: CITY_TYPE_LABELS[k],
            key=f"in_city_type_select_{selected_restaurant.id}",
            width="stretch",
        )
        if ct_val is not None:
            st.session_state.in_city_type = ct_val

    c3, c4 = st.columns(2, gap="medium")
    with c3:
        t_val = st.segmented_control(
            "Road Traffic",
            options=list(TRAFFIC_LABELS.keys()),
            default=st.session_state.in_traffic,
            selection_mode="single",
            format_func=lambda k: TRAFFIC_LABELS[k],
            key="in_traffic_toggle",
            width="stretch",
        )
        if t_val is not None:
            st.session_state.in_traffic = t_val
    with c4:
        o_val = st.segmented_control(
            "Order Type",
            options=list(ORDER_LABELS.keys()),
            default=st.session_state.in_order_type,
            selection_mode="single",
            format_func=lambda k: ORDER_LABELS[k],
            key="in_order_type_toggle",
            width="stretch",
        )
        if o_val is not None:
            st.session_state.in_order_type = o_val

    c5, c6 = st.columns(2, gap="medium", vertical_alignment="bottom")
    with c5:
        m_val = st.segmented_control(
            "Batched Deliveries",
            options=[0, 1, 2, 3],
            default=st.session_state.in_multiple,
            selection_mode="single",
            format_func=str,
            key="in_multiple_toggle",
            width="stretch",
        )
        if m_val is not None:
            st.session_state.in_multiple = int(m_val)
    with c6:
        st.session_state.in_festival = bool(
            ui.switch(
                "Festival Day",
                value=bool(st.session_state.in_festival),
                key="in_festival_switch",
            )
        )


def render_rider_controls() -> None:
    """Schedule, rider, and vehicle inputs, laid out as a compact 2-column grid."""
    c1, c2 = st.columns(2, gap="medium")
    with c1:
        d_val = ui.date_picker(
            label="Order Date",
            value=st.session_state.in_order_date,
            min_date=date(2026, 2, 1),
            max_date=date(2026, 4, 30),
            key="in_order_date_picker",
            width="stretch",
        )
        if isinstance(d_val, date):
            st.session_state.in_order_date = d_val
    with c2:
        h_val = ui.select(
            "Order Hour",
            options=HOUR_OPTIONS,
            value=st.session_state.in_order_hour,
            format_func=lambda h: f"{h:02d}:00",
            key="in_order_hour_select",
            width="stretch",
        )
        if h_val is not None:
            st.session_state.in_order_hour = int(h_val)

    c3, c4 = st.columns(2, gap="medium")
    with c3:
        st.session_state.in_age = int(
            ui.slider(
                "Rider Age",
                min_value=20,
                max_value=39,
                value=int(st.session_state.in_age),
                step=1,
                key="in_age_slider",
            )
        )
    with c4:
        st.session_state.in_ratings = float(
            ui.slider(
                "Rider Rating",
                min_value=2.5,
                max_value=5.0,
                value=float(st.session_state.in_ratings),
                step=0.1,
                key="in_ratings_slider",
            )
        )

    c5, c6 = st.columns(2, gap="medium")
    with c5:
        p_val = st.segmented_control(
            "Prep & Pickup Time",
            options=[5, 10, 15],
            default=int(st.session_state.in_pickup_min),
            selection_mode="single",
            format_func=lambda m: f"{m} min",
            key="in_pickup_toggle",
            width="stretch",
        )
        if p_val is not None:
            st.session_state.in_pickup_min = int(p_val)
    with c6:
        vc_val = st.segmented_control(
            "Vehicle Condition",
            options=[0, 1, 2],
            default=st.session_state.in_vehicle_cond,
            selection_mode="single",
            format_func=lambda k: VEHICLE_COND_LABELS[k],
            key="in_vehicle_cond_toggle",
            width="stretch",
        )
        if vc_val is not None:
            st.session_state.in_vehicle_cond = int(vc_val)

    v_val = ui.select(
        "Vehicle Type",
        options=list(VEHICLE_LABELS.keys()),
        value=st.session_state.in_vehicle,
        format_func=lambda k: VEHICLE_LABELS[k],
        key="in_vehicle_select",
        width="stretch",
    )
    if v_val is not None:
        st.session_state.in_vehicle = v_val


def render_feature_table(predictor: DeliveryTimePredictor, selected_restaurant: Restaurant) -> None:
    """Inspectable view of the 18 raw model input features for the current inputs."""
    if st.session_state.delivery_coords is None:
        ui.alert(
            title="No drop-off pin",
            variant="default",
            key="features_wait_alert",
            width="stretch",
        )
        return

    d_lat, d_lon = st.session_state.delivery_coords
    try:
        raw_df, _, _ = predictor.build_feature_row(
            age=st.session_state.in_age,
            ratings=st.session_state.in_ratings,
            weather=st.session_state.in_weather,
            traffic=st.session_state.in_traffic,
            vehicle_condition=st.session_state.in_vehicle_cond,
            type_of_order=st.session_state.in_order_type,
            type_of_vehicle=st.session_state.in_vehicle,
            multiple_deliveries=st.session_state.in_multiple,
            festival="yes" if st.session_state.in_festival else "no",
            city_type=st.session_state.in_city_type,
            city_name=selected_restaurant.city_code,
            order_date=st.session_state.in_order_date,
            order_time=time(st.session_state.in_order_hour, 0),
            pickup_time_minutes=st.session_state.in_pickup_min,
            restaurant_lat=selected_restaurant.lat,
            restaurant_lon=selected_restaurant.lon,
            delivery_lat=d_lat,
            delivery_lon=d_lon,
        )
    except ValueError as exc:
        ui.alert(
            title="Out-of-range location",
            description=str(exc),
            variant="destructive",
            key="features_invalid_alert",
            width="stretch",
        )
        return

    feat_rows = [
        {
            "Feature": col,
            "Value": f"{raw_df.iloc[0][col]:.2f}"
            if isinstance(raw_df.iloc[0][col], float)
            else str(raw_df.iloc[0][col]),
        }
        for col in raw_df.columns
    ]
    ui.table(
        feat_rows,
        columns=[
            ui.TableColumn("Feature", "Feature"),
            ui.TableColumn("Value", "Model Input", align="right"),
        ],
        max_height=300,
        key="features_table",
        width="stretch",
    )


def render_explanations(exp_result: CombinedExplanation) -> None:
    """Section 2 local explainability: SHAP, LIME, agreement, interpretation, limitations."""
    with st.container(border=True):
        st.markdown(
            """
            <div class="card-title">Explanations</div>
            """,
            unsafe_allow_html=True,
        )

        xai_tab = ui.tabs(
            options=["SHAP and LIME", "Agreement and Interpretation"],
            value="SHAP and LIME",
            key="xai_tabs",
            width="stretch",
        )

        if xai_tab == "SHAP and LIME":
            c_shap, c_lime = st.columns(2, gap="large")

            with c_shap:
                shap_fig = plot_attribution_chart(
                    exp_result.shap.feature_attributions,
                    title="SHAP",
                    xlabel="Contribution (min)",
                    top_k=8,
                )
                st.pyplot(shap_fig, width="stretch")
                plt.close(shap_fig)

                shap_diag_rows = [
                    {"Metric": "Output Scale", "Value": exp_result.shap.output_scale},
                    {"Metric": "SHAP Baseline (Expected Value)", "Value": f"{exp_result.shap.expected_value:.4f} min"},
                    {"Metric": "Reconstructed Model Output", "Value": f"{exp_result.shap.reconstructed_output:.4f} min"},
                    {"Metric": "Absolute Reconstruction Error", "Value": f"{exp_result.shap.abs_reconstruction_error:.2e} min"},
                ]
                ui.table(
                    shap_diag_rows,
                    columns=[
                        ui.TableColumn("Metric", "SHAP Diagnostic"),
                        ui.TableColumn("Value", "Value", align="right"),
                    ],
                    key="shap_diag_table",
                    width="stretch",
                )

            with c_lime:
                lime_fig = plot_attribution_chart(
                    exp_result.lime.feature_attributions,
                    title="LIME",
                    xlabel="Local weight (min)",
                    top_k=8,
                    rule_labels=exp_result.lime.feature_rules,
                )
                st.pyplot(lime_fig, width="stretch")
                plt.close(lime_fig)

                lime_diag_rows = [
                    {"Metric": "Output Scale", "Value": exp_result.shap.output_scale},
                    {"Metric": "Local Weighted Fidelity (R2)", "Value": f"{exp_result.lime.local_fidelity_r2:.4f}"},
                    {"Metric": "Black-Box Model Prediction", "Value": f"{exp_result.lime.black_box_prediction:.4f} min"},
                    {"Metric": "Local Surrogate Prediction", "Value": f"{exp_result.lime.local_surrogate_prediction:.4f} min"},
                ]
                ui.table(
                    lime_diag_rows,
                    columns=[
                        ui.TableColumn("Metric", "LIME Diagnostic"),
                        ui.TableColumn("Value", "Value", align="right"),
                    ],
                    key="lime_diag_table",
                    width="stretch",
                )
            return

        agr = exp_result.agreement
        col_agr, col_plain = st.columns([1.15, 1.0], gap="large")

        with col_agr:
            m_a1, m_a2 = st.columns(2, gap="small")
            with m_a1:
                ui.metric_card(
                    label="Top-3 Feature Agreement",
                    value=f"{agr.top3_agreement:.2f}",
                    delta=f"{len(agr.shared_top3)} of 3 shared",
                    variant="dashboard",
                    size="sm",
                    key="xai_top3_card",
                    width="stretch",
                )
            with m_a2:
                if agr.directional_agreement is not None:
                    dir_val = f"{agr.directional_agreement * 100:.0f}%"
                    dir_delta = f"{agr.same_direction_count} of {len(agr.shared_top3)} same sign"
                else:
                    dir_val = "N/A"
                    dir_delta = "0 shared features"
                ui.metric_card(
                    label="Directional Agreement",
                    value=dir_val,
                    delta=dir_delta,
                    variant="dashboard",
                    size="sm",
                    key="xai_dir_card",
                    width="stretch",
                )

            comp_rows = []
            for rank_idx in range(3):
                s_feat = agr.shap_top3[rank_idx]
                l_feat = agr.lime_top3[rank_idx]
                s_val = exp_result.shap.feature_attributions[s_feat]
                l_val = exp_result.lime.feature_attributions[l_feat]
                comp_rows.append(
                    {
                        "Rank": f"#{rank_idx + 1}",
                        "SHAP": f"{FEATURE_DISPLAY_NAMES.get(s_feat, s_feat)} ({s_val:+.2f})",
                        "LIME": f"{FEATURE_DISPLAY_NAMES.get(l_feat, l_feat)} ({l_val:+.2f})",
                    }
                )
            ui.table(
                comp_rows,
                columns=[
                    ui.TableColumn("Rank", "Rank"),
                    ui.TableColumn("SHAP", "SHAP Top-3 (min)"),
                    ui.TableColumn("LIME", "LIME Top-3 (min)"),
                ],
                key="top3_comp_table",
                width="stretch",
            )

        with col_plain:
            st.markdown(
                f'<div class="plain-box"><b>Interpretation</b><br><br>{exp_result.plain_language_summary}</div>',
                unsafe_allow_html=True,
            )
            ui.alert(
                title="Limitations",
                description=exp_result.limitations_note,
                variant="default",
                key="xai_limitations_alert",
                width="stretch",
            )


def main() -> None:
    init_state()
    predictor = load_predictor()
    explainer = load_explainer()

    # ==================================================================
    # TOP BAR (no sidebar anywhere)
    # ==================================================================
    st.markdown(
        """
        <div class="topbar">
            <div class="brand">
                <div class="brand-logo">SW</div>
                <div class="brand-title">Delivery Time Prediction</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_map, col_side = st.columns([1.3, 1.0], gap="medium")

    # ==================================================================
    # LEFT: Location card (city, restaurant, map, pin actions)
    # ==================================================================
    with col_map:
        with st.container(border=True):
            st.markdown(
                """
                <div class="card-title">Route</div>
                """,
                unsafe_allow_html=True,
            )

            sel_city, sel_rest = st.columns([1.0, 1.55], gap="medium")
            with sel_city:
                city_choice = ui.combobox(
                    "City",
                    options=list(CITIES.keys()),
                    value=st.session_state.active_city,
                    format_func=lambda code: f"{CITIES[code]} ({code})",
                    placeholder="Search city...",
                    clearable=False,
                    key="in_city_combobox",
                    width="stretch",
                )
            selected_city = city_choice or st.session_state.active_city
            st.session_state.active_city = selected_city

            city_restaurants = get_restaurants_by_city(selected_city)
            with sel_rest:
                rest_choice = ui.select(
                    "Restaurant",
                    options=city_restaurants,
                    index=0,
                    format_func=lambda r: f"{r.name} ({r.area})",
                    key=f"in_restaurant_select_{selected_city}",
                    width="stretch",
                )
            selected_restaurant: Restaurant = rest_choice or city_restaurants[0]

            if st.session_state.active_restaurant_id != selected_restaurant.id:
                st.session_state.active_restaurant_id = selected_restaurant.id
                st.session_state.in_city_type = selected_restaurant.default_city_type
                st.session_state.delivery_coords = None
                st.session_state.last_clicked_raw = None
                st.session_state.prediction_result = None
                st.session_state.prediction_context = None
                st.session_state.explanation_result = None
                st.session_state.map_nonce += 1

            delivery_map = build_delivery_map(
                restaurant=selected_restaurant,
                delivery_coords=st.session_state.delivery_coords,
            )
            map_state = st_folium(
                delivery_map,
                height=405,
                use_container_width=True,
                returned_objects=["last_clicked"],
                key=f"map_{selected_restaurant.id}_{st.session_state.map_nonce}",
            )

            if map_state and map_state.get("last_clicked"):
                clicked = (
                    round(float(map_state["last_clicked"]["lat"]), 6),
                    round(float(map_state["last_clicked"]["lng"]), 6),
                )
                if clicked != st.session_state.last_clicked_raw:
                    st.session_state.last_clicked_raw = clicked
                    st.session_state.delivery_coords = clicked
                    st.session_state.prediction_result = None
                    st.session_state.explanation_result = None
                    st.rerun()

            foot_info, foot_rand, foot_clear = st.columns(
                [2.6, 0.95, 0.7], gap="small", vertical_alignment="center"
            )
            with foot_info:
                origin = f"{selected_restaurant.lat:.4f}, {selected_restaurant.lon:.4f}"
                if st.session_state.delivery_coords is not None:
                    d_lat, d_lon = st.session_state.delivery_coords
                    dropoff = f"{d_lat:.4f}, {d_lon:.4f}"
                else:
                    dropoff = "not set"
                st.markdown(
                    f"""
                    <div class="coord-bar">
                        <span><b>{selected_restaurant.name}</b> ({selected_restaurant.area}) &middot; {selected_restaurant.cuisine}</span>
                        <span><b>Origin</b> {origin}</span>
                        <span><b>Drop-off</b> {dropoff}</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with foot_rand:
                random_clicked = ui.button(
                    "Random Pin",
                    variant="outline",
                    size="sm",
                    key="btn_random_pin",
                    width="stretch",
                )
            with foot_clear:
                clear_clicked = ui.button(
                    "Clear",
                    variant="ghost",
                    size="sm",
                    disabled=st.session_state.delivery_coords is None,
                    key="btn_clear_pin",
                    width="stretch",
                )

    if random_clicked:
        st.session_state.delivery_coords = random_dropoff_near(
            selected_restaurant.lat, selected_restaurant.lon
        )
        st.session_state.last_clicked_raw = None
        clear_prediction()
        st.session_state.map_nonce += 1
        st.rerun()

    if clear_clicked:
        st.session_state.delivery_coords = None
        st.session_state.last_clicked_raw = None
        clear_prediction()
        st.session_state.map_nonce += 1
        st.rerun()

    # ==================================================================
    # RIGHT: Result card (ETA + CTA) above the tabbed parameter card
    # ==================================================================
    with col_side:
        with st.container(border=True):
            eta_slot = st.container()
            predict_clicked = ui.button(
                "Predict & Explain",
                variant="default",
                size="default",
                key="btn_predict",
                width="stretch",
            )
            alert_slot = st.container()

        with st.container(border=True):
            st.markdown(
                """
                <div class="card-title">Conditions</div>
                """,
                unsafe_allow_html=True,
            )
            param_tab = ui.tabs(
                options=["Order", "Rider & Time"],
                value="Order",
                key="param_tabs",
                width="stretch",
            )
            if param_tab == "Order":
                render_order_controls(selected_restaurant)
            else:
                render_rider_controls()

    # Snapshot all active inputs so stale predictions are cleared whenever any control changes
    current_signature = (
        selected_restaurant.id,
        st.session_state.delivery_coords,
        st.session_state.in_weather,
        st.session_state.in_city_type,
        st.session_state.in_traffic,
        bool(st.session_state.in_festival),
        st.session_state.in_order_type,
        int(st.session_state.in_multiple),
        st.session_state.in_order_date.isoformat(),
        int(st.session_state.in_order_hour),
        int(st.session_state.in_pickup_min),
        int(st.session_state.in_age),
        round(float(st.session_state.in_ratings), 2),
        st.session_state.in_vehicle,
        int(st.session_state.in_vehicle_cond),
    )

    was_stale = False
    if (
        st.session_state.prediction_signature is not None
        and st.session_state.prediction_signature != current_signature
    ):
        clear_prediction()
        was_stale = True

    error_msg: str | None = None
    if predict_clicked:
        if st.session_state.delivery_coords is None:
            error_msg = "Set a drop-off pin first."
        else:
            d_lat, d_lon = st.session_state.delivery_coords
            try:
                with eta_slot:
                    with st.spinner("Predicting..."):
                        res = predictor.predict(
                            age=st.session_state.in_age,
                            ratings=st.session_state.in_ratings,
                            weather=st.session_state.in_weather,
                            traffic=st.session_state.in_traffic,
                            vehicle_condition=st.session_state.in_vehicle_cond,
                            type_of_order=st.session_state.in_order_type,
                            type_of_vehicle=st.session_state.in_vehicle,
                            multiple_deliveries=st.session_state.in_multiple,
                            festival="yes" if st.session_state.in_festival else "no",
                            city_type=st.session_state.in_city_type,
                            city_name=selected_restaurant.city_code,
                            order_date=st.session_state.in_order_date,
                            order_time=time(st.session_state.in_order_hour, 0),
                            pickup_time_minutes=st.session_state.in_pickup_min,
                            restaurant_lat=selected_restaurant.lat,
                            restaurant_lon=selected_restaurant.lon,
                            delivery_lat=d_lat,
                            delivery_lon=d_lon,
                        )
                        exp = explainer.explain(res.raw_features_df, num_samples=2000, random_state=42)

                st.session_state.prediction_result = res
                st.session_state.explanation_result = exp
                st.session_state.prediction_signature = current_signature
                st.session_state.prediction_context = {
                    "restaurant_name": selected_restaurant.name,
                    "city_label": selected_restaurant.city_label,
                }
                was_stale = False
                st.toast(f"Predicted delivery time: {res.predicted_minutes:.1f} min")
            except ValueError as exc:
                error_msg = str(exc)

    result = st.session_state.prediction_result
    exp_result: CombinedExplanation | None = st.session_state.explanation_result

    live_dist: float | None = None
    if st.session_state.delivery_coords is not None:
        live_dist = haversine_km(
            selected_restaurant.lat,
            selected_restaurant.lon,
            st.session_state.delivery_coords[0],
            st.session_state.delivery_coords[1],
        )

    day_name = st.session_state.in_order_date.strftime("%A")
    wknd_label = "Weekend" if day_name in {"Saturday", "Sunday"} else "Weekday"
    tod_label = derive_time_of_day(st.session_state.in_order_hour).replace("_", " ").title()

    # ------------------------------------------------------------------
    # Fill the ETA card now that the prediction state is final
    # ------------------------------------------------------------------
    if result is not None:
        eta_html = (
            f'<div class="eta-value">{result.predicted_minutes:.1f}<span>min</span></div>'
            f'<div class="eta-hint"><b>{result.eta_low_min:.1f}</b> to '
            f"<b>{result.eta_high_min:.1f}</b> min</div>"
        )
    elif live_dist is not None:
        hint = '<div class="eta-hint">Inputs changed</div>' if was_stale else ""
        eta_html = f'<div class="eta-value muted">Ready</div>{hint}'
    else:
        eta_html = '<div class="eta-value muted">No pin</div>'

    if exp_result is not None:
        third_label = "SHAP vs LIME Top-3"
        third_value = f"{len(exp_result.agreement.shared_top3)} of 3 shared"
    else:
        third_label = "Order window"
        third_value = f"{tod_label}, {st.session_state.in_order_hour:02d}:00"

    with eta_slot:
        st.markdown(
            f"""
            <div class="eta-label">ETA</div>
            {eta_html}
            <div class="stat-grid">
                <div><span>Distance</span><b>{f"{live_dist:.2f} km" if live_dist is not None else "Not set"}</b></div>
                <div><span>Day</span><b>{day_name[:3]} ({wknd_label})</b></div>
                <div><span>{third_label}</span><b>{third_value}</b></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with alert_slot:
        if error_msg is not None:
            ui.alert(
                title="Invalid input",
                description=error_msg,
                variant="destructive",
                key="alert_err",
                width="stretch",
            )
        elif result is not None and result.warnings:
            for idx, warn_text in enumerate(result.warnings):
                ui.alert(
                    title="Range notice",
                    description=warn_text,
                    variant="default",
                    key=f"alert_warn_{idx}",
                    width="stretch",
                )

    # ==================================================================
    # BOTTOM: Section 2 explainability once a prediction exists
    # ==================================================================
    if exp_result is not None:
        render_explanations(exp_result)
    else:
        st.markdown(
            """
            <div class="empty-state">
                SHAP and LIME appear here after a prediction.
            </div>
            """,
            unsafe_allow_html=True,
        )


if __name__ == "__main__":
    main()
