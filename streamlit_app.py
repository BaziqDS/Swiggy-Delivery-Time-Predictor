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
    initial_sidebar_state="expanded",
)

DASHBOARDBLOCKS_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    color: #09090B;
}
header[data-testid="stHeader"] {
    background: transparent;
    height: 2.2rem;
}
.block-container {
    padding-top: 1.15rem;
    padding-bottom: 1.5rem;
    padding-left: 1.75rem;
    padding-right: 1.75rem;
    max-width: 1440px;
}
section[data-testid="stSidebar"] {
    background-color: #FAFAFA;
    border-right: 1px solid #E4E4E7;
    width: 345px !important;
}
section[data-testid="stSidebar"] > div {
    padding-top: 1rem;
    padding-left: 1rem;
    padding-right: 1rem;
}
div[data-testid="stVerticalBlockBorderWrapper"] {
    border: 1px solid #E4E4E7 !important;
    border-radius: 10px !important;
    background: #FFFFFF !important;
    box-shadow: 0 1px 2px rgba(9, 9, 11, 0.03);
}
.sb-brand {
    display: flex;
    align-items: center;
    gap: 0.6rem;
    padding-bottom: 0.65rem;
    border-bottom: 1px solid #E4E4E7;
    margin-bottom: 0.75rem;
}
.sb-logo {
    width: 30px;
    height: 30px;
    border-radius: 7px;
    background: #18181B;
    color: #FAFAFA;
    font-size: 0.8rem;
    font-weight: 700;
    display: flex;
    align-items: center;
    justify-content: center;
    letter-spacing: -0.02em;
}
.sb-title {
    font-size: 0.92rem;
    font-weight: 600;
    color: #09090B;
    line-height: 1.15;
}
.sb-sub {
    font-size: 0.74rem;
    color: #71717A;
}
.sb-field-label {
    font-size: 0.8rem;
    font-weight: 500;
    color: #09090B;
    margin-top: 0.35rem;
    margin-bottom: -0.55rem;
}
.page-heading {
    margin: 0.15rem 0 0 0;
    font-size: 1.45rem;
    font-weight: 600;
    letter-spacing: -0.025em;
    color: #09090B;
    line-height: 1.2;
}
.card-header-title {
    margin: 0;
    font-size: 0.95rem;
    font-weight: 600;
    color: #09090B;
    letter-spacing: -0.01em;
}
.card-header-desc {
    margin: 0.15rem 0 0.55rem 0;
    font-size: 0.8rem;
    color: #71717A;
}
.coord-bar {
    font-size: 0.78rem;
    color: #71717A;
    margin-top: 0.4rem;
    display: flex;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 0.5rem;
}
.coord-bar b {
    color: #09090B;
    font-weight: 500;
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
st.markdown(DASHBOARDBLOCKS_CSS, unsafe_allow_html=True)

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
    pad = max(max_abs * 0.22, 0.35)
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


def main() -> None:
    init_state()
    predictor = load_predictor()
    explainer = load_explainer()

    # ==================================================================
    # SIDEBAR: Dashboard Configuration Controls
    # ==================================================================
    with st.sidebar:
        st.markdown(
            """
            <div class="sb-brand">
                <div class="sb-logo">SW</div>
                <div>
                    <div class="sb-title">Swiggy ETA</div>
                    <div class="sb-sub">Explainable Delivery ML</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        city_choice = ui.combobox(
            "City",
            options=list(CITIES.keys()),
            value=st.session_state.active_city,
            format_func=lambda code: f"{CITIES[code]} ({code})",
            placeholder="Search city...",
            clearable=False,
            key="sb_city",
            width="stretch",
        )
        selected_city = city_choice or st.session_state.active_city
        st.session_state.active_city = selected_city

        city_restaurants = get_restaurants_by_city(selected_city)
        rest_choice = ui.select(
            "Restaurant",
            options=city_restaurants,
            index=0,
            format_func=lambda r: f"{r.name} ({r.area})",
            key=f"sb_restaurant_{selected_city}",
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

        ui.separator(key="sb_sep_1")

        sb_tab = ui.tabs(
            options=["Conditions", "Rider & Time"],
            value="Conditions",
            key="sb_tabs",
            width="stretch",
        )

        if sb_tab == "Conditions":
            w_val = ui.select(
                "Weather",
                options=list(WEATHER_LABELS.keys()),
                value=st.session_state.in_weather,
                format_func=lambda k: WEATHER_LABELS[k],
                key="sb_weather",
                width="stretch",
            )
            if w_val is not None:
                st.session_state.in_weather = w_val

            ct_val = ui.select(
                "City Area",
                options=list(CITY_TYPE_LABELS.keys()),
                value=st.session_state.in_city_type,
                format_func=lambda k: CITY_TYPE_LABELS[k],
                key=f"sb_city_type_{selected_restaurant.id}",
                width="stretch",
            )
            if ct_val is not None:
                st.session_state.in_city_type = ct_val

            st.markdown('<div class="sb-field-label">Road Traffic</div>', unsafe_allow_html=True)
            t_val = ui.toggle_group(
                options=list(TRAFFIC_LABELS.keys()),
                value=st.session_state.in_traffic,
                selection_mode="single",
                format_func=lambda k: TRAFFIC_LABELS[k],
                label="Road Traffic",
                variant="outline",
                size="sm",
                key="sb_traffic",
                width="stretch",
            )
            if t_val is not None:
                st.session_state.in_traffic = t_val

            st.markdown('<div class="sb-field-label">Order Type</div>', unsafe_allow_html=True)
            o_val = ui.toggle_group(
                options=list(ORDER_LABELS.keys()),
                value=st.session_state.in_order_type,
                selection_mode="single",
                format_func=lambda k: ORDER_LABELS[k],
                label="Order Type",
                variant="outline",
                size="sm",
                key="sb_order_type",
                width="stretch",
            )
            if o_val is not None:
                st.session_state.in_order_type = o_val

            st.markdown('<div class="sb-field-label">Batched Deliveries</div>', unsafe_allow_html=True)
            m_val = ui.toggle_group(
                options=[0, 1, 2, 3],
                value=st.session_state.in_multiple,
                selection_mode="single",
                format_func=str,
                label="Batched Deliveries",
                variant="outline",
                size="sm",
                key="sb_multiple",
                width="stretch",
            )
            if m_val is not None:
                st.session_state.in_multiple = int(m_val)

            st.session_state.in_festival = ui.switch(
                "Festival Day",
                value=bool(st.session_state.in_festival),
                key="sb_festival",
            )

        else:
            d_val = ui.date_picker(
                label="Order Date (Feb to Apr)",
                value=st.session_state.in_order_date,
                min_date=date(2026, 2, 1),
                max_date=date(2026, 4, 30),
                key="sb_order_date",
                width="stretch",
            )
            if isinstance(d_val, date):
                st.session_state.in_order_date = d_val

            h_val = ui.select(
                "Order Hour",
                options=HOUR_OPTIONS,
                value=st.session_state.in_order_hour,
                format_func=lambda h: f"{h:02d}:00",
                key="sb_order_hour",
                width="stretch",
            )
            if h_val is not None:
                st.session_state.in_order_hour = int(h_val)

            st.markdown('<div class="sb-field-label">Prep & Pickup Time</div>', unsafe_allow_html=True)
            p_val = ui.toggle_group(
                options=[5, 10, 15],
                value=int(st.session_state.in_pickup_min),
                selection_mode="single",
                format_func=lambda m: f"{m} min",
                label="Prep & Pickup Time",
                variant="outline",
                size="sm",
                key="sb_pickup_min",
                width="stretch",
            )
            if p_val is not None:
                st.session_state.in_pickup_min = int(p_val)
            st.session_state.in_age = int(
                ui.slider(
                    "Rider Age",
                    min_value=20,
                    max_value=39,
                    value=int(st.session_state.in_age),
                    step=1,
                    key="sb_age",
                )
            )
            st.session_state.in_ratings = float(
                ui.slider(
                    "Rider Rating",
                    min_value=2.5,
                    max_value=5.0,
                    value=float(st.session_state.in_ratings),
                    step=0.1,
                    key="sb_ratings",
                )
            )

            v_val = ui.select(
                "Vehicle Type",
                options=list(VEHICLE_LABELS.keys()),
                value=st.session_state.in_vehicle,
                format_func=lambda k: VEHICLE_LABELS[k],
                key="sb_vehicle",
                width="stretch",
            )
            if v_val is not None:
                st.session_state.in_vehicle = v_val

            st.markdown('<div class="sb-field-label">Vehicle Condition</div>', unsafe_allow_html=True)
            vc_val = ui.toggle_group(
                options=[0, 1, 2],
                value=st.session_state.in_vehicle_cond,
                selection_mode="single",
                format_func=lambda k: VEHICLE_COND_LABELS[k],
                label="Vehicle Condition",
                variant="outline",
                size="sm",
                key="sb_vehicle_cond",
                width="stretch",
            )
            if vc_val is not None:
                st.session_state.in_vehicle_cond = int(vc_val)

    # ==================================================================
    # MAIN WORKSPACE: Top Bar + 4-Card KPI Strip + Map & Inspector Grid
    # ==================================================================
    top_left, top_actions = st.columns([1.4, 1.0], vertical_alignment="bottom")
    with top_left:
        ui.breadcrumb(
            [
                ui.BreadcrumbItem("Dashboard"),
                ui.BreadcrumbItem("Explainable Delivery Predictor", current=True),
            ],
            key="main_breadcrumb",
        )
        st.markdown('<h1 class="page-heading">Delivery Time Prediction</h1>', unsafe_allow_html=True)

    with top_actions:
        act_1, act_2, act_3 = st.columns([1.0, 0.72, 1.35], gap="small")
        with act_1:
            random_clicked = ui.button(
                "Random Pin",
                variant="outline",
                size="default",
                key="top_random_pin",
                width="stretch",
            )
        with act_2:
            clear_clicked = ui.button(
                "Clear",
                variant="ghost",
                size="default",
                disabled=st.session_state.delivery_coords is None,
                key="top_clear_pin",
                width="stretch",
            )
        with act_3:
            predict_clicked = ui.button(
                "Predict & Explain",
                variant="default",
                size="default",
                key="top_predict",
                width="stretch",
            )

    if random_clicked:
        st.session_state.delivery_coords = random_dropoff_near(
            selected_restaurant.lat, selected_restaurant.lon
        )
        st.session_state.last_clicked_raw = None
        st.session_state.prediction_result = None
        st.session_state.explanation_result = None
        st.session_state.prediction_signature = None
        st.session_state.map_nonce += 1
        st.rerun()

    if clear_clicked:
        st.session_state.delivery_coords = None
        st.session_state.last_clicked_raw = None
        st.session_state.prediction_result = None
        st.session_state.explanation_result = None
        st.session_state.prediction_signature = None
        st.session_state.map_nonce += 1
        st.rerun()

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
        st.session_state.prediction_result = None
        st.session_state.explanation_result = None
        st.session_state.prediction_signature = None
        was_stale = True

    error_msg: str | None = None
    if predict_clicked:
        if st.session_state.delivery_coords is None:
            error_msg = "Click anywhere on the map (or press Random Pin) to choose a delivery location first."
        else:
            d_lat, d_lon = st.session_state.delivery_coords
            try:
                with st.spinner("Computing prediction, SHAP, and LIME explanations..."):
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

    ui.separator(key="main_sep")

    # ------------------------------------------------------------------
    # ROW 1: 4-Column KPI Strip
    # ------------------------------------------------------------------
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

    k1, k2, k3, k4 = st.columns(4, gap="medium")
    with k1:
        if result is not None:
            ui.metric_card(
                label="Predicted ETA",
                value=f"{result.predicted_minutes:.1f} min",
                delta=f"{result.eta_low_min:.1f} to {result.eta_high_min:.1f} min",
                description="Typical error (+/- MAE)",
                variant="dashboard",
                size="sm",
                key="kpi_eta",
                width="stretch",
            )
        elif live_dist is not None:
            ui.metric_card(
                label="Predicted ETA",
                value="Ready",
                delta="Inputs updated" if was_stale else "Pin set",
                description="Click Predict & Explain above",
                variant="dashboard",
                size="sm",
                key="kpi_eta",
                width="stretch",
            )
        else:
            ui.metric_card(
                label="Predicted ETA",
                value="Pending",
                delta="No pin",
                description="Click map or Random Pin",
                variant="dashboard",
                size="sm",
                key="kpi_eta",
                width="stretch",
            )

    with k2:
        ui.metric_card(
            label="Route Distance",
            value=f"{live_dist:.2f} km" if live_dist is not None else "Not set",
            delta=selected_restaurant.city_label,
            description=selected_restaurant.name,
            variant="dashboard",
            size="sm",
            key="kpi_distance",
            width="stretch",
        )

    with k3:
        if exp_result is not None:
            ui.metric_card(
                label="Top-3 Agreement",
                value=f"{len(exp_result.agreement.shared_top3)} / 3 ({exp_result.agreement.top3_agreement * 100:.0f}%)",
                delta=f"LIME R2 {exp_result.lime.local_fidelity_r2:.2f}",
                description="SHAP vs. LIME overlap",
                variant="dashboard",
                size="sm",
                key="kpi_agree",
                width="stretch",
            )
        else:
            ui.metric_card(
                label="Order Window",
                value=tod_label,
                delta=f"{st.session_state.in_order_hour:02d}:00",
                description=f"{day_name} ({wknd_label})",
                variant="dashboard",
                size="sm",
                key="kpi_agree",
                width="stretch",
            )

    with k4:
        ui.metric_card(
            label=f"Tuned {predictor.selected_model_name}",
            value=f"{predictor.test_mae:.2f} min",
            delta=f"R2 {predictor.test_r2:.3f}",
            description=f"Held-out MAE ({len(predictor.raw_features)} features)",
            variant="dashboard",
            size="sm",
            key="kpi_model",
            width="stretch",
        )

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
                title="Input range notice",
                description=warn_text,
                variant="default",
                key=f"alert_warn_{idx}",
                width="stretch",
            )

    # ------------------------------------------------------------------
    # ROW 2: Map Card (Left) + Order Inspector Card (Right)
    # ------------------------------------------------------------------
    grid_map, grid_inspect = st.columns([1.3, 1.0], gap="medium")

    with grid_map:
        with st.container(border=True):
            st.markdown(
                f"""
                <div class="card-header-title">Delivery Route Map</div>
                <div class="card-header-desc">
                    {selected_restaurant.name} ({selected_restaurant.area}, {selected_restaurant.city_label}) &middot;
                    {selected_restaurant.cuisine}. Click anywhere on the map to drop the delivery pin.
                </div>
                """,
                unsafe_allow_html=True,
            )

            delivery_map = build_delivery_map(
                restaurant=selected_restaurant,
                delivery_coords=st.session_state.delivery_coords,
            )

            map_state = st_folium(
                delivery_map,
                height=385,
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

            if st.session_state.delivery_coords is not None:
                d_lat, d_lon = st.session_state.delivery_coords
                st.markdown(
                    f"""
                    <div class="coord-bar">
                        <span><b>Origin:</b> {selected_restaurant.lat:.4f}, {selected_restaurant.lon:.4f}</span>
                        <span><b>Drop-off:</b> {d_lat:.4f}, {d_lon:.4f}</span>
                        <span><b>Haversine:</b> {live_dist:.2f} km</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f"""
                    <div class="coord-bar">
                        <span><b>Origin:</b> {selected_restaurant.lat:.4f}, {selected_restaurant.lon:.4f}</span>
                        <span>No delivery pin selected yet</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    with grid_inspect:
        with st.container(border=True):
            st.markdown(
                """
                <div class="card-header-title">Order Inspector</div>
                <div class="card-header-desc">Live summary of parameters and the 18 engineered model inputs.</div>
                """,
                unsafe_allow_html=True,
            )

            inspect_tab = ui.tabs(
                options=["Summary", "18 Model Features"],
                value="Summary",
                key="inspect_tabs",
                width="stretch",
            )

            if inspect_tab == "Summary":
                summary_rows = [
                    {"Field": "City", "Value": f"{selected_restaurant.city_label} ({selected_restaurant.city_code})"},
                    {"Field": "Restaurant", "Value": selected_restaurant.name},
                    {"Field": "Weather", "Value": WEATHER_LABELS[st.session_state.in_weather]},
                    {"Field": "Traffic", "Value": TRAFFIC_LABELS[st.session_state.in_traffic]},
                    {"Field": "City Area", "Value": CITY_TYPE_LABELS[st.session_state.in_city_type]},
                    {"Field": "Order", "Value": f"{ORDER_LABELS[st.session_state.in_order_type]} ({st.session_state.in_multiple} batched)"},
                    {"Field": "Festival", "Value": "Yes" if st.session_state.in_festival else "No"},
                    {"Field": "Schedule", "Value": f"{st.session_state.in_order_date.isoformat()} at {st.session_state.in_order_hour:02d}:00"},
                    {"Field": "Prep Time", "Value": f"{st.session_state.in_pickup_min} min"},
                    {"Field": "Rider", "Value": f"Age {st.session_state.in_age}, {st.session_state.in_ratings:.1f} rating"},
                    {"Field": "Vehicle", "Value": f"{VEHICLE_LABELS[st.session_state.in_vehicle]} ({VEHICLE_COND_LABELS[st.session_state.in_vehicle_cond]})"},
                ]
                ui.table(
                    summary_rows,
                    columns=[
                        ui.TableColumn("Field", "Parameter"),
                        ui.TableColumn("Value", "Value", align="right"),
                    ],
                    max_height=350,
                    key="summary_table",
                    width="stretch",
                )
            else:
                if st.session_state.delivery_coords is not None:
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
                            max_height=350,
                            key="features_table",
                            width="stretch",
                        )
                    except ValueError as exc:
                        ui.alert(
                            title="Out-of-range location",
                            description=str(exc),
                            variant="destructive",
                            key="features_invalid_alert",
                            width="stretch",
                        )
                else:
                    ui.alert(
                        title="Drop-off pin needed",
                        description="Click a point on the map or press Random Pin to compute distance and inspect all 18 model input features.",
                        variant="default",
                        key="features_wait_alert",
                        width="stretch",
                    )

    # ------------------------------------------------------------------
    # ROW 3: Local Explainability Panel (Strictly Section 2 of PDF)
    # ------------------------------------------------------------------
    if exp_result is not None:
        with st.container(border=True):
            st.markdown(
                """
                <div class="card-header-title">Local Model Explanations (SHAP & LIME)</div>
                <div class="card-header-desc">
                    Both methods explain the exact same raw XGBoost prediction (minutes) mapped back to the 18 original input features.
                </div>
                """,
                unsafe_allow_html=True,
            )

            xai_tab = ui.tabs(
                options=["SHAP & LIME Plots", "Agreement & Plain-Language Summary"],
                value="SHAP & LIME Plots",
                key="xai_tabs",
                width="stretch",
            )

            if xai_tab == "SHAP & LIME Plots":
                c_shap, c_lime = st.columns(2, gap="medium")

                with c_shap:
                    shap_fig = plot_attribution_chart(
                        exp_result.shap.feature_attributions,
                        title="SHAP Feature Contributions (TreeSHAP)",
                        xlabel="Impact on predicted delivery time (minutes)",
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
                        title="LIME Local Surrogate Weights (Tabular)",
                        xlabel="Local linear weight (minutes)",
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

            else:
                agr = exp_result.agreement
                col_agr, col_plain = st.columns([1.15, 1.0], gap="medium")

                with col_agr:
                    m_a1, m_a2 = st.columns(2, gap="small")
                    with m_a1:
                        ui.metric_card(
                            label="Top-3 Feature Agreement",
                            value=f"{agr.top3_agreement:.2f}",
                            delta=f"{len(agr.shared_top3)} of 3 shared",
                            description="Shared Top-3 features / 3",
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
                            description="Sign match among shared Top-3",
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
                        f'<div class="plain-box"><b>Plain-Language Interpretation</b><br><br>{exp_result.plain_language_summary}</div>',
                        unsafe_allow_html=True,
                    )
                    ui.alert(
                        title="Limitations of Local Explanations",
                        description=exp_result.limitations_note,
                        variant="default",
                        key="xai_limitations_alert",
                        width="stretch",
                    )


if __name__ == "__main__":
    main()
