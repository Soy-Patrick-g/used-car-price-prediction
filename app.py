
import streamlit as st
import pandas as pd
import joblib
import base64
import json
from pathlib import Path
from model_registry import load_app_assets, pipeline_categories
from prediction_service import validate_vehicle, predict_models, explain_prediction

# ==========================================================
# 1. PAGE CONFIGURATION
# ==========================================================

st.set_page_config(
    page_title="AutoPredict | Vehicle Valuation",
    page_icon="assets/autopredict-mark.svg",
    layout="wide",
    initial_sidebar_state="collapsed"
)

REFERENCE_YEAR = 2026
INR_TO_GHS = 0.1289
FX_RATE_DATE = "9 December 2026"
FX_RATE_SOURCE = "https://wise.com/us/currency-converter/inr-to-ghs-rate/history/09-12-2026"
BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "preprocessed_used_car_price_model.joblib"
METADATA_PATH = BASE_DIR / "preprocessed_model_metadata.json"


# ==========================================================
# 2. DESIGN
# ==========================================================

CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Oswald:wght@500;600;700&display=swap');

html, body, [class*="css"], .stApp, button, input, select, textarea {
    font-family: 'Inter', 'Segoe UI', sans-serif !important;
}

.stApp { background:#171717; }
header[data-testid="stHeader"] { display: none; }
[data-testid="stSidebar"],
[data-testid="collapsedControl"],
[data-testid="stSidebarCollapsedControl"] { display: none; }
#MainMenu, footer { visibility: hidden; }

.block-container {
    max-width: 1320px;
    padding-top: 3.2rem;
    padding-bottom: 2rem;
}
p, li { color: #A9B8CC; }

.eyebrow {
    color: #F97316; font-weight: 500; font-size: 0.85rem;
    letter-spacing: 0.28em; margin-bottom: 1.1rem;
}
.hl {
    font-family: 'Oswald', 'Impact', sans-serif !important;
    font-weight: 700; font-size: 4rem; line-height: 1.06;
    color: #FFFFFF; letter-spacing: -0.005em; margin: 0 0 1.6rem 0;
}
.hl .blue { color: #F97316; display: block; }
.lead { color: #A9B8CC; font-size: 1.05rem; line-height: 1.7; max-width: 440px; margin-bottom: 2.2rem; }

.feature { display: flex; gap: 1rem; align-items: flex-start; margin-bottom: 1.4rem; }
.f-icon {
    flex: 0 0 52px; height: 52px; border-radius: 12px;
    background: #101a2c; border: 1px solid #25344d;
    display: flex; align-items: center; justify-content: center; color: #E6EDF7;
}
.f-icon svg { width: 26px; height: 26px; }
.f-title { color: #FFFFFF; font-weight: 700; font-size: 1.05rem; margin-bottom: 0.15rem; }
.f-text  { color: #8FA3B8; font-size: 0.93rem; line-height: 1.5; }

.cta {
    display: inline-flex; align-items: center; gap: 0.6rem; margin-top: 1rem;
    background: #F97316;
    color: #FFFFFF; font-weight: 600; font-size: 1.05rem;
    padding: 0.85rem 1.6rem; border-radius: 14px;
    box-shadow: 0 10px 30px rgba(47,111,228,0.35);
}
.cta svg { width: 22px; height: 22px; }

[data-testid="stColumn"]:has(.window-marker),
[data-testid="column"]:has(.window-marker) {
    background: #0b1220;
    border: 1px solid #2a3a55;
    border-radius: 22px;
    padding: 1.1rem 1.3rem 1.6rem 1.3rem !important;
    box-shadow: 0 30px 80px rgba(0,0,0,0.55);
}
.win-bar { display: flex; align-items: center; justify-content: space-between; margin-bottom: 0.4rem; }
.dots { display: flex; gap: 0.5rem; }
.dot { width: 13px; height: 13px; border-radius: 50%; display: inline-block; }
.d-r { background: #FF5F57; } .d-y { background: #FEBC2E; } .d-g { background: #28C840; }
.pill {
    display: inline-flex; align-items: center; gap: 0.45rem;
    font-size: 0.82rem; font-weight: 600; padding: 0.4rem 0.9rem; border-radius: 8px;
}
.pill-on  { background: #1E6EF0; color: #FFFFFF; }
.pill-off { background: #4a1c1c; color: #FF9A9A; }
.pill i { width: 7px; height: 7px; border-radius: 50%; background: currentColor; display: inline-block; }

[data-baseweb="tab-list"] { gap: 1.6rem; border-bottom: 1px solid #1c2a42; }
[data-baseweb="tab"] { background: transparent !important; padding: 0.6rem 0.2rem !important; }
[data-baseweb="tab"] p { color: #A9B8CC; font-weight: 500; font-size: 0.95rem; }
[data-baseweb="tab"][aria-selected="true"] p { color: #60A5FA; font-weight: 600; }
[data-baseweb="tab-highlight"] { background-color: #3B82F6 !important; }
[data-baseweb="tab-border"] { display: none; }

.banner {
    position: relative; height: 330px; border-radius: 14px; overflow: hidden;
    margin: 0.8rem 0 1.2rem 0; border: 1px solid #1c2a42;
}
.banner svg.car { position: absolute; left: 50%; top: 46%; width: 78%; transform: translate(-50%, -50%); }

.ov-card {
    position: absolute; top: 20px; right: 22px;
    background: rgba(23,23,23,0.92); border: 1.5px solid #F97316;
    padding: 0.9rem 1.2rem; text-align: center; min-width: 190px;
}
.ov-card .h { position: absolute; width: 11px; height: 11px; background: #171717; border: 2px solid #F97316; border-radius: 50%; }
.h.tl { top: -7px; left: -7px; } .h.tr { top: -7px; right: -7px; }
.h.bl { bottom: -7px; left: -7px; } .h.br { bottom: -7px; right: -7px; }
.ov-k { color: #B9C7D6; font-size: 0.75rem; font-weight: 600; letter-spacing: 0.1em; }
.ov-v { font-family: 'Oswald', sans-serif !important; color: #FFFFFF; font-weight: 700; font-size: 1.7rem; line-height: 1.2; }

.ov-bar {
    position: absolute; left: 0; right: 0; bottom: 0;
    background: rgba(5,9,16,0.82); padding: 0.9rem 1.4rem;
    display: flex; align-items: center; justify-content: space-between; gap: 1rem;
}
.ov-side { flex: 1; }
.ov-small { color: #8FA3B8; font-size: 0.72rem; font-weight: 600; letter-spacing: 0.12em; }
.ov-big {
    font-family: 'Oswald', sans-serif !important; color: #FFFFFF;
    font-weight: 700; font-size: 1.75rem; line-height: 1.15;
    white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
}
.ov-big.muted { color: #6B7C93; font-size: 1.3rem; font-weight: 600; }
.ov-div { width: 1px; align-self: stretch; background: #3a4a63; }

[data-testid="stForm"] { background: transparent; border: none; padding: 0; }
[data-testid="stWidgetLabel"] p { color: #A9B8CC !important; font-weight: 600 !important; font-size: 0.82rem !important; }
[data-baseweb="select"] > div,
[data-baseweb="input"],
[data-baseweb="base-input"] {
    background: #0f1b2e !important; border-radius: 8px !important; border-color: #26385a !important;
}
input { color: #E6EDF7 !important; }
[data-baseweb="select"] > div { border: 1px solid #26385a !important; }

[data-testid="stFormSubmitButton"] button {
    background: #F97316; color: #171717;
    border: none; border-radius: 10px; padding: 0.8rem 1rem;
    font-weight: 700; font-size: 1rem; margin-top: 0.4rem;
    box-shadow: 0 8px 24px rgba(47,111,228,0.3);
}
[data-testid="stFormSubmitButton"] button:hover { background: linear-gradient(180deg, #6AA5FF, #3C7DF0); color: #FFFFFF; }
[data-testid="stFormSubmitButton"] button:focus-visible { outline: 3px solid #9CC4FF; }

.stButton button {
    background: transparent; border: 1px solid #2f4468; color: #C9D6E6;
    border-radius: 10px; font-weight: 600; padding: 0.6rem 1rem;
}
.stButton button:hover { border-color: #F97316; color: #F97316; background: #262626; }

.empty-note {
    color: #8FA3B8; background: #0f1b2e; border: 1px dashed #26385a;
    border-radius: 10px; padding: 1.2rem; text-align: center; margin-top: 1rem;
}
.footer { text-align: center; color: #5F7088; font-size: 0.8rem; margin-top: 2.4rem; }

@media (max-width: 900px) {
    .hl { font-size: 3rem; }
    .banner { height: 280px; }
    .ov-big { font-size: 1.3rem; }
}

:root { --ink:#FAFAFA; --paper:#171717; --surface:#262626; --line:#404040; --muted:#A3A3A3; --accent:#F97316; --accent-hover:#EA580C; --amber:#FBBF24; }
html,body,[class*="css"],.stApp,button,input,select,textarea { font-family:'Inter','Segoe UI',sans-serif !important; }
.stApp { background:var(--paper) !important; color:var(--ink) !important; }
.block-container { max-width:1440px; padding:1.5rem 2.3rem 3rem; }
p,li,[data-testid="stMarkdownContainer"] { color:var(--ink); }
.hl { color:var(--ink); font:650 3.1rem/1.03 'Inter',sans-serif !important; letter-spacing:-.035em; }
.hl .blue { color:var(--accent); display:inline; }
.eyebrow { color:var(--accent); letter-spacing:.13em; font-size:.72rem; }
.lead,.f-text,p,li { color:var(--muted); }
[data-testid="stColumn"]:has(.window-marker),[data-testid="column"]:has(.window-marker) { background:var(--surface); border:1px solid var(--line); border-radius:12px; box-shadow:0 12px 30px rgba(0,0,0,.25); }
[data-baseweb="tab-list"] { border-bottom:1px solid var(--line); gap:1.4rem; }
[data-baseweb="tab"] p { color:var(--muted) !important; }
[data-baseweb="tab"][aria-selected="true"] p { color:var(--accent) !important; }
[data-baseweb="tab-highlight"] { background-color:var(--accent) !important; }
[data-testid="stWidgetLabel"] p { color:var(--ink) !important; }
[data-baseweb="select"] > div,[data-baseweb="input"],[data-baseweb="base-input"] { background:#1C1C1C !important; border-color:var(--line) !important; }
input { color:var(--ink) !important; }
[data-testid="stFormSubmitButton"] button { background:var(--accent); color:#171717; border:0; box-shadow:0 8px 22px rgba(249,115,22,.2); min-height:48px; }
[data-testid="stFormSubmitButton"] button:hover { background:var(--accent-hover); color:#fff; }
[data-testid="stFormSubmitButton"] button:focus-visible,.stButton button:focus-visible { outline:3px solid var(--amber) !important; outline-offset:2px; }
.stButton button { color:var(--ink); border-color:var(--line); }
.stButton button:hover { border-color:var(--accent); color:var(--accent); background:#303030; }
.banner { border-color:var(--line); background-color:#202020 !important; }
.banner svg.car { opacity:.45; }
.ov-card { border-color:var(--accent); background:rgba(23,23,23,.9); }
.ov-card .h { border-color:var(--accent); }
.ov-k { color:var(--muted); }
.ov-v { color:var(--accent); }
.ov-bar { background:rgba(23,23,23,.94); }
.pill-on { background:#262626; color:#F97316; border:1px solid #404040; }
.pill-off { background:#351d17; color:#ffb19a; }
.feature { margin-bottom:1.2rem; }
.f-icon { background:#1C1C1C; border-color:#404040; color:#F97316; }
.f-icon svg { stroke:currentColor; }
.f-title { color:#FAFAFA; }
.cta { background:transparent; border:1px solid #F97316; color:#F97316; box-shadow:none; border-radius:8px; }
.cta svg { stroke:currentColor; }
.empty-note { color:var(--muted); background:#1C1C1C; border-color:#525252; }
.footer { color:var(--muted); }
[data-testid="stDataFrame"],[data-testid="stTable"] { border:1px solid var(--line); border-radius:10px; overflow:hidden; }
[data-testid="stMetric"] label,[data-testid="stMetric"] [data-testid="stMetricLabel"] { color:var(--muted) !important; }
[data-testid="stMetricValue"] { color:var(--accent) !important; }
::selection { background:#7c2d12; color:#fff; }
@media (max-width:900px) { .block-container { padding:1rem 1rem 2rem; } .hl { font-size:2.35rem !important; } .banner { height:255px; } .ov-big { font-size:1.1rem; } }
@media (prefers-reduced-motion:reduce) { *,*::before,*::after { scroll-behavior:auto !important; transition:none !important; animation:none !important; } }
"""

st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)


# ==========================================================
# 3. DESIGN HELPERS
# ==========================================================

def indian_format(number):
    """Format a number using Indian digit grouping."""

    number = int(round(number))
    sign = "-" if number < 0 else ""
    digits = str(abs(number))

    if len(digits) <= 3:
        return sign + digits

    last_three = digits[-3:]
    rest = digits[:-3]
    groups = []

    while len(rest) > 2:
        groups.insert(0, rest[-2:])
        rest = rest[:-2]

    if rest:
        groups.insert(0, rest)

    return sign + ",".join(groups) + "," + last_three


def find_hero_image():

    for name in ["hero.jpg", "hero.jpeg", "hero.png", "hero.webp"]:

        image_path = BASE_DIR / name

        if image_path.exists():

            mime = (
                "image/png" if name.endswith("png")
                else "image/webp" if name.endswith("webp")
                else "image/jpeg"
            )

            encoded = base64.b64encode(
                image_path.read_bytes()
            ).decode()

            return f"data:{mime};base64,{encoded}"

    return None


HERO_IMAGE = find_hero_image()

CAR_SVG = (
    '<svg class="car" viewBox="0 0 600 220" xmlns="http://www.w3.org/2000/svg">'
    '<defs>'
    '<linearGradient id="body" x1="0" y1="0" x2="0" y2="1">'
    '<stop offset="0" stop-color="#e3e8ee"/><stop offset="1" stop-color="#7d8999"/>'
    '</linearGradient>'
    '<radialGradient id="glow" cx="0.5" cy="0.5" r="0.5">'
    '<stop offset="0" stop-color="#F97316" stop-opacity="0.24"/>'
    '<stop offset="1" stop-color="#F97316" stop-opacity="0"/>'
    '</radialGradient>'
    '</defs>'
    '<ellipse cx="300" cy="190" rx="280" ry="26" fill="url(#glow)"/>'
    '<ellipse cx="300" cy="188" rx="250" ry="9" fill="#000" opacity="0.5"/>'
    '<path d="M40 148 C40 128 62 118 102 114 L172 88 C204 66 252 56 312 56 '
    'C372 56 422 66 452 88 L512 110 C552 116 566 128 566 148 L566 158 L40 158 Z" fill="url(#body)"/>'
    '<path d="M188 92 C214 74 252 66 300 66 L300 106 L176 106 Z" fill="#16233a"/>'
    '<path d="M312 66 C360 66 398 74 424 94 L440 106 L312 106 Z" fill="#16233a"/>'
    '<rect x="296" y="66" width="6" height="42" fill="#9aa5b4"/>'
    '<rect x="518" y="124" width="36" height="9" rx="4" fill="#bfe0ff"/>'
    '<rect x="48" y="126" width="26" height="8" rx="4" fill="#ff5a5a" opacity="0.85"/>'
    '<circle cx="142" cy="158" r="36" fill="#0a0e15" stroke="#2a3444" stroke-width="4"/>'
    '<circle cx="142" cy="158" r="19" fill="#8b95a3"/><circle cx="142" cy="158" r="7" fill="#2a3444"/>'
    '<circle cx="474" cy="158" r="36" fill="#0a0e15" stroke="#2a3444" stroke-width="4"/>'
    '<circle cx="474" cy="158" r="19" fill="#8b95a3"/><circle cx="474" cy="158" r="7" fill="#2a3444"/>'
    '</svg>'
)

ICON_FORM = (
    '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" '
    'stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M4 6h8M18 6h2M4 12h2M12 12h8M4 18h10M20 18h0"/>'
    '<circle cx="15" cy="6" r="2"/><circle cx="9" cy="12" r="2"/><circle cx="17" cy="18" r="2"/></svg>'
)

ICON_CHART = (
    '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" '
    'stroke-linecap="round" stroke-linejoin="round"><path d="M5 20V11M11 20V4M17 20v-6M3 20h18"/></svg>'
)

ICON_CHECK = (
    '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" '
    'stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="9"/><path d="M8 12l3 3 5-6"/></svg>'
)


def feature(icon, title, text):
    return (
        f'<div class="feature"><div class="f-icon">{icon}</div>'
        f'<div><div class="f-title">{title}</div><div class="f-text">{text}</div></div></div>'
    )


def banner_html(result):

    if HERO_IMAGE:
        background = (
            "linear-gradient(180deg, rgba(5,10,20,0.15), rgba(5,10,20,0.55)), "
            f"url({HERO_IMAGE}) center / cover no-repeat"
        )
        car = ""
    else:
        background = (
            "radial-gradient(ellipse at 70% 20%, #3a2418 0%, transparent 55%), "
            "linear-gradient(180deg, #262626 0%, #1C1C1C 60%, #171717 100%)"
        )
        car = CAR_SVG

    overlay = ""

    if result is not None:

        overlay = (
            '<div class="ov-card">'
            '<i class="h tl"></i><i class="h tr"></i><i class="h bl"></i><i class="h br"></i>'
            '<div class="ov-k">ESTIMATED VALUE</div>'
            f'<div class="ov-v">₹{indian_format(result["prediction"])}</div>'
            '</div>'
        )

        left = (
            '<div class="ov-small">YOUR VEHICLE</div>'
            f'<div class="ov-big">{str(result["car_name"]).upper()}</div>'
        )

        right = (
            '<div class="ov-small">PREDICTED PRICE (INR)</div>'
            f'<div class="ov-big">₹ {indian_format(result["prediction"])}</div>'
        )

    else:

        left = '<div class="ov-small">YOUR VEHICLE</div><div class="ov-big muted">Choose a model below</div>'
        right = '<div class="ov-small">PREDICTED PRICE</div><div class="ov-big muted">Awaiting details</div>'

    return (
        f'<div class="banner" style="background: {background};">'
        f'{car}{overlay}'
        f'<div class="ov-bar"><div class="ov-side">{left}</div>'
        f'<div class="ov-div"></div><div class="ov-side">{right}</div></div>'
        '</div>'
    )


# ==========================================================
# 4. LOAD TRAINED MODEL
# ==========================================================

@st.cache_resource(show_spinner="Loading trained price models…")
def load_cached_assets():
    return load_app_assets()

try:
    model, available_models, model_metadata = load_cached_assets()
    REFERENCE_YEAR = int(model_metadata.get("reference_year", REFERENCE_YEAR))
    model_loaded = True
    model_error = None

except Exception as error:
    model = None
    model_loaded = False
    model_error = str(error)


# ==========================================================
# 5. EXTRACT MODEL CATEGORIES
# ==========================================================

def get_model_categories(trained_model):
    """
    Extract categories from the fitted OneHotEncoder
    inside the trained model's ColumnTransformer.
    """

    return pipeline_categories(trained_model)


# ==========================================================
# 6. SESSION STATE
# ==========================================================

if "prediction_result" not in st.session_state:
    st.session_state.prediction_result = None


# ==========================================================
# 7. PAGE LAYOUT
# ==========================================================

left_col, right_col = st.columns([1, 1.45], gap="large")


# ----------------------------------------------------------
# LEFT: INTRODUCTION
# ----------------------------------------------------------

with left_col:

    st.image(str(BASE_DIR / "assets" / "brand" / "autopredict-wordmark-dark.svg"), width=260)
    st.markdown(
        '<div class="eyebrow">AUTOMOTIVE PRICE INTELLIGENCE</div>'
        '<div class="hl">Know the value.<span class="blue">Move with confidence.</span></div>'
        '<div class="lead">A data-led resale estimate built from used-car listings. '
        'Start with the vehicle; review the price, model spread and factors behind it.</div>'
        + feature(ICON_FORM, "Vehicle profile", "Model, year, mileage and ownership details.")
        + feature(ICON_CHART, "Market-trained estimate", "Regression models evaluated on harmonized Indian listings.")
        + feature(ICON_CHECK, "Clear valuation", "Price in INR with a dated GHS reference conversion.")
        + f'<div class="cta">{ICON_CHECK}Build a vehicle estimate</div>',
        unsafe_allow_html=True
    )


# ----------------------------------------------------------
# RIGHT: APP WINDOW
# ----------------------------------------------------------

with right_col:

    status = (
        '<span class="pill pill-on"><i></i>Model online</span>'
        if model_loaded else
        '<span class="pill pill-off"><i></i>Model offline</span>'
    )

    st.markdown(
        '<div class="window-marker"></div>'
        '<div class="win-bar">'
        '<div class="dots"><span class="dot d-r"></span><span class="dot d-y"></span><span class="dot d-g"></span></div>'
        f'{status}'
        '</div>',
        unsafe_allow_html=True
    )

    tab_predict, tab_results, tab_insights, tab_about = st.tabs(
        ["Estimate", "Your valuation", "Market signals", "Method"]
    )


    # ======================================================
    # TAB 1: PREDICT
    # ======================================================

    with tab_predict:

        st.markdown("### Estimate a vehicle")
        st.caption("Enter the recorded specifications. The estimate reflects the model's Indian listing data and may differ from local market value.")

        banner_slot = st.empty()

        if not model_loaded:

            banner_slot.markdown(
                banner_html(None),
                unsafe_allow_html=True
            )

            st.error("The trained machine learning model could not be loaded.")
            st.code(model_error)

            st.warning(
                "Make sure preprocessed_used_car_price_model.joblib "
                "is located in the same directory as app.py."
            )

        else:

            try:
                categories = get_model_categories(model)

                car_names = categories["Car_Name"]
                fuel_options = categories["Fuel_Type"]
                seller_options = categories["Seller_Type"]
                transmission_options = categories["Transmission"]
                owner_options = categories["Owner"]

            except Exception as error:

                st.error("Unable to read the categories from the trained model.")
                st.exception(error)

                car_names = []
                fuel_options = []
                seller_options = []
                transmission_options = []
                owner_options = []

            if car_names and fuel_options and seller_options and transmission_options and owner_options:

                with st.form("vehicle_prediction_form"):

                    st.markdown("**Vehicle identity and use**")

                    col1, col2 = st.columns(2, gap="large")

                    with col1:

                        car_name = st.selectbox(
                            "Vehicle Model",
                            options=car_names
                        )

                        kms_driven = st.number_input(
                            "Total Kilometres Driven",
                            min_value=0,
                            max_value=1000000,
                            value=50000,
                            step=1000
                        )

                        fuel_type = st.selectbox(
                            "Fuel Type",
                            options=fuel_options
                        )

                    with col2:

                        seller_type = st.selectbox(
                            "Seller Type",
                            options=seller_options
                        )

                        transmission = st.selectbox(
                            "Transmission",
                            options=transmission_options
                        )

                        # IMPORTANT:
                        # The trained model expects owner names as text,
                        # not numerical owner codes.
                        owner = st.selectbox(
                            "Previous Owners",
                            options=owner_options
                        )

                        vehicle_year = st.number_input(
                            "Manufacturing Year",
                            min_value=1980,
                            max_value=REFERENCE_YEAR,
                            value=2018,
                            step=1
                        )

                    st.caption("Engine capacity is not part of this model's input features.")

                    submitted = st.form_submit_button(
                        "Estimate price",
                        width="stretch",
                        type="primary"
                    )

                # ==========================================
                # PROCESS PREDICTION
                # ==========================================

                if submitted:

                    vehicle_age = REFERENCE_YEAR - int(vehicle_year)
                    input_data, validation_errors = validate_vehicle({
                        "Car_Name": car_name, "Kms_Driven": kms_driven, "Year": vehicle_year,
                        "Fuel_Type": fuel_type, "Seller_Type": seller_type,
                        "Transmission": transmission, "Owner": owner,
                    }, REFERENCE_YEAR)

                    try:
                        if validation_errors:
                            raise ValueError(" ".join(validation_errors))
                        model_predictions = predict_models(available_models, input_data)
                        prediction = model_predictions.get("Tuned Gradient Boosting", model_predictions["Selected model"])
                        local_factors = explain_prediction(available_models.get("Tuned Gradient Boosting", model), input_data)

                        st.session_state.prediction_result = {
                            "prediction": prediction,
                            "car_name": car_name,
                            "kms_driven": int(kms_driven),
                            "fuel_type": fuel_type,
                            "seller_type": seller_type,
                            "transmission": transmission,
                            "owner": owner,
                            "vehicle_age": vehicle_age,
                            "vehicle_year": int(vehicle_year),
                            "model_predictions": model_predictions,
                            "local_factors": local_factors.to_dict(orient="records"),
                        }

                    except Exception as error:

                        st.session_state.prediction_result = None

                        st.error("Unable to generate the prediction.")
                        st.exception(error)

                # ==========================================
                # DISPLAY PREDICTION RESULT
                # ==========================================

                result = st.session_state.prediction_result

                banner_slot.markdown(
                    banner_html(result),
                    unsafe_allow_html=True
                )

                if result is not None:

                    st.caption(
                        "This is an estimate from a trained model. Actual selling "
                        "prices vary with vehicle condition, location and market demand."
                    )

                    if st.button("Clear prediction", width="stretch"):
                        st.session_state.prediction_result = None
                        st.rerun()

            else:
                st.error(
                    "The vehicle selection categories could not be loaded. "
                    "Check the model file and its preprocessing pipeline."
                )


    # ======================================================
    # TAB 2: RESULTS
    # ======================================================

    with tab_results:

        result = st.session_state.prediction_result

        if result is None:

            st.markdown(
                '<div class="empty-note">No estimate yet. Fill in the vehicle details '
                'on the Predict tab and select Estimate price.</div>',
                unsafe_allow_html=True
            )
            st.image(str(BASE_DIR / "assets" / "empty-valuation.svg"), width=420)
            st.caption("Your valuation and model explanations will appear here after you estimate a vehicle.")

        else:

            st.markdown("#### Vehicle summary")

            summary = pd.DataFrame({

                "Vehicle Specification": [
                    "Vehicle Model",
                    "Manufacturing Year",
                    "Kilometres Driven",
                    "Fuel Type",
                    "Seller Type",
                    "Transmission",
                    "Previous Owners",
                    "Vehicle Age"
                ],

                "Entered Value": [
                    result["car_name"],
                    str(result["vehicle_year"]),
                    f"{result['kms_driven']:,} km",
                    result["fuel_type"],
                    result["seller_type"],
                    result["transmission"],
                    result["owner"],
                    f"{result['vehicle_age']} years"
                ]

            })

            st.dataframe(
                summary,
                width="stretch",
                hide_index=True
            )

            st.metric(
                "Predicted Selling Price",
                f"₹{indian_format(result['prediction'])}"
            )

            st.markdown("#### Ghana cedi reference")
            st.metric("Estimated value in GHS", f"GH₵ {result['prediction'] * INR_TO_GHS:,.2f}")
            st.caption(f"Reference rate: ₹1 = GH₵ {INR_TO_GHS:.4f} · mid-market rate dated {FX_RATE_DATE}. [Rate source]({FX_RATE_SOURCE}). Actual conversion rates and fees vary.")

            if result.get("model_predictions"):
                st.markdown("#### Compare model estimates")
                model_frame = pd.DataFrame({"Model": list(result["model_predictions"]),
                                            "Estimated price (INR)": list(result["model_predictions"].values())})
                st.dataframe(model_frame.style.format({"Estimated price (INR)": "₹{:,.0f}"}),
                             width="stretch", hide_index=True)
                spread = max(result["model_predictions"].values()) - min(result["model_predictions"].values())
                st.caption(f"Model spread: ₹{spread:,.0f}. This is model disagreement, not a calibrated prediction interval.")
            if result.get("local_factors"):
                st.markdown("#### Factors behind this estimate")
                factors = pd.DataFrame(result["local_factors"])
                factors["Direction"] = factors["Contribution_INR"].map(lambda value: "Raises estimate" if value >= 0 else "Lowers estimate")
                st.dataframe(factors.rename(columns={"Factor":"Factor", "Contribution_INR":"SHAP contribution (INR)"})
                             .style.format({"SHAP contribution (INR)":"₹{:+,.0f}"}),
                             width="stretch", hide_index=True)
                st.caption("SHAP contributions describe this model's prediction relative to its expected value. They are not causal effects.")


    # ======================================================
    # TAB 4: MARKET & MODEL DASHBOARD
    # ======================================================

    with tab_insights:
        st.markdown("#### What the model learned")
        st.caption("Validation results and explanation artifacts from the supplied Indian listings. These are model associations, not causal price effects.")
        metric_path = BASE_DIR / "reports" / "ensembles" / "ensemble_comparison.csv"
        shap_path = BASE_DIR / "reports" / "explainability" / "shap_global_importance.csv"
        if metric_path.exists():
            metrics_df = pd.read_csv(metric_path)
            metric_choice = st.selectbox("Compare models by", ["Mean absolute error", "Root mean squared error", "R-squared"])
            metric_column = {"Mean absolute error":"CV_MAE_Mean_INR", "Root mean squared error":"Holdout_RMSE_INR", "R-squared":"Holdout_R2"}[metric_choice]
            ranked = metrics_df.sort_values(metric_column, ascending=(metric_column != "Holdout_R2"))
            chart_data = ranked.set_index("Model")[[metric_column]].rename(columns={metric_column:metric_choice})
            st.bar_chart(chart_data, horizontal=True, color="#F97316" if metric_column == "Holdout_R2" else "#A3A3A3")
            preferred = metrics_df[metrics_df["Model"].isin(["Gradient Boosting Regressor", "Weighted Ensemble (inverse-CV-MAE)", "Extra Trees Regressor"])]
            st.markdown("**Leading model results**")
            st.dataframe(preferred[["Model", "CV_MAE_Mean_INR", "Holdout_MAE_INR", "Holdout_RMSE_INR", "Holdout_R2"]]
                         .style.format({"CV_MAE_Mean_INR":"₹{:,.0f}", "Holdout_MAE_INR":"₹{:,.0f}", "Holdout_RMSE_INR":"₹{:,.0f}", "Holdout_R2":"{:.3f}"}),
                         width="stretch", hide_index=True)
            st.caption("The existing grouped holdout has already informed model selection; treat these scores as development results, not a fresh final test.")
        else:
            st.info("Model comparison results are not available yet.")
        if shap_path.exists():
            shap_df = pd.read_csv(shap_path).head(12)
            st.markdown("#### Global SHAP importance")
            st.bar_chart(shap_df.set_index("Feature")["Mean_Abs_SHAP_INR"], horizontal=True)
            st.caption("Mean absolute TreeSHAP contribution in INR. Encoded categories are shown separately.")
        pdp_path = BASE_DIR / "reports" / "explainability" / "pdp_vehicle_age.csv"
        if pdp_path.exists():
            st.markdown("#### Estimated price across vehicle age")
            st.line_chart(pd.read_csv(pdp_path).set_index("Vehicle_Age")["Average_Predicted_Price_INR"])
        st.markdown("#### What the estimate uses")
        st.write("The deployed model uses vehicle name, age, mileage, fuel type, seller type, transmission, and owner count. Engine capacity is not included in this model.")


    # ======================================================
    # TAB 3: ABOUT
    # ======================================================

    with tab_about:

        st.markdown(
            "#### Predictive Modeling of Used Car Prices Using Multiple "
            "Regression and Ensemble Regressors"
        )

        st.write(
            "This project harmonizes four supplied Indian vehicle-listing datasets "
            "to develop a machine-learning system for predicting used-car selling prices."
        )

        st.write(
            "**Algorithms compared:** Simple and Multiple Linear Regression, Ridge, "
            "Lasso, Random Forest, Extra Trees and Gradient Boosting."
        )

        st.write(
            "**Evaluation metrics:** MAE, MSE, RMSE and R²."
        )

        st.write(f"**Selected model:** {model_metadata.get('selected_model', 'Model artifact not accompanied by metadata')}.")
        if model_metadata:
            st.write(f"**Dataset:** {model_metadata.get('model_rows', 'Unknown'):,} valid unique records from the four supplied sources.")
            st.write(f"**Scope filter:** excluded {model_metadata.get('excluded_two_wheeler_rows', 0):,} motorcycle/scooter rows from the 301-row source; original CSVs are preserved.")
            st.write("**Price unit:** Indian rupees (INR). The 301-row source was converted from lakh units.")
            st.write(f"**GHS reference:** ₹1 = GH₵ {INR_TO_GHS:.4f}, Wise mid-market rate dated {FX_RATE_DATE}.")
            st.write("**Selection:** lowest 5-fold grouped cross-validation MAE on the training partition; the holdout comparison is in preprocessed_model_comparison.csv.")
        else:
            st.warning("Training metadata is missing. Re-run used_car_price_model.py to create a matched model and metadata file.")

        st.write(
            "**Built with:** Python, Pandas, Scikit-learn, Joblib and Streamlit."
        )


# ==========================================================
# 8. FOOTER
# ==========================================================

st.markdown(
    '<div class="footer">AutoPredict | Academic Machine Learning Project</div>',
    unsafe_allow_html=True
)
