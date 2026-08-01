## ============================================================
## Shopper Intent Dashboard - Streamlit application
## Mall-background dashboard: input form (left) | 3 stat cards + gauge + action (right)
## ============================================================
import os
import base64
import warnings
import joblib
import numpy as np
import pandas as pd
import streamlit as st

warnings.filterwarnings("ignore", message="Found unknown categories")
HERE = os.path.dirname(__file__)

# ---------- model + assets ----------
@st.cache_resource
def load_model():
    return joblib.load(os.path.join(HERE, "final_model.pkl"))

@st.cache_data
def get_bg_b64():
    with open(os.path.join(HERE, "mall_bg.jpg"), "rb") as f:
        return base64.b64encode(f.read()).decode()

def add_engineered_features(data):
    d = data.copy()
    d["TotalPages"] = d["Administrative"] + d["Informational"] + d["ProductRelated"]
    d["AvgTimePerProductPage"] = np.where(
        d["ProductRelated"] > 0, d["ProductRelated_Duration"] / d["ProductRelated"], 0)
    d["ProductPageRatio"] = np.where(
        d["TotalPages"] > 0, d["ProductRelated"] / d["TotalPages"], 0)
    return d

drop_features = ["Weekend", "SpecialDay", "Informational", "Informational_Duration",
                 "OperatingSystems", "Browser", "Region", "VisitorType"]

model = load_model()
BG = get_bg_b64()

# ---------- page + theme ----------
st.set_page_config(page_title="Shopper Intent Dashboard", page_icon="🛍️", layout="wide")

CSS = """
<style>
.stApp {
  background:
    linear-gradient(rgba(20,18,48,.60), rgba(20,18,48,.70)),
    url("data:image/jpg;base64,__BG__");
  background-size:cover; background-position:center; background-attachment:fixed;
}
.block-container { padding-top:1.8rem !important; }
header[data-testid="stHeader"] { background:transparent; }
h1,h2,h3,h4,p,label,span,.stMarkdown { color:#FFFFFF; }

/* hero box */
.hero { background:#111827; border-radius:24px; padding:24px 30px;
        box-shadow:0 12px 34px rgba(20,18,48,.32); margin-bottom:26px; }
.hero-title, [data-testid="stMarkdownContainer"] p.hero-title {
  font-size:2rem !important; font-weight:800 !important; margin:0 !important; color:#FFFFFF !important; line-height:1.1 !important;
}
.hero-sub, [data-testid="stMarkdownContainer"] p.hero-sub {
  font-size:1.02rem !important; color:#CBD5E1 !important; margin:.6rem 0 0 !important;
}

/* LEFT input form -> solid white card, bigger text */
[data-testid="stForm"] {
  background:#111827; border:none; border-radius:22px;
  padding:20px 22px 10px; box-shadow:0 10px 30px rgba(20,18,48,.24);
}
/* widget/box titles - larger than body text */
[data-testid="stForm"] label, .stSlider label, .stSelectbox label {
  font-size:1.02rem !important; font-weight:700 !important; color:#FFFFFF !important;
}
[data-testid="stForm"] label p { font-size:1.02rem !important; font-weight:700 !important; }
[data-baseweb="select"] * { font-size:.95rem !important; color:#0F172A; }
[data-testid="stThumbValue"] { font-size:.85rem !important; font-weight:700 !important; color:#FFFFFF !important; }
.panel-title, p.panel-title, [data-testid="stMarkdownContainer"] p.panel-title {
  font-size:1.45rem !important; font-weight:800 !important; color:#FFFFFF !important;
  line-height:1.1 !important; margin:0 0 16px !important;
}

/* solid amber button, lift + glow on hover */
.stButton>button, [data-testid="stFormSubmitButton"]>button {
  background:#F59E0B !important; color:#111827 !important; border:none !important;
  border-radius:14px !important; padding:.8rem 1.2rem !important;
  font-size:1.02rem !important; font-weight:800 !important;
  box-shadow:0 4px 14px rgba(245,158,11,.35) !important; transition:all .15s ease !important;
}
.stButton>button:hover, [data-testid="stFormSubmitButton"]>button:hover {
  background:#FBBF24 !important; box-shadow:0 8px 24px rgba(245,158,11,.60) !important;
  transform:translateY(-2px) !important;
}

/* stat + panel cards */
.card { background:#111827; border-radius:16px; padding:18px 20px;
        box-shadow:0 10px 30px rgba(0,0,0,.45); height:100%; }

/* pop-ups / alerts -> solid, opaque, high-contrast (no transparency) */
[data-testid="stAlert"] {
  background:#FEE2E2 !important; border:2px solid #EF4444 !important; border-radius:14px !important;
  box-shadow:0 10px 28px rgba(15,23,42,.30) !important;
}
[data-testid="stAlert"] * { color:#7F1D1D !important; font-size:.98rem !important; font-weight:700 !important; }
.stat .ico { font-size:1.5rem; }
.stat .label { font-size:.85rem; font-weight:800; text-transform:uppercase; letter-spacing:.04em; color:#94A3B8; margin:.5rem 0 0; }
.stat .value { font-size:1.7rem; font-weight:800; color:#FFFFFF; margin:.1rem 0 0; line-height:1.1; }
.stat .sub   { font-size:.8rem; color:#94A3B8; margin:.2rem 0 0; }

/* action banner */
.action { border-radius:14px; padding:16px 20px; font-size:1.02rem; font-weight:800; margin-top:4px; }
.action.high { background:#FEF3C7; border:2px solid #F59E0B; color:#92400E; }
.action.med  { background:#EDE9FE; border:2px solid #6D28D9; color:#4C1D95; }
.action.low  { background:#F1F5F9; border:2px solid #94A3B8; color:#334155; }

/* animated ring gauge */
.gauge-wrap { display:flex; flex-direction:column; align-items:center; }
.ring-box { position:relative; width:180px; height:180px; }
.ring { width:180px; height:180px; transform:rotate(-90deg); }
.ring .track { fill:none; stroke:#334155; stroke-width:12; }
.ring .prog  { fill:none; stroke-width:12; stroke-linecap:round;
               stroke-dasharray:326.73; stroke-dashoffset:326.73;
               animation:sweep 1.1s cubic-bezier(.22,1,.36,1) forwards; }
@keyframes sweep { to { stroke-dashoffset:var(--off); } }
.ring-center { position:absolute; inset:0; display:flex; flex-direction:column;
               align-items:center; justify-content:center; text-align:center; }
.ring-center .pct { font-size:2.3rem; font-weight:800; color:#FFFFFF; line-height:1; }
.ring-center .cap { font-size:.82rem; color:#8A85A8; }
.badge { display:inline-block; padding:10px 28px; border-radius:999px; font-weight:800;
         font-size:.95rem; margin-top:12px; }
</style>
"""
st.markdown(CSS.replace("__BG__", BG), unsafe_allow_html=True)

st.markdown(
    '<div class="hero"><p class="hero-title">🛍️ Shopper Intent Dashboard</p>'
    '<p class="hero-sub">Score a live browsing session and decide, in real time, whether to nudge the shopper.</p></div>',
    unsafe_allow_html=True)

# ---------- layout: inputs (left) | dashboard (right) ----------
left, right = st.columns([1, 2], gap="large")

with left:
    with st.form("f"):
        st.markdown('<p class="panel-title">🧾 Session signals</p>', unsafe_allow_html=True)
        page_values   = st.slider("Value of pages viewed", 0.0, 400.0, 15.0,
                                   help="How often the pages this visitor saw have led to a purchase in the past "
                                        "(higher = stronger buying signal). It's about page performance, not product price.")
        product_pages = st.slider("Product pages browsed", 0, 700, 20)
        product_dur   = st.slider("Time spent on products (sec)", 0.0, 50000.0, 1200.0)
        bounce_rate   = st.slider("Bounce rate (left after 1 page)", 0.0, 0.2, 0.02)
        exit_rate     = st.slider("Exit rate (left the site)", 0.0, 0.2, 0.04)
        month         = st.selectbox("Month of visit", ['Feb','Mar','May','June','Jul','Aug','Sep','Oct','Nov','Dec'])
        submitted     = st.form_submit_button("🔍  Score session", use_container_width=True)

with right:
    if submitted and exit_rate < bounce_rate:
        st.error("Exit rate cannot be lower than bounce rate - please check your inputs.")
        st.stop()

    if not submitted:
        p = None
    else:
        row = pd.DataFrame({
            "Administrative":[0], "Administrative_Duration":[0.0],
            "Informational":[0], "Informational_Duration":[0.0],
            "ProductRelated":[product_pages], "ProductRelated_Duration":[product_dur],
            "BounceRates":[bounce_rate], "ExitRates":[exit_rate],
            "PageValues":[page_values], "SpecialDay":[0.0],
            "Month":[month], "OperatingSystems":[1], "Browser":[1],
            "Region":[1], "TrafficType":[1], "VisitorType":["Returning_Visitor"], "Weekend":[False],
        })
        try:
            X = add_engineered_features(row).drop(columns=drop_features)
            p = float(model.predict_proba(X)[0, 1])
        except Exception as e:
            st.error(f"Could not score this session: {e}")
            st.stop()

    # ----- top stat cards -----
    if p is None:
        pct, band, color = "—", "Awaiting input", "#94A3B8"
        engagement, exit_risk = "—", "—"
    else:
        pct = round(p * 100)
        engagement = f"{int(product_pages)}"
        exit_risk = "High" if exit_rate >= 0.05 else ("Medium" if exit_rate >= 0.02 else "Low")
        if p >= 0.50:   band, color = "High intent", "#F59E0B"
        elif p >= 0.35: band, color = "Medium intent", "#6D28D9"
        else:           band, color = "Low intent", "#64748B"

    s1, s2, s3 = st.columns(3)
    s1.markdown(f'<div class="card stat"><div class="ico">🎯</div><p class="label">Purchase probability</p>'
                f'<p class="value">{pct}{"%" if p is not None else ""}</p><p class="sub">P(session converts)</p></div>',
                unsafe_allow_html=True)
    s2.markdown(f'<div class="card stat"><div class="ico">🛒</div><p class="label">Product engagement</p>'
                f'<p class="value">{engagement}</p><p class="sub">pages viewed</p></div>', unsafe_allow_html=True)
    s3.markdown(f'<div class="card stat"><div class="ico">🚪</div><p class="label">Exit risk</p>'
                f'<p class="value">{exit_risk}</p><p class="sub">bounce/exit signal</p></div>', unsafe_allow_html=True)

    st.write("")

    # ----- big donut gauge + action -----
    if p is None:
        st.markdown('<div class="card"><p class="panel-title">Intent gauge</p>'
                    '<p style="color:#94A3B8;font-size:1.05rem">Press <b>Score session</b> to generate the shopper\'s purchase-intent score.</p></div>',
                    unsafe_allow_html=True)
    else:
        if p >= 0.50:
            action_cls = "high"; action = "🔥 Trigger a free-shipping or discount prompt now - this session is likely to convert."
        elif p >= 0.35:
            action_cls = "med";  action = "✨ Show a gentle nudge (limited-time offer) - the shopper is hesitating but reachable."
        else:
            action_cls = "low";  action = "🅿️ Hold spend - optionally capture with an exit-intent email offer."

        off = 326.73 * (1 - pct / 100)   # stroke-dashoffset target for the ring
        gauge = f"""
        <div class="card">
          <p class="panel-title">Intent gauge</p>
          <div class="gauge-wrap">
            <div class="ring-box">
              <svg class="ring" viewBox="0 0 120 120">
                <circle class="track" cx="60" cy="60" r="52"></circle>
                <circle class="prog" cx="60" cy="60" r="52" stroke="{color}" style="--off:{off:.1f};"></circle>
              </svg>
              <div class="ring-center"><div class="pct">{pct}%</div><div class="cap">likely to buy</div></div>
            </div>
            <span class="badge" style="background:{color}22; color:{color};">{band}</span>
          </div>
        </div>
        """
        st.markdown(gauge, unsafe_allow_html=True)
        st.write("")
        st.markdown(f'<div class="action {action_cls}">Recommended action &nbsp;→&nbsp; {action}</div>',
                    unsafe_allow_html=True)
        st.caption("Nudge threshold set to 0.35 - the recall-first operating point from model evaluation.")
