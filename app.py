"""Bilayer Bend Predictor — ML surrogate dashboard for thermal deformation of 4D-printed
shape-memory-polymer bilayers.

B.Tech Project | Dept. of Mechanical Engineering | IIT Patna | December 2026
Abhimanyu Kumar (2302ME02) · Suryash Raj (2303ME10)

Run:  pip install -r requirements.txt   then   streamlit run app.py
The app generates the physics-based dataset and trains the random forest on first start
(a few seconds, cached afterwards).
"""
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

# ======================================================================================
#  PAGE CONFIG
# ======================================================================================
st.set_page_config(
    page_title="Bilayer Bend Predictor | SMP Digital Twin",
    page_icon="🌀",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ======================================================================================
#  THEME  (palette echoes the project's HTML dashboard: slate/navy + orange / blue / green)
# ======================================================================================
NAVY, TEAL, ORG, GRN, GREY, RED = "#1F2F4D", "#2E6F8E", "#D9822B", "#2F7D5B", "#5B6B7B", "#B5432B"
BG, PANEL, BORDER, TEXT, MUTED = "#EEF2F5", "#FFFFFF", "#D3DCE4", "#14263A", "#5B6B7B"
PLOTLY_TEMPLATE = "plotly_white"
PLOTLY_FONT = dict(family="Instrument Sans, sans-serif", color=TEXT, size=13)

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Newsreader:opsz,wght@6..72,500;6..72,600&family=Instrument+Sans:wght@400;500;600&display=swap');

html, body, [class*="css"]  {{ font-family: 'Instrument Sans', sans-serif; }}
h1, h2, h3, .hero-title {{ font-family: 'Newsreader', serif !important; font-weight: 600 !important; color: {NAVY}; }}

.block-container {{ padding-top: 1.6rem; max-width: 1250px; }}

/* hero banner */
.hero {{
    background: linear-gradient(120deg, {NAVY} 0%, #24436b 55%, {TEAL} 100%);
    padding: 1.6rem 2rem; border-radius: 16px; color: #eef2f5; margin-bottom: 1.3rem;
    box-shadow: 0 8px 24px rgba(31,47,77,0.18);
}}
.hero-title {{ color: #ffffff !important; font-size: 1.9rem; margin: 0 0 0.25rem 0; }}
.hero-sub {{ color: #cdd9e5; font-size: 0.98rem; margin: 0 0 0.6rem 0; }}
.hero-tags span {{
    display:inline-block; background: rgba(255,255,255,0.12); border:1px solid rgba(255,255,255,0.25);
    border-radius: 999px; padding: 3px 12px; font-size: 0.78rem; margin-right: 6px; color:#eef2f5;
}}

/* cards */
.card {{
    background: {PANEL}; border: 1px solid {BORDER}; border-radius: 14px;
    padding: 1rem 1.2rem; box-shadow: 0 1px 2px rgba(20,38,58,0.04);
}}
.kicker {{ text-transform: uppercase; letter-spacing: 0.08em; font-size: 0.72rem; color: {TEAL}; font-weight:600; }}

/* tabs */
.stTabs [data-baseweb="tab-list"] {{ gap: 4px; border-bottom: 1px solid {BORDER}; }}
.stTabs [data-baseweb="tab"] {{
    height: 42px; border-radius: 10px 10px 0 0; padding: 0 16px; font-weight: 500; color: {MUTED};
}}
.stTabs [aria-selected="true"] {{ color: {NAVY} !important; background: #e4ecf3 !important; font-weight:600 !important; }}

div[data-testid="stMetric"] {{
    background: {PANEL}; border: 1px solid {BORDER}; border-radius: 12px; padding: 0.7rem 0.9rem;
}}
div[data-testid="stMetricLabel"] {{ color: {MUTED}; }}

.footer-note {{ color: {MUTED}; font-size: 0.82rem; }}
hr {{ border-color: {BORDER}; }}
</style>
""", unsafe_allow_html=True)


def style_fig(fig, height=360):
    fig.update_layout(
        template=PLOTLY_TEMPLATE, font=PLOTLY_FONT, height=height,
        margin=dict(l=10, r=10, t=40, b=10),
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        legend=dict(bgcolor="rgba(0,0,0,0)"),
    )
    fig.update_xaxes(showgrid=True, gridcolor="#E3E9EE", zeroline=False)
    fig.update_yaxes(showgrid=True, gridcolor="#E3E9EE", zeroline=False)
    return fig


# ======================================================================================
#  PHYSICS  (Timoshenko bilayer bending + lumped-capacitance heating time)
# ======================================================================================
RHO_C, ALPHA_TH = 1180 * 1500, 1e-7
FEATS = ["h1", "h2", "dT", "Er", "da", "L", "q"]
FEAT_LABELS = {
    "h1": "Layer 1 thickness", "h2": "Layer 2 thickness", "dT": "Temperature rise",
    "Er": "Modulus ratio", "da": "Expansion mismatch", "L": "Strip length", "q": "Heating power",
    "tot": "Total thickness", "m": "Thickness ratio (h1/h2)", "eps": "Strain mismatch (Δα·ΔT)",
    "energy": "Heat per power",
}
ENG = FEATS + ["tot", "m", "eps", "energy"]


def kappa(h1, h2, Er, eps):
    return 6 * Er * h1 * h2 * (h1 + h2) * eps / ((Er * h1 ** 2 - h2 ** 2) ** 2 + 4 * Er * h1 * h2 * (h1 + h2) ** 2)


def angle_deg(h1, h2, Er, eps, L):
    return np.degrees(kappa(h1, h2, Er, eps) * L)


def act_time(h1, h2, dT, q):
    h = (h1 + h2) * 1e-3
    return RHO_C * h * dT / (q * 1e3) + 0.3 * h ** 2 / ALPHA_TH


def feats(d):
    X = d[FEATS].copy()
    X["tot"] = X.h1 + X.h2
    X["m"] = X.h1 / X.h2
    X["eps"] = X.da * X.dT
    X["energy"] = X.tot * X.dT / X.q
    return X[ENG]


def shape_class(a):
    return "Closed loop" if a > 270 else "Semi-circle (C-shape)" if a > 135 else "Mild arc"


SHAPE_COLOR = {"Mild arc": GRN, "Semi-circle (C-shape)": TEAL, "Closed loop": ORG}


# ======================================================================================
#  DATA + MODEL  (cached — generated once per session)
# ======================================================================================
@st.cache_resource(show_spinner="Generating physics-based dataset and training the random forest…")
def load_model():
    rng = np.random.default_rng(42)
    n = 3250
    d = pd.DataFrame({
        "h1": rng.uniform(.5, 2, n), "h2": rng.uniform(.5, 2, n), "dT": rng.uniform(20, 80, n),
        "Er": rng.uniform(.2, 6, n), "da": rng.uniform(1e-4, 8e-4, n),
        "L": rng.uniform(20, 150, n), "q": rng.uniform(1, 20, n),
    })
    d["angle"] = angle_deg(d.h1, d.h2, d.Er, d.da * d.dT, d.L) * rng.normal(1, .02, n)
    d["time"] = act_time(d.h1, d.h2, d.dT, d.q) * rng.normal(1, .03, n)
    d["angle"] = d["angle"].clip(lower=0)

    X, Y = feats(d), d[["angle", "time"]]
    Xtr, Xte, Ytr, Yte = train_test_split(X, Y, test_size=.2, random_state=42)
    m = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1).fit(Xtr, Ytr)
    P = m.predict(Xte)

    acc = dict(
        r2a=r2_score(Yte.angle, P[:, 0]), rmsea=mean_squared_error(Yte.angle, P[:, 0]) ** .5,
        maea=mean_absolute_error(Yte.angle, P[:, 0]),
        r2t=r2_score(Yte.time, P[:, 1]), rmset=mean_squared_error(Yte.time, P[:, 1]) ** .5,
        maet=mean_absolute_error(Yte.time, P[:, 1]), n=len(Yte), ntrain=len(Ytr),
    )
    fi = pd.Series(m.feature_importances_, index=ENG).sort_values(ascending=False)
    test_results = Yte.copy()
    test_results["angle_pred"] = P[:, 0]
    test_results["time_pred"] = P[:, 1]
    return m, acc, d, fi, test_results


model, acc, DATA, FEAT_IMP, TEST = load_model()


def predict(x):
    Xd = feats(pd.DataFrame([x]))[ENG]
    p = model.predict(Xd)[0]
    sd = np.std([t.predict(Xd.values)[0, 0] for t in model.estimators_])
    return p[0], sd, p[1]


# ======================================================================================
#  SIDEBAR — design parameters (state-backed so "Apply" / presets can set them)
# ======================================================================================
DEF = dict(h1=1.0, h2=1.2, dT=50.0, Er=1.2, da=2.5, L=100.0, q=5.0)
for k, v in DEF.items():
    st.session_state.setdefault(k, v)

PRESETS = {
    "— custom —": None,
    "Literature case (Jeong et al. 2020)": dict(h1=1.0, h2=1.0, dT=80.0, Er=5.1, da=0.374, L=40.0, q=4.5),
    "Maximum bend (closed loop)": dict(h1=0.7, h2=1.9, dT=78.0, Er=0.9, da=7.6, L=140.0, q=12.0),
    "Mild arc, fast heating": dict(h1=0.6, h2=0.7, dT=35.0, Er=2.0, da=1.8, L=35.0, q=18.0),
    "Default starting design": DEF,
}

st.sidebar.markdown("### 🎛️ Design parameters")
choice = st.sidebar.selectbox("Load a preset", list(PRESETS.keys()), key="preset_choice")
if choice != "— custom —" and st.sidebar.button("Apply preset ↻", use_container_width=True):
    for k, v in PRESETS[choice].items():
        st.session_state[k] = v

st.sidebar.slider("Layer 1 thickness h₁ (mm)", 0.5, 2.0, step=0.05, key="h1")
st.sidebar.slider("Layer 2 thickness h₂ (mm)", 0.5, 2.0, step=0.05, key="h2")
st.sidebar.slider("Temperature rise ΔT (°C)", 20.0, 80.0, step=1.0, key="dT")
st.sidebar.slider("Modulus ratio E₁/E₂", 0.2, 6.0, step=0.1, key="Er")
st.sidebar.slider("Expansion mismatch Δα (×10⁻⁴ /K)", 1.0, 8.0, step=0.1, key="da")
st.sidebar.slider("Strip length L (mm)", 20.0, 150.0, step=1.0, key="L")
st.sidebar.slider("Heating power q (kW/m²)", 1.0, 20.0, step=0.5, key="q")

S = st.session_state
x = dict(h1=S.h1, h2=S.h2, dT=S.dT, Er=S.Er, da=S.da * 1e-4, L=S.L, q=S.q)

st.sidebar.markdown("---")
st.sidebar.markdown(
    f"""<span class="footer-note">Random-forest surrogate · 100 trees · trained on {acc['ntrain']:,} of
    {acc['ntrain']+acc['n']:,} physics-simulated designs.<br><br>
    B.Tech Project, Dept. of Mechanical Engineering, IIT Patna — Dec 2026.<br>
    Abhimanyu Kumar (2302ME02) · Suryash Raj (2303ME10)</span>""",
    unsafe_allow_html=True,
)

# ======================================================================================
#  HERO BANNER
# ======================================================================================
st.markdown(f"""
<div class="hero">
  <p class="hero-title">🌀 Bilayer Bend Predictor</p>
  <p class="hero-sub">ML surrogate modelling of thermal deformation in 4D-printed shape-memory polymers —
  toward AI-driven digital twins for smart additive manufacturing.</p>
  <div class="hero-tags">
    <span>Random forest · 100 trees</span>
    <span>R² angle {acc['r2a']:.2f}</span>
    <span>R² time {acc['r2t']:.2f}</span>
    <span>{len(DATA):,} simulated designs</span>
  </div>
</div>
""", unsafe_allow_html=True)


# ======================================================================================
#  STRIP DRAWING
# ======================================================================================
def draw_strip(theta, h1, h2, L):
    """Side view of the bent strip. Layer 1 (orange) outside, Layer 2 (blue) inside."""
    th = np.radians(np.clip(theta, 1, 620))
    r = L / th
    s = np.linspace(0, th, 160)
    px, py = r * np.sin(s), r * (1 - np.cos(s))
    ox, oy = np.sin(s), -np.cos(s)
    k = 0.07 * L / (h1 + h2)

    def band(d0, d1):
        return np.vstack([np.c_[px + ox * d0, py + oy * d0], np.c_[px + ox * d1, py + oy * d1][::-1]])

    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    fig.patch.set_alpha(0)
    ax.add_patch(Polygon(band(0, h1 * k), fc=ORG, ec="none", label="Layer 1 (outer)"))
    ax.add_patch(Polygon(band(0, -h2 * k), fc=TEAL, ec="none", label="Layer 2 (inner)"))
    ax.plot(px[0], py[0], marker="o", color=NAVY, ms=5, zorder=5)
    ax.set_aspect("equal")
    ax.autoscale_view()
    ax.axis("off")
    ax.margins(.18)
    ax.legend(loc="lower left", frameon=False, fontsize=9)
    return fig


def gauge(value, maxv, title, color):
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=value,
        title={"text": title, "font": {"size": 13}},
        gauge={
            "axis": {"range": [0, maxv]}, "bar": {"color": color},
            "bgcolor": "white", "borderwidth": 0,
            "steps": [{"range": [0, maxv], "color": "#EEF2F5"}],
        },
    ))
    fig.update_layout(height=190, margin=dict(l=20, r=20, t=40, b=10),
                       paper_bgcolor="rgba(0,0,0,0)", font=PLOTLY_FONT)
    return fig


# ======================================================================================
#  TABS
# ======================================================================================
tab_predict, tab_reverse, tab_param, tab_model, tab_data, tab_valid, tab_theory = st.tabs([
    "🔮 Predict", "🎯 Reverse design", "📈 Parametric study",
    "🧠 Model insights", "🗂️ Dataset", "📚 Validation", "📐 Theory & uses",
])

# ---------------------------------------------------------------- PREDICT -----------
with tab_predict:
    ang_p, sd, t_p = predict(x)
    form = float(angle_deg(x["h1"], x["h2"], x["Er"], x["da"] * x["dT"], x["L"]))
    sc = shape_class(ang_p)

    c1, c2 = st.columns([1.05, 1])
    with c1:
        st.pyplot(draw_strip(ang_p, x["h1"], x["h2"], x["L"]), use_container_width=True)
        st.caption("Layer 1 (orange) expands more under heat, so the strip curls toward Layer 2 (blue).")

    with c2:
        m1, m2 = st.columns(2)
        m1.metric("Predicted bend angle", f"{ang_p:.0f}°", help="Mean prediction across the forest's 100 trees")
        m2.metric("Time to full temperature", f"{t_p:.0f} s")
        st.caption(f"Likely range **{max(ang_p - 2*sd, 0):.0f}° – {ang_p + 2*sd:.0f}°** (±2 tree-spreads, conservative)")

        st.markdown(
            f'<span class="kicker">shape class</span><h3 style="margin-top:2px;color:{SHAPE_COLOR[sc]}">{sc}</h3>',
            unsafe_allow_html=True,
        )

        delta = ang_p - form
        st.info(f"Closed-form Timoshenko formula gives **{form:.0f}°** → surrogate differs by **{delta:+.0f}°** "
                f"({'' if form==0 else f'{delta/form*100:+.1f}%'}).")

        g1, g2 = st.columns(2)
        with g1:
            st.plotly_chart(gauge(min(ang_p, 620), 620, "Bend angle (°)", ORG), use_container_width=True, config={"displayModeBar": False})
        with g2:
            st.plotly_chart(gauge(min(t_p, 400), 400, "Heating time (s)", TEAL), use_container_width=True, config={"displayModeBar": False})

    st.markdown("")
    export = pd.DataFrame([{**x, "da (x1e-4)": x["da"]*1e4, "angle_pred": ang_p, "time_pred_s": t_p,
                             "physics_angle": form, "shape_class": sc}]).drop(columns=["da"])
    st.download_button("⬇️ Export this design + prediction (CSV)", export.to_csv(index=False),
                        file_name="bilayer_design.csv", mime="text/csv")

# ---------------------------------------------------------------- REVERSE -----------
with tab_reverse:
    st.write("Search for layer thicknesses and a temperature rise that reach a **target bend angle**. "
             "Modulus ratio, mismatch, strip length and heating power stay fixed at the sidebar values.")
    target = st.number_input("Target bend angle (°)", 10.0, 700.0, 100.0, step=5.0)
    n_hits = st.slider("Number of candidate designs to show", 1, 8, 3)

    if st.button("🔍 Find designs", type="primary"):
        r = np.random.default_rng()
        cand = pd.DataFrame({"h1": r.uniform(.5, 2, 4000), "h2": r.uniform(.5, 2, 4000), "dT": r.uniform(20, 80, 4000)})
        for k in ("Er", "da", "L", "q"):
            cand[k] = x[k]
        pr = model.predict(feats(cand)[ENG])[:, 0]
        ph = angle_deg(cand.h1, cand.h2, cand.Er, cand.da * cand.dT, cand.L)
        top = np.argsort(np.abs(pr - target))[:n_hits]
        st.session_state["rev"] = pd.DataFrame({
            "Layer 1 (mm)": cand.h1.iloc[top].round(2).values, "Layer 2 (mm)": cand.h2.iloc[top].round(2).values,
            "ΔT (°C)": cand.dT.iloc[top].round(0).values, "Model angle (°)": pr[top].round(0),
            "Physics angle (°)": ph.iloc[top].round(0).values,
            "Shape class": [shape_class(a) for a in pr[top]],
        })

    if "rev" in st.session_state:
        rv = st.session_state["rev"]
        st.dataframe(rv, hide_index=True, use_container_width=True)

        def apply(i):
            S.h1 = float(np.clip(round(rv.iloc[i, 0] / .05) * .05, .5, 2))
            S.h2 = float(np.clip(round(rv.iloc[i, 1] / .05) * .05, .5, 2))
            S.dT = float(rv.iloc[i, 2])

        cols = st.columns(len(rv))
        for i, c in enumerate(cols):
            c.button(f"Apply design {i+1}", on_click=apply, args=(i,), key=f"apply_{i}")

        fig = go.Figure()
        fig.add_hline(y=target, line_dash="dot", line_color=GREY, annotation_text="target")
        fig.add_trace(go.Bar(x=[f"#{i+1}" for i in range(len(rv))], y=rv["Model angle (°)"],
                              name="Model", marker_color=ORG))
        fig.add_trace(go.Bar(x=[f"#{i+1}" for i in range(len(rv))], y=rv["Physics angle (°)"],
                              name="Physics", marker_color=TEAL))
        fig.update_layout(barmode="group", title="Candidate designs vs. target angle")
        st.plotly_chart(style_fig(fig, 320), use_container_width=True)
        st.caption("Targets above the reachable maximum return the closest available design — check the physics column.")

# ---------------------------------------------------------------- PARAMETRIC --------
with tab_param:
    st.write("How the predicted bend angle and heating time move as **one parameter sweeps** while the "
             "others stay at the current sidebar values. Lines are the closed-form physics; markers are the "
             "random-forest surrogate.")
    npts = 40

    def sweep_angle(param, lo, hi, label):
        vals = np.linspace(lo, hi, npts)
        base = {**x}
        rows = []
        for v in vals:
            xx = {**base, param: v}
            phys = float(angle_deg(xx["h1"], xx["h2"], xx["Er"], xx["da"] * xx["dT"], xx["L"]))
            pred, _, _ = predict(xx)
            rows.append((v, phys, pred))
        dfp = pd.DataFrame(rows, columns=[label, "physics", "model"])
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=dfp[label], y=dfp.physics, mode="lines", name="Physics formula",
                                  line=dict(color=TEAL, width=3)))
        fig.add_trace(go.Scatter(x=dfp[label], y=dfp.model, mode="markers", name="Random forest",
                                  marker=dict(color=ORG, size=6)))
        fig.update_layout(title=f"Bend angle vs. {label}", xaxis_title=label, yaxis_title="Bend angle (°)")
        return style_fig(fig, 320)

    cL, cR = st.columns(2)
    with cL:
        st.plotly_chart(sweep_angle("da", 1e-4, 8e-4, "Δα (strain-forming, /K)"), use_container_width=True)
        st.plotly_chart(sweep_angle("L", 20, 150, "Strip length L (mm)"), use_container_width=True)
    with cR:
        st.plotly_chart(sweep_angle("dT", 20, 80, "Temperature rise ΔT (°C)"), use_container_width=True)

        # thickness ratio sweep at fixed total thickness
        tot = x["h1"] + x["h2"]
        ratios = np.linspace(0.3, 3.0, npts)
        rows = []
        for m_ in ratios:
            h1v = tot * m_ / (1 + m_); h2v = tot / (1 + m_)
            phys = float(angle_deg(h1v, h2v, x["Er"], x["da"] * x["dT"], x["L"]))
            pred, _, _ = predict({**x, "h1": h1v, "h2": h2v})
            rows.append((m_, phys, pred))
        dfr = pd.DataFrame(rows, columns=["ratio", "physics", "model"])
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=dfr.ratio, y=dfr.physics, mode="lines", name="Physics formula",
                                  line=dict(color=TEAL, width=3)))
        fig.add_trace(go.Scatter(x=dfr.ratio, y=dfr.model, mode="markers", name="Random forest",
                                  marker=dict(color=ORG, size=6)))
        opt = 1 / np.sqrt(max(x["Er"], 1e-6))
        fig.add_vline(x=opt, line_dash="dot", line_color=GREY, annotation_text="≈1/√(E₁/E₂)")
        fig.update_layout(title="Bend angle vs. thickness ratio h₁/h₂ (fixed total thickness)",
                           xaxis_title="h₁/h₂", yaxis_title="Bend angle (°)")
        st.plotly_chart(style_fig(fig, 320), use_container_width=True)

    st.markdown("#### Heating power & time")
    st.caption("Activation time falls as heating power rises, and rises with thickness and ΔT — the energy-balance fix described in the project (heat needed ÷ power, plus a soak-through delay).")

    def sweep_time(param, lo, hi, label):
        vals = np.linspace(lo, hi, npts)
        rows = []
        for v in vals:
            xx = {**x, param: v}
            _, _, tp = predict(xx)
            phys = float(act_time(xx["h1"], xx["h2"], xx["dT"], xx["q"]))
            rows.append((v, phys, tp))
        dft = pd.DataFrame(rows, columns=[label, "physics", "model"])
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=dft[label], y=dft.physics, mode="lines", name="Physics formula",
                                  line=dict(color=NAVY, width=3)))
        fig.add_trace(go.Scatter(x=dft[label], y=dft.model, mode="markers", name="Random forest",
                                  marker=dict(color=RED, size=6)))
        fig.update_layout(title=f"Heating time vs. {label}", xaxis_title=label, yaxis_title="Time (s)")
        return style_fig(fig, 300)

    c3, c4, c5 = st.columns(3)
    with c3:
        st.plotly_chart(sweep_time("q", 1, 20, "Heating power q (kW/m²)"), use_container_width=True)
    with c4:
        tot_lo, tot_hi = 1.0, 4.0
        vals = np.linspace(tot_lo, tot_hi, npts)
        rows = []
        for v in vals:
            h1v, h2v = v / 2, v / 2
            phys = float(act_time(h1v, h2v, x["dT"], x["q"]))
            _, _, tp = predict({**x, "h1": h1v, "h2": h2v})
            rows.append((v, phys, tp))
        dft2 = pd.DataFrame(rows, columns=["tot", "physics", "model"])
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=dft2.tot, y=dft2.physics, mode="lines", name="Physics formula", line=dict(color=NAVY, width=3)))
        fig.add_trace(go.Scatter(x=dft2.tot, y=dft2.model, mode="markers", name="Random forest", marker=dict(color=RED, size=6)))
        fig.update_layout(title="Heating time vs. total thickness (mm)", xaxis_title="h₁+h₂ (mm)", yaxis_title="Time (s)")
        st.plotly_chart(style_fig(fig, 300), use_container_width=True)
    with c5:
        st.plotly_chart(sweep_time("dT", 20, 80, "Temperature rise ΔT (°C)"), use_container_width=True)

# ---------------------------------------------------------------- MODEL -------------
with tab_model:
    st.markdown("#### Model settings & held-out accuracy")
    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Trees", "100")
    s2.metric("Train / test designs", f"{acc['ntrain']:,} / {acc['n']:,}")
    s3.metric("Random seed", "42")
    s4.metric("Input features", f"{len(ENG)}")
    st.caption(f"{len(ENG)} input features to the forest: 7 raw design variables + 4 physics-engineered ones "
               "(total thickness, thickness ratio, strain mismatch, heat per power).")

    a1, a2, a3, a4 = st.columns(4)
    a1.metric("R² — bend angle", f"{acc['r2a']:.3f}")
    a2.metric("RMSE — bend angle", f"{acc['rmsea']:.1f}°")
    a3.metric("R² — heating time", f"{acc['r2t']:.3f}")
    a4.metric("MAE — heating time", f"{acc['maet']:.1f} s")
    st.caption(f"Evaluated on {acc['n']} designs the forest never trained on. "
               f"Mean absolute error on bend angle: {acc['maea']:.1f}°.")

    st.markdown("#### Feature importance")
    fi_df = FEAT_IMP.rename(index=FEAT_LABELS).reset_index()
    fi_df.columns = ["feature", "importance"]
    fig = go.Figure(go.Bar(x=fi_df.importance, y=fi_df.feature, orientation="h",
                            marker_color=[ORG if i < 2 else TEAL for i in range(len(fi_df))]))
    fig.update_layout(title="Random-forest feature importance", yaxis=dict(autorange="reversed"),
                       xaxis_title="Importance")
    st.plotly_chart(style_fig(fig, 380), use_container_width=True)
    st.caption("Strain mismatch (Δα·ΔT) and heat-per-power rank highest: they combine the raw inputs that "
               "drive bend angle and heating time.")

    st.markdown("#### Predicted vs. actual (held-out test set)")
    c1, c2 = st.columns(2)
    with c1:
        fig = go.Figure()
        fig.add_trace(go.Scattergl(x=TEST.angle, y=TEST.angle_pred, mode="markers",
                                    marker=dict(color=ORG, size=5, opacity=0.55), name="designs"))
        lim = [0, max(TEST.angle.max(), TEST.angle_pred.max())]
        fig.add_trace(go.Scatter(x=lim, y=lim, mode="lines", line=dict(color=GREY, dash="dot"), name="y = x"))
        fig.update_layout(title="Bend angle: predicted vs. actual", xaxis_title="Actual (°)", yaxis_title="Predicted (°)")
        st.plotly_chart(style_fig(fig, 340), use_container_width=True)
    with c2:
        fig = go.Figure()
        fig.add_trace(go.Scattergl(x=TEST.time, y=TEST.time_pred, mode="markers",
                                    marker=dict(color=TEAL, size=5, opacity=0.55), name="designs"))
        lim = [0, max(TEST.time.max(), TEST.time_pred.max())]
        fig.add_trace(go.Scatter(x=lim, y=lim, mode="lines", line=dict(color=GREY, dash="dot"), name="y = x"))
        fig.update_layout(title="Heating time: predicted vs. actual", xaxis_title="Actual (s)", yaxis_title="Predicted (s)")
        st.plotly_chart(style_fig(fig, 340), use_container_width=True)

    st.markdown("#### Error analysis")
    rel_err = (TEST.angle_pred - TEST.angle).abs() / TEST.angle.clip(lower=1) * 100
    fig = go.Figure(go.Scattergl(x=TEST.angle, y=rel_err, mode="markers",
                                  marker=dict(color=RED, size=5, opacity=0.5)))
    fig.update_layout(title="Relative error of predicted bend angle vs. actual angle",
                       xaxis_title="Actual bend angle (°)", yaxis_title="Relative error (%)")
    st.plotly_chart(style_fig(fig, 320), use_container_width=True)
    st.caption("Error is largest relative to the angle when the bend is small, where measurement/simulation "
               "noise is a bigger share of the signal — consistent with the project's error analysis.")

# ---------------------------------------------------------------- DATASET -----------
with tab_data:
    st.markdown("#### Synthetic dataset")
    d1, d2, d3, d4 = st.columns(4)
    d1.metric("Designs", f"{len(DATA):,}")
    d2.metric("Inputs", "7")
    d3.metric("Outputs", "2")
    d4.metric("Train / test split", "80 / 20")
    st.caption("Noise model: σ = 0.02 (2%) on bend angle, σ = 0.03 (3%) on heating time — applied multiplicatively "
               "to the closed-form physics to emulate print-to-print and measurement variability.")

    c1, c2 = st.columns(2)
    with c1:
        fig = go.Figure(go.Histogram(x=DATA.angle, nbinsx=50, marker_color=ORG))
        fig.update_layout(title=f"Bend-angle distribution (median {DATA.angle.median():.0f}°)",
                           xaxis_title="Bend angle (°)", yaxis_title="Count")
        st.plotly_chart(style_fig(fig, 320), use_container_width=True)
    with c2:
        fig = go.Figure(go.Histogram(x=DATA.time, nbinsx=50, marker_color=TEAL))
        fig.update_layout(title=f"Heating-time distribution (median {DATA.time.median():.0f} s)",
                           xaxis_title="Time (s)", yaxis_title="Count")
        st.plotly_chart(style_fig(fig, 320), use_container_width=True)

    st.caption(f"Bend angle spans {DATA.angle.min():.0f}–{DATA.angle.max():.0f}°; "
               f"heating time spans {DATA.time.min():.0f}–{DATA.time.max():.0f} s.")

    st.markdown("#### Sample of the generated designs")
    st.dataframe(DATA.sample(12, random_state=1).round(4).reset_index(drop=True), use_container_width=True)
    st.download_button("⬇️ Download full dataset (CSV)", DATA.to_csv(index=False),
                        file_name="bilayer_dataset.csv", mime="text/csv")

# ---------------------------------------------------------------- VALIDATION --------
with tab_valid:
    st.markdown("#### Validation against published literature")
    r_paper, L_p, n_p, eps_p = 48.6, 40.0, 5.1, 0.0374
    xp = dict(h1=1.0, h2=1.0, dT=80.0, Er=n_p, da=eps_p / 80, L=L_p, q=4.5)
    a_sur = predict(xp)[0]
    a_form = float(angle_deg(1, 1, n_p, eps_p, L_p))
    a_paper = float(np.degrees(L_p / r_paper))

    st.write("**Jeong et al., Scientific Reports 10, 6258 (2020)**: 2 mm thick, 40 mm long strip, "
             "modulus ratio 5.1, strain mismatch 0.0374 (7.5% programming strain), layers assumed equal.")

    comp = pd.DataFrame({
        "Source": ["Paper (analytical, radius 48.6 mm)", "Timoshenko formula, equal layers", "This surrogate"],
        "Bend angle (°)": [round(a_paper), round(a_form), round(a_sur)],
        "Difference from paper": ["–", f"{(a_form/a_paper-1)*100:+.0f}%", f"{(a_sur/a_paper-1)*100:+.0f}%"],
    })
    st.dataframe(comp, hide_index=True, use_container_width=True)

    fig = go.Figure(go.Bar(x=comp.Source, y=comp["Bend angle (°)"], marker_color=[GREY, TEAL, ORG]))
    fig.update_layout(title="Bend angle: literature vs. formula vs. surrogate", yaxis_title="Bend angle (°)")
    st.plotly_chart(style_fig(fig, 320), use_container_width=True)

    st.warning("Validated against **one analytical data point**, not raw printed experiments. Training ranges "
               "were widened so this case lies inside them; printed samples are needed for full validation.")

    st.markdown("#### Why the heating-time model needed a fix")
    st.write(
        "- **First version:** time depended only on thickness — but stronger heating should reach the target "
        "temperature faster, which that version couldn't show.\n"
        "- **Fix:** add heating power *q* as an explicit input and use an energy balance — heat needed ÷ power, "
        "plus a soak-through delay set by thermal diffusion.\n"
        "- **Result:** activation time now falls with power, and rises with thickness and ΔT — see the "
        "*Parametric study* tab."
    )

# ---------------------------------------------------------------- THEORY ------------
with tab_theory:
    st.markdown("#### Governing equations")
    st.write("**Curvature and bend angle (Timoshenko bimetal theory)**")
    st.latex(r"\kappa = \frac{6\,E_r\,h_1 h_2 (h_1+h_2)\,\varepsilon}"
             r"{\left(E_r h_1^2 - h_2^2\right)^2 + 4\,E_r\,h_1 h_2 (h_1+h_2)^2}, \qquad "
             r"\theta = \kappa L \cdot \frac{180}{\pi}")
    st.write("**Strain mismatch:**")
    st.latex(r"\varepsilon = \Delta\alpha \cdot \Delta T")
    st.write("**Heating / activation time (energy balance + Fourier soak-through delay):**")
    st.latex(r"t = \frac{\rho c_p\,h\,\Delta T}{q} + 0.3\,\frac{h^2}{\alpha_{th}}")

    st.caption(
        "Symbols — E₁, E₂: layer stiffness (only the ratio Eᵣ = E₁/E₂ matters) · h₁, h₂: layer thicknesses · "
        "Δα: expansion mismatch · ΔT: temperature rise · L: strip length · ρ, c_p: density & specific heat · "
        "α_th: thermal diffusivity · q: heating power (kW/m²)."
    )
    st.info("**Shape classes** — below 135°: mild arc · 135°–270°: semi-circle (C-shape) · above 270°: closed loop.")

    st.markdown("#### Applications of fast bend/time prediction")
    ap1, ap2, ap3, ap4 = st.columns(4)
    with ap1:
        st.markdown("**🩺 Medical**")
        st.caption("Stents and implants that open at body temperature.")
    with ap2:
        st.markdown("**🛰️ Space**")
        st.caption("Panels that unfold when warmed by sunlight.")
    with ap3:
        st.markdown("**🤖 Soft robotics**")
        st.caption("Grippers that curl on command when heated.")
    with ap4:
        st.markdown("**📦 Smart products**")
        st.caption("Self-assembling packaging and structures.")

    st.markdown("#### Why a surrogate, and where it fits")
    st.write(
        "Finite-element simulation of a single design takes hours, and print-and-test trials cost material and "
        "time. With seven coupled parameters (thicknesses, stiffness ratio, expansion mismatch, temperature rise, "
        "length, heating power) and no open dataset for 4D-printed bilayers, a trained surrogate that answers in "
        "milliseconds is exactly what a **digital twin** needs to sit inside a real-time virtual replica of the "
        "manufacturing process."
    )

    st.markdown("#### References")
    st.markdown(
        "1. Timoshenko, S. (1925). *Analysis of bi-metal thermostats.* J. Opt. Soc. Am. 11, 233–255.\n"
        "2. Jeong, H. Y. et al. (2020). *Multicolor 4D printing of shape-memory polymers.* Sci. Rep. 10, 6258.\n"
        "3. Breiman, L. (2001). *Random forests.* Machine Learning 45, 5–32.\n"
        "4. Pedregosa, F. et al. (2011). *Scikit-learn: Machine learning in Python.* JMLR 12, 2825–2830."
    )

st.markdown("---")
st.markdown(
    '<p class="footer-note">Trained on simulated, physics-based data — reproduces the theory but has not been '
    'checked against printed parts. Built with Streamlit, scikit-learn and Plotly.</p>',
    unsafe_allow_html=True,
)
