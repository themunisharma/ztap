"""
ZeroTrust Access Platform (ZTAP)
--------------------------------
An interactive, graphical simulator of a Zero Trust Network Access (ZTNA)
risk-based policy engine, built with Streamlit.

Run:    streamlit run app.py
"""

import random
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ============================================================
# PAGE CONFIG
# ============================================================
st.set_page_config(
    page_title="ZeroTrust Access Platform",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================
# STATIC CONFIG
# ============================================================
PARAM_LABELS = {
    "device": "Device Trust",
    "auth": "Identity & Auth Strength",
    "network": "Network / Location",
    "behavior": "Behavioral Anomaly (UEBA)",
    "time": "Temporal Risk",
    "resource": "Resource Sensitivity",
}
PARAM_ORDER = ["device", "auth", "network", "behavior", "time", "resource"]

DEFAULT_WEIGHTS = {"device": 20, "auth": 20, "network": 15, "behavior": 20, "time": 10, "resource": 15}

NETWORK_RISK_MAP = {
    "Corporate Network (Trusted)": 5,
    "Trusted VPN": 15,
    "Home Wi-Fi": 35,
    "Public Wi-Fi": 60,
    "Unknown / Unrecognized Network": 80,
    "Tor / Anonymizing Proxy": 95,
}

RESOURCE_RISK_MAP = {
    "Public": 5,
    "Internal": 30,
    "Confidential": 60,
    "Restricted": 85,
    "Mission-Critical": 100,
}

LOG_COLUMNS = [
    "timestamp", "user_id",
    "device_risk", "auth_risk", "network_risk", "behavior_risk", "time_risk", "resource_risk",
    "risk_score", "decision", "network_type", "resource_sensitivity",
]

# ============================================================
# SESSION STATE INITIALIZATION (must happen before widgets are created)
# ============================================================
DEFAULT_INPUTS = {
    "user_id": "employee_01",
    "os_patched": True,
    "av_active": True,
    "disk_encrypted": True,
    "device_not_compromised": True,
    "mfa_enabled": True,
    "password_recent": True,
    "failed_attempts": 0,
    "network_type": "Corporate Network (Trusted)",
    "geo_anomaly": False,
    "behavior_anomaly": 10,
    "access_hour": 10,
    "weekend_access": False,
    "resource_sensitivity": "Internal",
}

for k, v in DEFAULT_INPUTS.items():
    st.session_state.setdefault(k, v)

st.session_state.setdefault("weights", DEFAULT_WEIGHTS.copy())
st.session_state.setdefault("thresholds", {"allow": 30, "mfa": 60, "restricted": 80})
st.session_state.setdefault("log", pd.DataFrame(columns=LOG_COLUMNS))
st.session_state.setdefault("last_result", None)


# ============================================================
# RISK ENGINE
# ============================================================
def compute_device_risk():
    checks = [
        st.session_state.os_patched,
        st.session_state.av_active,
        st.session_state.disk_encrypted,
        st.session_state.device_not_compromised,
    ]
    trust = (sum(bool(c) for c in checks) / len(checks)) * 100
    return round(100 - trust, 1)


def compute_auth_risk():
    trust = 0
    if st.session_state.mfa_enabled:
        trust += 50
    if st.session_state.password_recent:
        trust += 20
    trust += max(0, 30 - st.session_state.failed_attempts * 3)
    trust = min(trust, 100)
    return round(100 - trust, 1)


def compute_network_risk():
    base = NETWORK_RISK_MAP.get(st.session_state.network_type, 50)
    if st.session_state.geo_anomaly:
        base += 25
    return round(min(base, 100), 1)


def compute_behavior_risk():
    return round(float(st.session_state.behavior_anomaly), 1)


def compute_time_risk():
    hour = st.session_state.access_hour
    if 9 <= hour <= 18:
        base = 10
    elif 6 <= hour < 9 or 18 < hour < 22:
        base = 40
    else:
        base = 80
    if st.session_state.weekend_access:
        base += 15
    return round(min(base, 100), 1)


def compute_resource_risk():
    return float(RESOURCE_RISK_MAP.get(st.session_state.resource_sensitivity, 50))


def compute_all_raw_scores():
    return {
        "device": compute_device_risk(),
        "auth": compute_auth_risk(),
        "network": compute_network_risk(),
        "behavior": compute_behavior_risk(),
        "time": compute_time_risk(),
        "resource": compute_resource_risk(),
    }


def compute_weighted_risk(raw_scores: dict, weights: dict):
    total_weight = sum(weights.values())
    if total_weight <= 0:
        total_weight = 1
    contributions = {k: raw_scores[k] * weights[k] / total_weight for k in raw_scores}
    risk_score = round(sum(contributions.values()), 1)
    return risk_score, contributions


def decision_from_score(score: float, thresholds: dict):
    if score < thresholds["allow"]:
        return "ALLOW", "✅", "#1DB954"
    elif score < thresholds["mfa"]:
        return "STEP-UP MFA REQUIRED", "🔐", "#F2A900"
    elif score < thresholds["restricted"]:
        return "RESTRICTED / LIMITED SESSION", "⚠️", "#FF7A00"
    else:
        return "DENY & ALERT SOC", "⛔", "#E63946"


# ============================================================
# SCENARIO PRESETS (button callbacks — must mutate session_state
# BEFORE the widgets are instantiated, which is guaranteed since
# on_click callbacks run prior to the script re-run)
# ============================================================
def apply_scenario(name: str):
    if name == "trusted":
        st.session_state.update({
            "os_patched": True, "av_active": True, "disk_encrypted": True, "device_not_compromised": True,
            "mfa_enabled": True, "password_recent": True, "failed_attempts": 0,
            "network_type": "Corporate Network (Trusted)", "geo_anomaly": False,
            "behavior_anomaly": 5, "access_hour": 10, "weekend_access": False,
            "resource_sensitivity": "Internal", "user_id": "employee_trusted",
        })
    elif name == "insider":
        st.session_state.update({
            "os_patched": True, "av_active": True, "disk_encrypted": False, "device_not_compromised": True,
            "mfa_enabled": True, "password_recent": False, "failed_attempts": 2,
            "network_type": "Home Wi-Fi", "geo_anomaly": False,
            "behavior_anomaly": 55, "access_hour": 21, "weekend_access": False,
            "resource_sensitivity": "Confidential", "user_id": "employee_insider",
        })
    elif name == "attacker":
        st.session_state.update({
            "os_patched": False, "av_active": False, "disk_encrypted": False, "device_not_compromised": False,
            "mfa_enabled": False, "password_recent": False, "failed_attempts": 9,
            "network_type": "Tor / Anonymizing Proxy", "geo_anomaly": True,
            "behavior_anomaly": 95, "access_hour": 3, "weekend_access": True,
            "resource_sensitivity": "Mission-Critical", "user_id": "unknown_actor",
        })
    elif name == "random":
        st.session_state.update({
            "os_patched": random.choice([True, False]),
            "av_active": random.choice([True, False]),
            "disk_encrypted": random.choice([True, False]),
            "device_not_compromised": random.choice([True, False]),
            "mfa_enabled": random.choice([True, False]),
            "password_recent": random.choice([True, False]),
            "failed_attempts": random.randint(0, 10),
            "network_type": random.choice(list(NETWORK_RISK_MAP.keys())),
            "geo_anomaly": random.choice([True, False]),
            "behavior_anomaly": random.randint(0, 100),
            "access_hour": random.randint(0, 23),
            "weekend_access": random.choice([True, False]),
            "resource_sensitivity": random.choice(list(RESOURCE_RISK_MAP.keys())),
            "user_id": f"user_{random.randint(1000,9999)}",
        })


def log_current_request(raw_scores, risk_score, decision):
    row = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "user_id": st.session_state.user_id,
        "device_risk": raw_scores["device"],
        "auth_risk": raw_scores["auth"],
        "network_risk": raw_scores["network"],
        "behavior_risk": raw_scores["behavior"],
        "time_risk": raw_scores["time"],
        "resource_risk": raw_scores["resource"],
        "risk_score": risk_score,
        "decision": decision,
        "network_type": st.session_state.network_type,
        "resource_sensitivity": st.session_state.resource_sensitivity,
    }
    st.session_state.log = pd.concat(
        [st.session_state.log, pd.DataFrame([row])], ignore_index=True
    )


def generate_batch_traffic(n=50):
    rows = []
    for i in range(n):
        raw = {
            "device": round(np.clip(np.random.normal(30, 25), 0, 100), 1),
            "auth": round(np.clip(np.random.normal(30, 25), 0, 100), 1),
            "network": round(np.clip(np.random.normal(35, 25), 0, 100), 1),
            "behavior": round(np.clip(np.random.normal(25, 25), 0, 100), 1),
            "time": round(np.clip(np.random.normal(30, 20), 0, 100), 1),
            "resource": float(random.choice(list(RESOURCE_RISK_MAP.values()))),
        }
        score, _ = compute_weighted_risk(raw, st.session_state.weights)
        decision, _, _ = decision_from_score(score, st.session_state.thresholds)
        rows.append({
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "user_id": f"sim_user_{i+1}",
            "device_risk": raw["device"], "auth_risk": raw["auth"], "network_risk": raw["network"],
            "behavior_risk": raw["behavior"], "time_risk": raw["time"], "resource_risk": raw["resource"],
            "risk_score": score, "decision": decision,
            "network_type": random.choice(list(NETWORK_RISK_MAP.keys())),
            "resource_sensitivity": random.choice(list(RESOURCE_RISK_MAP.keys())),
        })
    st.session_state.log = pd.concat([st.session_state.log, pd.DataFrame(rows)], ignore_index=True)


# ============================================================
# CHART HELPERS
# ============================================================
def gauge_chart(score, thresholds):
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=score,
        number={"suffix": " / 100", "font": {"size": 40}},
        title={"text": "Composite Risk Score", "font": {"size": 18}},
        gauge={
            "axis": {"range": [0, 100], "tickwidth": 1},
            "bar": {"color": "#111111", "thickness": 0.25},
            "steps": [
                {"range": [0, thresholds["allow"]], "color": "#1DB954"},
                {"range": [thresholds["allow"], thresholds["mfa"]], "color": "#F2A900"},
                {"range": [thresholds["mfa"], thresholds["restricted"]], "color": "#FF7A00"},
                {"range": [thresholds["restricted"], 100], "color": "#E63946"},
            ],
            "threshold": {
                "line": {"color": "black", "width": 3},
                "thickness": 0.8,
                "value": score,
            },
        },
    ))
    fig.update_layout(height=300, margin=dict(l=20, r=20, t=50, b=10))
    return fig


def radar_chart(raw_scores):
    labels = [PARAM_LABELS[k] for k in PARAM_ORDER]
    values = [raw_scores[k] for k in PARAM_ORDER]
    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(
        r=values + [values[0]],
        theta=labels + [labels[0]],
        fill="toself",
        name="Risk contribution",
        line_color="#E63946",
    ))
    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
        showlegend=False,
        height=380,
        margin=dict(l=40, r=40, t=30, b=30),
    )
    return fig


def contribution_bar(contributions):
    df = pd.DataFrame({
        "Parameter": [PARAM_LABELS[k] for k in PARAM_ORDER],
        "Weighted Contribution": [round(contributions[k], 1) for k in PARAM_ORDER],
    }).sort_values("Weighted Contribution", ascending=True)
    fig = px.bar(
        df, x="Weighted Contribution", y="Parameter", orientation="h",
        color="Weighted Contribution", color_continuous_scale=["#1DB954", "#F2A900", "#E63946"],
        text="Weighted Contribution",
    )
    fig.update_layout(height=320, margin=dict(l=10, r=10, t=20, b=10), coloraxis_showscale=False)
    return fig


# ============================================================
# CUSTOM STYLE
# ============================================================
st.markdown("""
<style>
.decision-banner {
    padding: 1.1rem 1.4rem; border-radius: 12px; font-size: 1.35rem;
    font-weight: 700; color: white; text-align: center; margin-bottom: 0.8rem;
}
.metric-card {
    background: rgba(120,120,120,0.08); border-radius: 10px; padding: 0.8rem 1rem;
    border: 1px solid rgba(120,120,120,0.2);
}
</style>
""", unsafe_allow_html=True)

st.title("🛡️ ZeroTrust Access Platform")
st.caption("A live, interactive Zero Trust Network Access (ZTNA) risk-scoring & policy-decision engine — *\"Never trust, always verify.\"*")

tab_sim, tab_dash, tab_policy, tab_arch = st.tabs(
    ["🔍 Live Access Simulator", "📊 Risk Analytics Dashboard", "⚙️ Policy Engine", "📘 Architecture & Concept"]
)

# ============================================================
# TAB 1 — LIVE SIMULATOR
# ============================================================
with tab_sim:
    st.subheader("Simulate an Access Request")

    preset_cols = st.columns(4)
    preset_cols[0].button("🟢 Trusted Employee", use_container_width=True, on_click=apply_scenario, args=("trusted",))
    preset_cols[1].button("🟡 Suspicious Insider", use_container_width=True, on_click=apply_scenario, args=("insider",))
    preset_cols[2].button("🔴 External Attacker", use_container_width=True, on_click=apply_scenario, args=("attacker",))
    preset_cols[3].button("🎲 Randomize", use_container_width=True, on_click=apply_scenario, args=("random",))

    st.divider()
    col_in, col_out = st.columns([1.1, 1.4], gap="large")

    with col_in:
        st.text_input("User ID", key="user_id")

        with st.expander("💻 Device Trust", expanded=True):
            st.checkbox("OS fully patched", key="os_patched")
            st.checkbox("Antivirus / EDR active", key="av_active")
            st.checkbox("Disk encrypted", key="disk_encrypted")
            st.checkbox("Not rooted / jailbroken", key="device_not_compromised")

        with st.expander("🔑 Identity & Auth Strength", expanded=True):
            st.checkbox("MFA enabled", key="mfa_enabled")
            st.checkbox("Password changed within 90 days", key="password_recent")
            st.slider("Recent failed login attempts", 0, 10, key="failed_attempts")

        with st.expander("🌐 Network / Location", expanded=True):
            st.selectbox("Network type", list(NETWORK_RISK_MAP.keys()), key="network_type")
            st.checkbox("Login from unusual / new geolocation", key="geo_anomaly")

        with st.expander("📈 Behavioral Anomaly (UEBA)", expanded=True):
            st.slider("Deviation from normal behavior baseline", 0, 100, key="behavior_anomaly")

        with st.expander("🕒 Temporal Risk", expanded=True):
            st.slider("Access hour (24h)", 0, 23, key="access_hour")
            st.checkbox("Weekend access", key="weekend_access")

        with st.expander("📁 Resource Sensitivity", expanded=True):
            st.selectbox("Resource being accessed", list(RESOURCE_RISK_MAP.keys()), key="resource_sensitivity")

        evaluate_col, log_col = st.columns(2)
        evaluate_clicked = evaluate_col.button("⚡ Evaluate Access Request", type="primary", use_container_width=True)
        auto_log = log_col.checkbox("Auto-log every evaluation", value=True)

    raw_scores = compute_all_raw_scores()
    risk_score, contributions = compute_weighted_risk(raw_scores, st.session_state.weights)
    decision_text, decision_icon, decision_color = decision_from_score(risk_score, st.session_state.thresholds)

    if evaluate_clicked:
        st.session_state.last_result = (raw_scores, risk_score, decision_text)
        if auto_log:
            log_current_request(raw_scores, risk_score, decision_text)

    with col_out:
        st.markdown(
            f'<div class="decision-banner" style="background-color:{decision_color};">'
            f'{decision_icon} {decision_text}</div>',
            unsafe_allow_html=True,
        )
        st.plotly_chart(gauge_chart(risk_score, st.session_state.thresholds), use_container_width=True)

        m1, m2, m3 = st.columns(3)
        m1.metric("Risk Score", f"{risk_score}/100")
        top_factor = max(contributions, key=contributions.get)
        m2.metric("Top Risk Driver", PARAM_LABELS[top_factor])
        m3.metric("Logged Requests", len(st.session_state.log))

        st.plotly_chart(radar_chart(raw_scores), use_container_width=True)
        st.plotly_chart(contribution_bar(contributions), use_container_width=True)

        with st.expander("🧠 Why this decision? (explainability)"):
            sorted_factors = sorted(contributions.items(), key=lambda x: x[1], reverse=True)
            for k, v in sorted_factors:
                st.write(f"- **{PARAM_LABELS[k]}**: raw risk {raw_scores[k]}/100 → weighted contribution **{round(v,1)}** points")

        if not evaluate_clicked:
            st.info("Adjust the parameters on the left and click **Evaluate Access Request** to log this decision, or watch the live gauge update as you move the controls.")

# ============================================================
# TAB 2 — ANALYTICS DASHBOARD
# ============================================================
with tab_dash:
    st.subheader("Access Request Log & Analytics")

    top_cols = st.columns([1, 1, 1, 2])
    if top_cols[0].button("➕ Simulate 50 Requests"):
        generate_batch_traffic(50)
    if top_cols[1].button("➕ Simulate 200 Requests"):
        generate_batch_traffic(200)
    if top_cols[2].button("🗑️ Clear Log"):
        st.session_state.log = pd.DataFrame(columns=LOG_COLUMNS)

    log_df = st.session_state.log

    if log_df.empty:
        st.info("No requests logged yet. Evaluate a request in the **Live Access Simulator** tab, or click a **Simulate** button above to generate demo traffic.")
    else:
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Total Requests", len(log_df))
        k2.metric("Allow Rate", f"{(log_df['decision']=='ALLOW').mean()*100:.1f}%")
        k3.metric("Deny Rate", f"{(log_df['decision']=='DENY & ALERT SOC').mean()*100:.1f}%")
        k4.metric("Avg Risk Score", f"{log_df['risk_score'].mean():.1f}")

        c1, c2 = st.columns(2)
        with c1:
            fig_line = px.line(log_df.reset_index(), x="index", y="risk_score", markers=True,
                                title="Risk Score Trend Over Requests",
                                labels={"index": "Request #", "risk_score": "Risk Score"})
            fig_line.add_hline(y=st.session_state.thresholds["allow"], line_dash="dot", line_color="#1DB954")
            fig_line.add_hline(y=st.session_state.thresholds["mfa"], line_dash="dot", line_color="#F2A900")
            fig_line.add_hline(y=st.session_state.thresholds["restricted"], line_dash="dot", line_color="#E63946")
            st.plotly_chart(fig_line, use_container_width=True)

        with c2:
            fig_pie = px.pie(log_df, names="decision", title="Decision Distribution", hole=0.45,
                              color="decision",
                              color_discrete_map={
                                  "ALLOW": "#1DB954",
                                  "STEP-UP MFA REQUIRED": "#F2A900",
                                  "RESTRICTED / LIMITED SESSION": "#FF7A00",
                                  "DENY & ALERT SOC": "#E63946",
                              })
            st.plotly_chart(fig_pie, use_container_width=True)

        c3, c4 = st.columns(2)
        with c3:
            avg_by_resource = log_df.groupby("resource_sensitivity")["risk_score"].mean().reset_index()
            fig_res = px.bar(avg_by_resource, x="resource_sensitivity", y="risk_score",
                              title="Avg Risk Score by Resource Sensitivity", color="risk_score",
                              color_continuous_scale=["#1DB954", "#E63946"])
            fig_res.update_layout(coloraxis_showscale=False)
            st.plotly_chart(fig_res, use_container_width=True)

        with c4:
            avg_by_network = log_df.groupby("network_type")["risk_score"].mean().reset_index()
            fig_net = px.bar(avg_by_network, x="network_type", y="risk_score",
                              title="Avg Risk Score by Network Type", color="risk_score",
                              color_continuous_scale=["#1DB954", "#E63946"])
            fig_net.update_layout(coloraxis_showscale=False, xaxis_tickangle=-30)
            st.plotly_chart(fig_net, use_container_width=True)

        st.markdown("#### Full Request Log")
        st.dataframe(log_df.sort_index(ascending=False), use_container_width=True, height=300)

        st.download_button(
            "⬇️ Download Log as CSV",
            data=log_df.to_csv(index=False).encode("utf-8"),
            file_name="ztap_access_log.csv",
            mime="text/csv",
        )

# ============================================================
# TAB 3 — POLICY ENGINE CONFIG
# ============================================================
with tab_policy:
    st.subheader("Adaptive Policy Engine Configuration")
    st.caption("Tune how much each signal contributes to the composite risk score, and where the decision boundaries sit. Changes apply instantly across the platform.")

    st.markdown("##### Parameter Weights")
    st.caption("Weights are automatically normalized, so they don't need to sum to exactly 100.")
    wcols = st.columns(3)
    new_weights = {}
    for i, k in enumerate(PARAM_ORDER):
        with wcols[i % 3]:
            new_weights[k] = st.slider(PARAM_LABELS[k], 0, 100, st.session_state.weights[k], key=f"w_{k}")
    total_w = sum(new_weights.values())
    st.caption(f"Current total weight: {total_w} → normalized to 100 internally.")
    if st.button("💾 Apply Weights"):
        st.session_state.weights = new_weights
        st.success("Weights updated.")

    st.divider()
    st.markdown("##### Decision Thresholds")
    t1, t2, t3 = st.columns(3)
    thr_allow = t1.slider("ALLOW below", 0, 100, st.session_state.thresholds["allow"])
    thr_mfa = t2.slider("STEP-UP MFA below", 0, 100, st.session_state.thresholds["mfa"])
    thr_restricted = t3.slider("RESTRICTED below (else DENY)", 0, 100, st.session_state.thresholds["restricted"])

    if st.button("💾 Apply Thresholds", type="primary"):
        if thr_allow < thr_mfa < thr_restricted:
            st.session_state.thresholds = {"allow": thr_allow, "mfa": thr_mfa, "restricted": thr_restricted}
            st.success("Thresholds updated.")
        else:
            st.error("Thresholds must be strictly increasing: ALLOW < MFA < RESTRICTED.")

    st.divider()
    st.markdown("##### Current Policy Snapshot")
    snap = pd.DataFrame({
        "Parameter": [PARAM_LABELS[k] for k in PARAM_ORDER],
        "Weight": [st.session_state.weights[k] for k in PARAM_ORDER],
    })
    st.dataframe(snap, use_container_width=True, hide_index=True)
    st.json(st.session_state.thresholds)

# ============================================================
# TAB 4 — ARCHITECTURE
# ============================================================
with tab_arch:
    st.subheader("Zero Trust Architecture — Concept Overview")

    st.markdown("""
Zero Trust is a security model built on the principle **"never trust, always verify."**
Instead of granting broad access once a user is inside the network perimeter, every
access request is continuously evaluated using contextual risk signals before being
granted, challenged, restricted, or denied — regardless of whether the request comes
from inside or outside the corporate network. This platform follows the core ideas of
the **NIST SP 800-207** Zero Trust Architecture model.
""")

    fig = go.Figure()
    boxes = [
        (0.02, 0.55, 0.22, 0.85, "Subject\n(User + Device)", "#4361EE"),
        (0.30, 0.55, 0.50, 0.85, "Policy Decision Point\n(Risk Engine)", "#E63946"),
        (0.58, 0.55, 0.78, 0.85, "Policy Enforcement Point\n(Gateway)", "#F2A900"),
        (0.86, 0.55, 0.98, 0.85, "Resource", "#1DB954"),
        (0.30, 0.10, 0.50, 0.40, "Signals:\nDevice · Identity · Network\nBehavior · Time · Sensitivity", "#6c757d"),
    ]
    for x0, y0, x1, y1, label, color in boxes:
        fig.add_shape(type="rect", x0=x0, y0=y0, x1=x1, y1=y1,
                       line=dict(color=color, width=2), fillcolor=color, opacity=0.18)
        fig.add_annotation(x=(x0 + x1) / 2, y=(y0 + y1) / 2, text=label.replace("\n", "<br>"),
                            showarrow=False, font=dict(size=12, color="#222"))

    arrows = [(0.22, 0.7, 0.30, 0.7), (0.50, 0.7, 0.58, 0.7), (0.78, 0.7, 0.86, 0.7), (0.40, 0.40, 0.40, 0.55)]
    for x0, y0, x1, y1 in arrows:
        fig.add_annotation(x=x1, y=y1, ax=x0, ay=y0, xref="x", yref="y", axref="x", ayref="y",
                            showarrow=True, arrowhead=3, arrowsize=1.2, arrowwidth=2, arrowcolor="#333")

    fig.update_xaxes(visible=False, range=[0, 1])
    fig.update_yaxes(visible=False, range=[0, 1])
    fig.update_layout(height=380, margin=dict(l=10, r=10, t=10, b=10), plot_bgcolor="white")
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("""
**How a request flows through this platform:**
1. A **Subject** (a user on a device) requests access to a **Resource**.
2. The **Policy Decision Point** collects six real-time signals — device trust, identity/auth
   strength, network/location trust, behavioral anomaly (UEBA), temporal risk, and resource
   sensitivity — and computes a weighted **composite risk score (0–100)**.
3. The **Policy Enforcement Point** applies the decision: **Allow**, **Step-up MFA**,
   **Restrict**, or **Deny & Alert SOC** — enforced per request, not per session.
4. Every decision is logged for audit, analytics, and continuous policy tuning.

**Core Zero Trust principles demonstrated:**
- Verify explicitly, using every available signal — not just network location.
- Enforce least-privilege, adaptive access — tighter for more sensitive resources.
- Assume breach — continuously monitor and re-evaluate rather than trusting a single login.
""")

    st.markdown("##### Risk Formula")
    st.latex(r"\text{RiskScore} = \frac{\sum_{i=1}^{6} (\text{RawRisk}_i \times \text{Weight}_i)}{\sum_{i=1}^{6} \text{Weight}_i}")

st.divider()
st.caption("ZeroTrust Access Platform · Academic demo project · Built with Streamlit + Plotly")
