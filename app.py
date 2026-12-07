"""
app.py
------
Streamlit dark cybersecurity dashboard for the CyberShield Phishing URL Detection System.

Security & Privacy Design:
- Strictly offline static analysis: NEVER visits entered URLs or executes website scripts.
- All user-supplied strings are HTML-escaped before rendering in custom cards.
- Local scan history stores only privacy-sanitized summaries (query values, userinfo
  credentials, and URL fragments are stripped before saving).
- Clearly separates rule-based heuristic risk scores from Machine Learning predictions.
"""

from __future__ import annotations

import html
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from model import DEFAULT_DATASET_PATH, ModelEvaluationResult, predict_url_ml, train_phishing_model
from risk_scoring import RiskAssessment, evaluate_url_risk

HISTORY_FILE = Path(__file__).resolve().parent / "scan_history.json"
MAX_HISTORY_ITEMS = 100

st.set_page_config(
    page_title="CyberShield | Phishing URL Detection System",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

RISK_STYLES: dict[str, dict[str, str]] = {
    "Low Risk": {
        "color": "#10b981",
        "bg": "rgba(16, 185, 129, 0.14)",
        "border": "rgba(16, 185, 129, 0.45)",
        "badge": "LOW RISK",
        "summary": "No major structural phishing indicators detected—still verify domain spelling before trusting.",
    },
    "Medium Risk": {
        "color": "#eab308",
        "bg": "rgba(234, 179, 8, 0.14)",
        "border": "rgba(234, 179, 8, 0.45)",
        "badge": "MEDIUM RISK",
        "summary": "Moderately suspicious URL patterns detected—inspect carefully before opening or signing in.",
    },
    "High Risk": {
        "color": "#ef4444",
        "bg": "rgba(239, 68, 68, 0.15)",
        "border": "rgba(239, 68, 68, 0.50)",
        "badge": "HIGH RISK",
        "summary": "Strong phishing or obfuscation indicators detected—do NOT enter credentials or download files.",
    },
}

SAMPLE_URLS: dict[str, tuple[str, str]] = {
    "Legitimate: Python Docs": (
        "https://docs.python.org/3/library/urllib.parse.html",
        "Clean official documentation URL",
    ),
    "Legitimate: GitHub Repo": (
        "https://github.com/Harmeetsinha2006/password-strength-analyzer",
        "Standard repository path over HTTPS",
    ),
    "Medium: URL Shortener": (
        "https://bit.ly/3xPhishVerifyNow",
        "Masked destination via URL shortener",
    ),
    "High Risk: Brand Subdomain": (
        "https://paypal.com.account-verify-session.tk/signin/auth",
        "HTTPS phishing with brand spoofing + .tk TLD",
    ),
    "High Risk: IP Address Login": (
        "http://192.168.1.45/paypal/login.php?cmd=_login-submit",
        "Raw IPv4 host + lure keywords + plain HTTP",
    ),
    "High Risk: '@' Redirect Trick": (
        "https://www.paypal.com@evil-phishing-portal.tk/login",
        "Authority userinfo '@' obfuscation",
    ),
}


def _inject_custom_css() -> None:
    """Inject modern dark cybersecurity dashboard styling."""
    st.markdown(
        """
        <style>
        .stApp {
            background: radial-gradient(circle at 12% 10%, rgba(6, 182, 212, 0.10), transparent 38%),
                        radial-gradient(circle at 88% 15%, rgba(16, 185, 129, 0.08), transparent 36%),
                        #070b14;
            color: #e2e8f0;
        }
        .block-container {
            max-width: 1180px;
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
        }
        .hero-card {
            background: linear-gradient(135deg, rgba(17, 24, 39, 0.95), rgba(15, 23, 42, 0.92));
            border: 1px solid rgba(56, 189, 248, 0.28);
            border-radius: 16px;
            padding: 1.45rem 1.75rem;
            margin-bottom: 1.15rem;
            box-shadow: 0 12px 32px rgba(0, 0, 0, 0.45);
        }
        .hero-title {
            font-size: 1.85rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            color: #f8fafc;
            margin: 0 0 0.35rem 0;
        }
        .hero-subtitle {
            color: #94a3b8;
            font-size: 0.96rem;
            margin: 0 0 0.9rem 0;
        }
        .pill-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.5rem;
        }
        .security-pill {
            display: inline-flex;
            align-items: center;
            padding: 0.28rem 0.72rem;
            border-radius: 999px;
            font-size: 0.76rem;
            font-weight: 600;
            background: rgba(6, 182, 212, 0.12);
            border: 1px solid rgba(6, 182, 212, 0.32);
            color: #67e8f9;
        }
        .security-pill.emerald {
            background: rgba(16, 185, 129, 0.12);
            border-color: rgba(16, 185, 129, 0.32);
            color: #6ee7b7;
        }
        .security-pill.amber {
            background: rgba(234, 179, 8, 0.12);
            border-color: rgba(234, 179, 8, 0.35);
            color: #fde047;
        }
        .cyber-card {
            background: rgba(17, 24, 39, 0.90);
            border: 1px solid rgba(148, 163, 184, 0.18);
            border-radius: 14px;
            padding: 1.15rem 1.3rem;
            margin-bottom: 0.95rem;
            box-shadow: 0 8px 24px rgba(0, 0, 0, 0.30);
        }
        .section-heading {
            font-size: 1.04rem;
            font-weight: 700;
            color: #f1f5f9;
            margin: 0 0 0.7rem 0;
        }
        .kpi-card {
            background: rgba(15, 23, 42, 0.90);
            border: 1px solid rgba(148, 163, 184, 0.18);
            border-radius: 12px;
            padding: 0.9rem 1rem;
            height: 100%;
        }
        .kpi-label {
            font-size: 0.75rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #94a3b8;
            margin-bottom: 0.25rem;
        }
        .kpi-value {
            font-size: 1.45rem;
            font-weight: 700;
            color: #f8fafc;
        }
        .kpi-sub {
            font-size: 0.78rem;
            color: #94a3b8;
            margin-top: 0.2rem;
        }
        .indicator-card {
            background: rgba(15, 23, 42, 0.85);
            border-left: 4px solid #ef4444;
            border-top: 1px solid rgba(148, 163, 184, 0.14);
            border-right: 1px solid rgba(148, 163, 184, 0.14);
            border-bottom: 1px solid rgba(148, 163, 184, 0.14);
            border-radius: 10px;
            padding: 0.85rem 1rem;
            margin-bottom: 0.65rem;
        }
        .indicator-card.Medium {
            border-left-color: #eab308;
        }
        .indicator-card.Low {
            border-left-color: #06b6d4;
        }
        .indicator-title {
            font-weight: 700;
            font-size: 0.94rem;
            color: #f8fafc;
        }
        .indicator-meta {
            font-size: 0.78rem;
            color: #cbd5e1;
            margin: 0.2rem 0 0.35rem 0;
            font-family: monospace;
        }
        .indicator-desc {
            font-size: 0.85rem;
            color: #94a3b8;
            margin: 0;
        }
        .passed-item {
            background: rgba(16, 185, 129, 0.08);
            border: 1px solid rgba(16, 185, 129, 0.24);
            border-radius: 10px;
            padding: 0.65rem 0.9rem;
            margin-bottom: 0.5rem;
            font-size: 0.86rem;
            color: #d1fae5;
        }
        .meter-track {
            width: 100%;
            height: 14px;
            background: rgba(30, 41, 59, 0.95);
            border-radius: 999px;
            overflow: hidden;
            border: 1px solid rgba(148, 163, 184, 0.2);
            margin: 0.65rem 0;
        }
        .meter-fill {
            height: 100%;
            border-radius: 999px;
            transition: width 0.3s ease;
        }
        .disclaimer-box {
            background: rgba(234, 179, 8, 0.08);
            border: 1px solid rgba(234, 179, 8, 0.30);
            border-radius: 12px;
            padding: 0.85rem 1.05rem;
            font-size: 0.84rem;
            color: #fef08a;
            margin-top: 0.5rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner=False)
def get_trained_model() -> ModelEvaluationResult:
    """Train and cache the Scikit-learn phishing classifier once per session."""
    return train_phishing_model(DEFAULT_DATASET_PATH)


def load_scan_history() -> list[dict[str, Any]]:
    """Load privacy-sanitized scan history from local JSON storage."""
    if not HISTORY_FILE.exists():
        return []
    try:
        data = json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except (OSError, json.JSONDecodeError):
        return []


def save_scan_history_entry(assessment: RiskAssessment, ml_result: dict[str, Any] | None) -> None:
    """
    Persist a privacy-sanitized scan entry locally.

    Notice: We store `sanitized_summary` (which strips credentials, fragments, and
    query parameter values) so no sensitive browsing tokens are ever written to disk.
    """
    history = load_scan_history()
    entry = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "sanitized_url": assessment.parsed_url.sanitized_summary,
        "domain": assessment.parsed_url.registered_domain or assessment.parsed_url.hostname,
        "uses_https": assessment.parsed_url.uses_https,
        "risk_score": assessment.score,
        "risk_level": assessment.risk_level,
        "indicator_count": assessment.indicator_count,
        "ml_prediction": ml_result["prediction_label"] if ml_result else "N/A",
        "ml_phishing_prob": ml_result["phishing_probability"] if ml_result else None,
    }
    history.insert(0, entry)
    history = history[:MAX_HISTORY_ITEMS]
    try:
        HISTORY_FILE.write_text(json.dumps(history, indent=2), encoding="utf-8")
    except OSError:
        pass


def clear_scan_history() -> None:
    """Remove local scan history file safely."""
    try:
        if HISTORY_FILE.exists():
            HISTORY_FILE.unlink()
    except OSError:
        pass


def _render_risk_gauge_chart(score: int, risk_level: str) -> plt.Figure:
    """Build a dark-themed Matplotlib semicircular risk score gauge."""
    style = RISK_STYLES[risk_level]
    fig, ax = plt.subplots(figsize=(4.6, 2.8), facecolor="#0b1220")
    ax.set_facecolor("#0b1220")

    # Background arc segments (Low 0-29, Medium 30-64, High 65-100)
    theta = np.linspace(np.pi, 0, 300)
    ax.plot(np.cos(theta), np.sin(theta), color="#1e293b", linewidth=18, solid_capstyle="round")

    # Colored risk progress arc
    fraction = max(0.01, score / 100.0)
    theta_fill = np.linspace(np.pi, np.pi * (1.0 - fraction), 200)
    ax.plot(
        np.cos(theta_fill),
        np.sin(theta_fill),
        color=style["color"],
        linewidth=18,
        solid_capstyle="round",
    )

    ax.text(0, 0.25, f"{score}", ha="center", va="center", fontsize=34, fontweight="bold", color="#f8fafc")
    ax.text(0, -0.02, "RISK SCORE / 100", ha="center", va="center", fontsize=8.5, color="#94a3b8")
    ax.text(
        0,
        -0.25,
        risk_level.upper(),
        ha="center",
        va="center",
        fontsize=11.5,
        fontweight="bold",
        color=style["color"],
    )

    ax.set_xlim(-1.25, 1.25)
    ax.set_ylim(-0.42, 1.22)
    ax.axis("off")
    fig.tight_layout(pad=0.3)
    return fig


def _render_category_breakdown_chart(category_scores: dict[str, int]) -> plt.Figure:
    """Build a dark horizontal bar chart of risk points by inspection category."""
    fig, ax = plt.subplots(figsize=(5.4, 2.8), facecolor="#0b1220")
    ax.set_facecolor("#0b1220")

    categories = list(category_scores.keys())[::-1]
    values = [category_scores[c] for c in categories]
    colors = [
        "#ef4444" if v >= 30 else ("#eab308" if v >= 15 else ("#06b6d4" if v > 0 else "#334155"))
        for v in values
    ]

    bars = ax.barh(categories, values, color=colors, height=0.55, edgecolor="none")
    for bar, val in zip(bars, values):
        ax.text(
            val + 0.8,
            bar.get_y() + bar.get_height() / 2,
            f"{val} pts",
            va="center",
            ha="left",
            color="#e2e8f0",
            fontsize=8.8,
            fontweight="bold",
        )

    max_val = max(values) if values else 10
    ax.set_xlim(0, max(35, max_val + 12))
    ax.tick_params(colors="#cbd5e1", labelsize=8.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#334155")
    ax.spines["bottom"].set_color("#334155")
    ax.set_title("Risk Points by Category", color="#f1f5f9", fontsize=10, fontweight="bold", pad=8)
    fig.tight_layout(pad=0.6)
    return fig


def _render_confusion_matrix_chart(cm: list[list[int]]) -> plt.Figure:
    """Render a dark-themed Matplotlib confusion matrix heatmap."""
    fig, ax = plt.subplots(figsize=(4.4, 3.6), facecolor="#0b1220")
    ax.set_facecolor("#0b1220")
    matrix = np.array(cm)
    ax.imshow(matrix, cmap="Blues")

    labels = ["Benign (0)", "Phishing (1)"]
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(labels, color="#e2e8f0", fontsize=9)
    ax.set_yticklabels(labels, color="#e2e8f0", fontsize=9)
    ax.set_xlabel("Predicted Label", color="#94a3b8", fontsize=9)
    ax.set_ylabel("True Label", color="#94a3b8", fontsize=9)
    ax.set_title("Held-Out Test Confusion Matrix", color="#f8fafc", fontsize=10, fontweight="bold")

    thresh = matrix.max() / 2.0 if matrix.size else 0
    for i in range(2):
        for j in range(2):
            val = matrix[i, j]
            text_color = "#0f172a" if val > thresh else "#f8fafc"
            ax.text(j, i, str(val), ha="center", va="center", color=text_color, fontsize=14, fontweight="bold")

    fig.tight_layout(pad=0.7)
    return fig


def _render_feature_importance_chart(importances: list[tuple[str, float]]) -> plt.Figure:
    """Render top 10 Random Forest feature importances."""
    top_items = importances[:10][::-1]
    names = [item[0] for item in top_items]
    scores = [item[1] for item in top_items]

    fig, ax = plt.subplots(figsize=(5.6, 3.6), facecolor="#0b1220")
    ax.set_facecolor("#0b1220")
    bars = ax.barh(names, scores, color="#06b6d4", height=0.6)
    for bar, val in zip(bars, scores):
        ax.text(
            val + 0.004,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.3f}",
            va="center",
            color="#e2e8f0",
            fontsize=8.2,
        )

    ax.set_xlim(0, max(scores) * 1.22 if scores else 0.2)
    ax.tick_params(colors="#cbd5e1", labelsize=8.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#334155")
    ax.spines["bottom"].set_color("#334155")
    ax.set_title("Top 10 ML Feature Importances", color="#f8fafc", fontsize=10, fontweight="bold")
    fig.tight_layout(pad=0.6)
    return fig


def _render_history_charts(history: list[dict[str, Any]]) -> tuple[plt.Figure, plt.Figure]:
    """Build Risk Distribution and Recent Risk Score Trend charts for scan history."""
    counts = {"Low Risk": 0, "Medium Risk": 0, "High Risk": 0}
    for row in history:
        lvl = row.get("risk_level", "Low Risk")
        if lvl in counts:
            counts[lvl] += 1

    fig_dist, ax1 = plt.subplots(figsize=(4.6, 3.0), facecolor="#0b1220")
    ax1.set_facecolor("#0b1220")
    labels = list(counts.keys())
    values = list(counts.values())
    colors = ["#10b981", "#eab308", "#ef4444"]
    bars = ax1.bar(labels, values, color=colors, width=0.52)
    for bar, val in zip(bars, values):
        ax1.text(bar.get_x() + bar.get_width() / 2, val + 0.1, str(val), ha="center", color="#f8fafc", fontsize=9)
    ax1.tick_params(colors="#cbd5e1", labelsize=8.8)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.spines["left"].set_color("#334155")
    ax1.spines["bottom"].set_color("#334155")
    ax1.set_title("Scan Risk Level Distribution", color="#f8fafc", fontsize=10, fontweight="bold")
    fig_dist.tight_layout(pad=0.6)

    recent = list(reversed(history[:15]))
    indices = list(range(1, len(recent) + 1))
    scores = [int(r.get("risk_score", 0)) for r in recent]

    fig_trend, ax2 = plt.subplots(figsize=(5.4, 3.0), facecolor="#0b1220")
    ax2.set_facecolor("#0b1220")
    ax2.plot(indices, scores, marker="o", color="#06b6d4", linewidth=2.2, markersize=6)
    ax2.axhspan(0, 29, color="#10b981", alpha=0.07)
    ax2.axhspan(30, 64, color="#eab308", alpha=0.07)
    ax2.axhspan(65, 100, color="#ef4444", alpha=0.08)
    ax2.set_ylim(-5, 105)
    ax2.set_xlabel("Recent Scans (Oldest -> Newest)", color="#94a3b8", fontsize=8.5)
    ax2.set_ylabel("Risk Score", color="#94a3b8", fontsize=8.5)
    ax2.tick_params(colors="#cbd5e1", labelsize=8.5)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.spines["left"].set_color("#334155")
    ax2.spines["bottom"].set_color("#334155")
    ax2.set_title("Recent Scan Risk Score Trend", color="#f8fafc", fontsize=10, fontweight="bold")
    fig_trend.tight_layout(pad=0.6)

    return fig_dist, fig_trend


def _render_hero() -> None:
    """Render top CyberShield header banner."""
    st.markdown(
        """
        <div class="hero-card">
            <div class="hero-title">🛡️ CyberShield — Phishing URL Detection System</div>
            <div class="hero-subtitle">
                Static feature-based URL threat analyzer with explainable risk scoring (0–100)
                and an optional Scikit-learn classifier trained without data leakage.
            </div>
            <div class="pill-row">
                <span class="security-pill emerald">Offline Static Analysis Only (Zero URL Visits)</span>
                <span class="security-pill">No Script Execution</span>
                <span class="security-pill amber">HTTPS Does Not Guarantee Safety</span>
                <span class="security-pill">Privacy-Sanitized Local History</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_scanner_tab(ml_eval: ModelEvaluationResult | None) -> None:
    """Render the main URL Threat Scanner dashboard."""
    if "url_input" not in st.session_state:
        st.session_state["url_input"] = "https://paypal.com.account-verify-session.tk/signin/auth"

    st.markdown('<div class="section-heading">Quick Sample URLs (Safe & Suspicious Demos)</div>', unsafe_allow_html=True)
    btn_cols = st.columns(3)
    for idx, (label, (sample_url, _desc)) in enumerate(SAMPLE_URLS.items()):
        with btn_cols[idx % 3]:
            if st.button(label, key=f"sample_{idx}", width="stretch"):
                st.session_state["url_input"] = sample_url
                st.session_state["auto_scan_sample"] = True

    with st.form("url_scan_form", clear_on_submit=False):
        col_in, col_btn = st.columns([4.5, 1.2])
        with col_in:
            url_text = st.text_input(
                "Enter Website URL to Analyze",
                key="url_input",
                placeholder="https://example.com/login or http://192.168.1.45/verify",
            )
        with col_btn:
            st.markdown("<div style='height: 1.7rem;'></div>", unsafe_allow_html=True)
            submitted = st.form_submit_button("Analyze URL", type="primary", width="stretch")

    run_scan = submitted or st.session_state.pop("auto_scan_sample", False) or ("last_assessment" not in st.session_state)

    if run_scan:
        try:
            assessment = evaluate_url_risk(url_text)
            ml_pred = predict_url_ml(url_text, ml_eval.pipeline) if ml_eval else None
            st.session_state["last_assessment"] = assessment
            st.session_state["last_ml_pred"] = ml_pred
            st.session_state["last_error"] = None
            if submitted:
                save_scan_history_entry(assessment, ml_pred)
        except (ValueError, TypeError) as exc:
            st.session_state["last_error"] = str(exc)

    if st.session_state.get("last_error"):
        st.error(st.session_state["last_error"])
        return

    assessment: RiskAssessment | None = st.session_state.get("last_assessment")
    ml_pred: dict[str, Any] | None = st.session_state.get("last_ml_pred")
    if assessment is None:
        return

    style = RISK_STYLES[assessment.risk_level]
    parsed = assessment.parsed_url
    feats = assessment.features

    # Top Risk Classification Banner
    st.markdown(
        f"""
        <div class="cyber-card" style="background:{style['bg']}; border:1px solid {style['border']};">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.75rem;">
                <div>
                    <span style="font-size:0.78rem; font-weight:700; letter-spacing:0.08em; color:{style['color']};">
                        HEURISTIC ASSESSMENT • {html.escape(style['badge'])}
                    </span>
                    <div style="font-size:1.35rem; font-weight:700; color:#f8fafc; margin-top:0.2rem;">
                        {html.escape(assessment.risk_level)} ({assessment.score}/100)
                    </div>
                    <div style="font-size:0.88rem; color:#e2e8f0; margin-top:0.2rem;">
                        {html.escape(style['summary'])}
                    </div>
                </div>
                <div style="text-align:right; font-family:monospace; font-size:0.82rem; color:#cbd5e1;">
                    Sanitized Target:<br/>{html.escape(parsed.sanitized_summary)}
                </div>
            </div>
            <div class="meter-track">
                <div class="meter-fill" style="width:{assessment.score}%; background:{style['color']};"></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # KPI Row (clearly separating Heuristic Score and ML Prediction)
    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Heuristic Score</div>
                <div class="kpi-value" style="color:{style['color']};">{assessment.score} / 100</div>
                <div class="kpi-sub">{html.escape(assessment.risk_level)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k2:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Suspicious Indicators</div>
                <div class="kpi-value">{assessment.indicator_count}</div>
                <div class="kpi-sub">{len(assessment.passed_checks)} hygiene checks passed</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k3:
        https_label = "HTTPS" if parsed.uses_https else ("HTTP" if parsed.has_explicit_scheme else "No Scheme")
        https_color = "#06b6d4" if parsed.uses_https else "#eab308"
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Transport Scheme</div>
                <div class="kpi-value" style="color:{https_color};">{https_label}</div>
                <div class="kpi-sub">Encryption != Site Safety</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k4:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">URL Length / Entropy</div>
                <div class="kpi-value">{feats.url_length} ch</div>
                <div class="kpi-sub">Host entropy: {feats.hostname_entropy} bits</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k5:
        if ml_pred:
            ml_is_phish = ml_pred["predicted_class"] == 1
            ml_color = "#ef4444" if ml_is_phish else "#10b981"
            ml_val = ml_pred["prediction_label"]
            ml_sub = f"ML Phishing Prob: {ml_pred['phishing_probability']}%"
        else:
            ml_color = "#94a3b8"
            ml_val = "Unavailable"
            ml_sub = "Train model in ML Lab"
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">ML Model (Separate)</div>
                <div class="kpi-value" style="color:{ml_color};">{html.escape(ml_val)}</div>
                <div class="kpi-sub">{html.escape(ml_sub)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)

    # Charts Row
    c_gauge, c_cat = st.columns([1.0, 1.25])
    with c_gauge:
        fig_gauge = _render_risk_gauge_chart(assessment.score, assessment.risk_level)
        st.pyplot(fig_gauge, width="stretch")
        plt.close(fig_gauge)
    with c_cat:
        fig_cat = _render_category_breakdown_chart(assessment.category_scores)
        st.pyplot(fig_cat, width="stretch")
        plt.close(fig_cat)

    # Domain Anatomy & Feature Summary
    col_dom, col_rec = st.columns([1.1, 1.0])
    with col_dom:
        st.markdown('<div class="cyber-card"><div class="section-heading">Extracted Domain & URL Anatomy</div>', unsafe_allow_html=True)
        anatomy_rows = [
            ("Registered Domain", parsed.registered_domain or "N/A"),
            ("Subdomain(s)", parsed.subdomain or "(none)"),
            ("Top-Level Domain (TLD)", f".{parsed.tld}" if parsed.tld else "(IP / none)"),
            ("Full Hostname", parsed.hostname),
            ("IP Host Detected", f"Yes ({parsed.ip_type})" if parsed.is_ip_address else "No"),
            ("Punycode (xn--)", "Yes" if parsed.is_punycode else "No"),
            ("Port", str(parsed.port) if parsed.port is not None else "Default"),
            ("Path Length / Query Params", f"{feats.path_length} chars / {feats.query_param_count} param(s)"),
        ]
        st.dataframe(
            pd.DataFrame(anatomy_rows, columns=["Component", "Extracted Value"]),
            width="stretch",
            hide_index=True,
        )
        st.markdown("</div>", unsafe_allow_html=True)

    with col_rec:
        st.markdown('<div class="cyber-card"><div class="section-heading">Security Recommendations</div>', unsafe_allow_html=True)
        for rec in assessment.recommendations:
            st.markdown(f"- {html.escape(rec)}")
        st.markdown(
            f'<div class="disclaimer-box">⚠️ <strong>Accuracy Notice:</strong> {html.escape(assessment.disclaimer)}</div>',
            unsafe_allow_html=True,
        )
        st.markdown("</div>", unsafe_allow_html=True)

    # Explainable Indicators & Passed Checks
    col_ind, col_pass = st.columns([1.35, 0.95])
    with col_ind:
        st.markdown('<div class="section-heading">Why This URL Received Its Risk Score</div>', unsafe_allow_html=True)
        if not assessment.triggered_indicators:
            st.success("No heuristic phishing indicators were triggered by static URL checks.")
        else:
            for ind in assessment.triggered_indicators:
                st.markdown(
                    f"""
                    <div class="indicator-card {html.escape(ind.severity)}">
                        <div style="display:flex; justify-content:space-between; align-items:center;">
                            <span class="indicator-title">{html.escape(ind.name)}</span>
                            <span style="font-size:0.78rem; font-weight:700; color:#f8fafc;">
                                +{ind.points} pts ({html.escape(ind.severity)})
                            </span>
                        </div>
                        <div class="indicator-meta">[{html.escape(ind.category)}] Evidence: {html.escape(ind.evidence)}</div>
                        <p class="indicator-desc">{html.escape(ind.explanation)}</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    with col_pass:
        st.markdown('<div class="section-heading">Passed Static Checks</div>', unsafe_allow_html=True)
        if not assessment.passed_checks:
            st.info("No baseline hygiene checks passed for this URL.")
        else:
            for chk in assessment.passed_checks:
                st.markdown(
                    f"""
                    <div class="passed-item">
                        ✅ <strong>{html.escape(chk.name)}</strong><br/>
                        <span style="color:#a7f3d0; font-size:0.81rem;">{html.escape(chk.detail)}</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )


def _render_history_tab() -> None:
    """Render local privacy-sanitized scan history and Matplotlib analytics."""
    st.markdown(
        """
        <div class="cyber-card">
            <div class="section-heading">Privacy-First Local Scan History</div>
            <div style="font-size:0.88rem; color:#94a3b8;">
                Scan entries are stored locally in <code>scan_history.json</code> <strong>without sensitive browsing data</strong>:
                userinfo credentials, URL fragments, and query parameter values are stripped and replaced with
                <code>&lt;redacted&gt;</code> before saving.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_info, col_clear = st.columns([4, 1])
    history = load_scan_history()
    with col_info:
        st.caption(f"Stored sanitized scan records: {len(history)} (max {MAX_HISTORY_ITEMS})")
    with col_clear:
        if st.button("Clear History", width="stretch"):
            clear_scan_history()
            st.rerun()

    if not history:
        st.info("No scans saved yet. Submit a URL on the 'URL Threat Scanner' tab to record a sanitized scan.")
        return

    fig_dist, fig_trend = _render_history_charts(history)
    c1, c2 = st.columns(2)
    with c1:
        st.pyplot(fig_dist, width="stretch")
        plt.close(fig_dist)
    with c2:
        st.pyplot(fig_trend, width="stretch")
        plt.close(fig_trend)

    df_hist = pd.DataFrame(history)
    st.dataframe(df_hist, width="stretch", hide_index=True)


def _render_ml_tab(ml_eval: ModelEvaluationResult | None) -> None:
    """Render Machine Learning Classifier metrics, anti-leakage explanation, and charts."""
    st.markdown(
        """
        <div class="cyber-card">
            <div class="section-heading">Scikit-learn Phishing Classifier & Anti-Leakage Pipeline</div>
            <div style="font-size:0.88rem; color:#cbd5e1;">
                This optional advanced module trains a <strong>Random Forest Classifier</strong> on the offline
                benchmark dataset (<code>dataset/phishing_urls_sample.csv</code>) using the exact same 28 lexical
                features extracted by <code>feature_extractor.py</code>.
                <br/><br/>
                <strong>How Data Leakage Is Prevented:</strong>
                <ul style="margin-top:0.35rem; margin-bottom:0;">
                    <li>Exact/canonical duplicate URLs are removed <em>before</em> splitting.</li>
                    <li><strong>Domain-Grouped Split (<code>GroupShuffleSplit</code>)</strong> keeps all URLs from the same <code>registered_domain</code> in either train or test—never both.</li>
                    <li><code>StandardScaler</code> and the classifier live inside a <code>sklearn.pipeline.Pipeline</code> fit strictly on <code>X_train</code>.</li>
                </ul>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if ml_eval is None:
        st.error("ML model could not be initialized. Check dataset/phishing_urls_sample.csv.")
        return

    m1, m2, m3, m4 = st.columns(4)
    for col, title, val in [
        (m1, "Accuracy", f"{ml_eval.accuracy:.1%}"),
        (m2, "Precision", f"{ml_eval.precision:.1%}"),
        (m3, "Recall", f"{ml_eval.recall:.1%}"),
        (m4, "F1-Score", f"{ml_eval.f1_score:.1%}"),
    ]:
        with col:
            st.markdown(
                f"""
                <div class="kpi-card">
                    <div class="kpi-label">{title}</div>
                    <div class="kpi-value" style="color:#06b6d4;">{val}</div>
                    <div class="kpi-sub">Held-out test set ({ml_eval.test_size} URLs)</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)

    c_cm, c_imp = st.columns([0.9, 1.3])
    with c_cm:
        fig_cm = _render_confusion_matrix_chart(ml_eval.confusion_matrix)
        st.pyplot(fig_cm, width="stretch")
        plt.close(fig_cm)
    with c_imp:
        fig_imp = _render_feature_importance_chart(ml_eval.feature_importances)
        st.pyplot(fig_imp, width="stretch")
        plt.close(fig_imp)

    st.markdown(
        f"""
        <div class="cyber-card">
            <div class="section-heading">Dataset & Split Diagnostics</div>
            <div style="font-size:0.86rem; color:#cbd5e1;">
                • <strong>Split Strategy:</strong> {html.escape(ml_eval.split_strategy)}<br/>
                • <strong>Unique Deduplicated URLs:</strong> {ml_eval.deduplicated_rows} (from {ml_eval.total_rows} CSV rows) across <strong>{ml_eval.unique_domains}</strong> unique domains<br/>
                • <strong>Train / Test Split:</strong> {ml_eval.train_size} train / {ml_eval.test_size} test<br/>
                • <strong>Class Distribution:</strong> Benign = {ml_eval.class_distribution['Benign (0)']}, Phishing = {ml_eval.class_distribution['Phishing (1)']}<br/>
                • <strong>Important Distinction:</strong> Heuristic risk scores use transparent human-authored cybersecurity rules, whereas ML predictions estimate statistical similarity to patterns in the training dataset. Neither replaces live threat-intelligence verification.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_guide_tab() -> None:
    """Render beginner-friendly educational guide and security limitations."""
    st.markdown(
        """
        <div class="cyber-card">
            <div class="section-heading">How Feature-Based Phishing URL Detection Works</div>
            <div style="font-size:0.9rem; color:#cbd5e1; line-height:1.6;">
                Attackers rarely compromise major banks directly—instead, they register lookalike URLs
                to trick users into handing over passwords or one-time codes. This tool inspects
                <strong>static URL anatomy</strong> without opening the page:
                <ol>
                    <li><strong>URL Parsing & Validation:</strong> Breaks the URL into scheme, subdomain, registered domain, TLD, port, path, and query keys.</li>
                    <li><strong>IP & Obfuscation Detection:</strong> Flags raw IPv4/IPv6 addresses, decimal/hex IP tricks, <code>@</code> authority redirects, Punycode (<code>xn--</code>), and extra <code>//</code> sequences.</li>
                    <li><strong>Subdomain & Brand Spoofing:</strong> Detects deceptive subdomains like <code>paypal.com.verify-account.tk</code> where the real owner is <code>verify-account.tk</code>.</li>
                    <li><strong>Lure Keywords & Extensions:</strong> Flags combinations like <code>login</code>, <code>verify</code>, <code>urgent</code>, or deceptive file extensions like <code>.pdf.exe</code>.</li>
                </ol>
            </div>
        </div>
        <div class="cyber-card">
            <div class="section-heading">Key Limitations & Honest Security Boundaries</div>
            <div style="font-size:0.9rem; color:#cbd5e1; line-height:1.6;">
                <ul>
                    <li><strong>HTTPS Does Not Equal Safe:</strong> Over 80% of modern phishing sites obtain free TLS certificates and display the padlock icon. HTTPS only encrypts traffic in transit.</li>
                    <li><strong>False Positives & False Negatives:</strong> Complex legitimate tracking links can score Medium Risk, while a clean-looking newly registered phishing domain may score Low Risk.</li>
                    <li><strong>No Real-Time Threat Intelligence:</strong> This offline application does not query live blocklists (such as Google Safe Browsing, PhishTank, or VirusTotal) or inspect webpage DOM content.</li>
                </ul>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    """Application entrypoint for the Streamlit dashboard."""
    _inject_custom_css()
    _render_hero()

    try:
        ml_eval: ModelEvaluationResult | None = get_trained_model()
    except Exception:
        ml_eval = None

    tab_scan, tab_hist, tab_ml, tab_guide = st.tabs(
        [
            "🔍 URL Threat Scanner",
            "📜 Scan History & Charts",
            "🤖 ML Classifier Lab",
            "📘 How It Works & Limits",
        ]
    )

    with tab_scan:
        _render_scanner_tab(ml_eval)
    with tab_hist:
        _render_history_tab()
    with tab_ml:
        _render_ml_tab(ml_eval)
    with tab_guide:
        _render_guide_tab()


if __name__ == "__main__":
    main()
