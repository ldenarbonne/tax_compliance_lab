"""Shared state, cached pipeline and page helpers."""
from __future__ import annotations

import streamlit as st

from src import analytics as an
from src import data as dg
from src import quality as dq

DISCLAIMER = ("All data in this application is **synthetic** and generated for demonstration purposes. "
              "Tax rates and thresholds are illustrative parameters of a generic GCC-style tax "
              "administration, not the rules of any real jurisdiction.")


def setup(title: str, icon: str = "📊"):
    st.set_page_config(page_title=f"{title} · Tax Compliance Risk Lab", page_icon=icon, layout="wide")
    st.session_state.setdefault("seed", 42)
    st.session_state.setdefault("n", 4000)
    with st.sidebar:
        st.markdown("### Simulation settings")
        seed = st.number_input("Random seed", 0, 9999, st.session_state.seed, step=1, key="_seed")
        n = st.select_slider("Taxpayer population", [2000, 3000, 4000, 6000, 8000],
                             value=st.session_state.n, key="_n")
        st.session_state.seed, st.session_state.n = int(seed), int(n)
        st.caption("Changing these values regenerates the whole synthetic administration.")
        st.divider()
        st.caption(DISCLAIMER)
    st.title(f"{icon} {title}")


@st.cache_data(show_spinner="Generating synthetic tax administration…")
def raw(n: int, seed: int) -> dict:
    return dg.generate(n=n, seed=seed)


@st.cache_data(show_spinner="Running validation and cleansing pipeline…")
def pipeline(n: int, seed: int) -> dict:
    r = raw(n, seed)
    issues = dq.validate(r["raw_registry"], r["raw_returns"])
    reg, ret, quarantine, log = dq.cleanse(r["raw_registry"], r["raw_returns"])
    return {"registry": reg, "returns": ret, "issues": issues, "quarantine": quarantine, "log": log,
            "scorecard": dq.dq_scorecard(r["raw_registry"], r["raw_returns"], issues)}


@st.cache_data(show_spinner="Building risk features…")
def features(n: int, seed: int):
    p = pipeline(n, seed)
    return an.build_features(p["registry"], p["returns"])


@st.cache_resource(show_spinner="Training audit-targeting models…")
def models(n: int, seed: int) -> dict:
    return an.train_models(features(n, seed), raw(n, seed)["audits"], seed=seed)


@st.cache_data(show_spinner="Scoring the taxpayer population…")
def population_scores(n: int, seed: int):
    feat = features(n, seed)
    res = models(n, seed)
    m = res["models"]["Gradient boosting (challenger)"]
    out = feat[["tin", "name", "sector", "size", "region", "declared_turnover", "tax_due"]].copy()
    out["risk_score"] = m.predict_proba(feat[an.NUM_FEATURES + an.CAT_FEATURES])[:, 1]
    adj = res["data"][res["data"].adjusted]
    avg_adj = adj.groupby("size").adjustment.mean()
    out["expected_yield"] = out.risk_score * out["size"].map(avg_adj).fillna(adj.adjustment.mean())
    return out.sort_values("risk_score", ascending=False)


@st.cache_data(show_spinner="Matching exchanged records with the taxpayer registry…")
def matched_exchange(n: int, seed: int, threshold: float):
    return an.match_exchange(raw(n, seed)["exchange"], pipeline(n, seed)["registry"], threshold)


def key():
    return st.session_state.n, st.session_state.seed


def fmt_money(x: float) -> str:
    for unit, div in (("bn", 1e9), ("m", 1e6), ("k", 1e3)):
        if abs(x) >= div:
            return f"{x / div:,.1f} {unit}"
    return f"{x:,.0f}"
