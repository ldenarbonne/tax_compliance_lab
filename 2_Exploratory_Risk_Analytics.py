import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src import analytics as an
from src import common as C

C.setup("Exploratory Risk Analytics", "🔎")
n, seed = C.key()
p = C.pipeline(n, seed)
feat = C.features(n, seed)

st.markdown("Statistical and exploratory techniques to identify patterns relevant to **compliance risk**: "
            "sector profiles, digit analysis (Benford's law) and unsupervised anomaly detection.")
sectors = sorted(feat.sector.unique())
sel = st.multiselect("Sectors", sectors, default=sectors)
f = feat[feat.sector.isin(sel)]

t1, t2, t3 = st.tabs(["Sector profiles", "Benford's law", "Anomaly detection"])

with t1:
    a, b = st.columns(2)
    with a:
        fig = px.box(f, x="sector", y="etr", points=False, height=420,
                     title="Effective tax rate (tax due / turnover)")
        fig.update_layout(xaxis_title=None, yaxis_tickformat=".1%")
        st.plotly_chart(fig, width="stretch")
    with b:
        fig = px.box(f, x="sector", y="deductions_ratio", points=False, height=420,
                     title="Other deductions / turnover")
        fig.update_layout(xaxis_title=None, yaxis_tickformat=".0%")
        st.plotly_chart(fig, width="stretch")
    heat = f.pivot_table(index="sector", columns="size", values="margin", aggfunc="median")
    heat = heat[[c for c in ["Micro", "Small", "Medium", "Large"] if c in heat.columns]]
    fig = px.imshow(heat, text_auto=".1%", color_continuous_scale="RdYlGn", aspect="auto",
                    title="Median declared margin – sector × size", height=420)
    st.plotly_chart(fig, width="stretch")
    st.caption("Low margins relative to sector peers, high deductions and low effective tax rates are classic "
               "risk indicators, to be interpreted against the economic profile of each sector.")

with t2:
    c1, c2 = st.columns([1, 2])
    field = c1.selectbox("Field tested", ["declared_deductions", "declared_turnover", "declared_expenses"])
    ret = p["returns"].merge(p["registry"][["tin", "sector"]], on="tin")
    ret = ret[ret.filed & ret.sector.isin(sel)]
    res = an.benford(ret[field])
    c1.metric("Mean absolute deviation (MAD)", f"{res['mad']:.4f}")
    c1.metric("Chi-square statistic", f"{res['chi2']:,.0f}", help="Very sensitive to sample size: MAD is preferred.")
    c1.write(f"**Verdict (Nigrini thresholds): {res['verdict']}**")
    c1.caption("First-digit MAD: < 0.006 close · < 0.012 acceptable · < 0.015 marginal · otherwise nonconformity.")
    fig = go.Figure()
    fig.add_bar(x=list(range(1, 10)), y=res["observed"], name="Observed")
    fig.add_scatter(x=list(range(1, 10)), y=res["expected"], name="Benford", mode="lines+markers")
    fig.update_layout(title=f"First-digit distribution – {field} (n = {res['n']:,})", xaxis_title="First digit",
                      yaxis_tickformat=".0%", height=400)
    c2.plotly_chart(fig, width="stretch")
    rows = []
    for s, g in ret.groupby("sector"):
        b = an.benford(g[field])
        rows.append((s, b["n"], b["mad"], b["verdict"]))
    st.dataframe(pd.DataFrame(rows, columns=["sector", "n", "MAD", "verdict"]).sort_values("MAD", ascending=False)
                 .style.format({"MAD": "{:.4f}"}), hide_index=True, width="stretch")
    st.caption("Fabricated amounts tend to under-represent leading 1s and over-represent round numbers. "
               "A nonconforming population is a signal for review, never proof of fraud.")

with t3:
    cont = st.slider("Expected share of anomalies (contamination)", 0.01, 0.10, 0.03, 0.01)
    an_df = an.anomalies(f, contamination=cont, seed=seed)
    fig = px.scatter(an_df, x="margin_vs_sector", y="etr", color="is_anomaly", hover_data=["tin", "name", "sector"],
                     opacity=0.6, height=450, color_discrete_map={True: "#d62728", False: "#9ecae1"},
                     title="Isolation Forest – margin gap vs effective tax rate")
    st.plotly_chart(fig, width="stretch")
    st.markdown(f"**Top anomalies** ({int(an_df.is_anomaly.sum())} flagged)")
    st.dataframe(an_df.head(50).round(3), hide_index=True, width="stretch")
    st.download_button("Download flagged cases (CSV)", an_df[an_df.is_anomaly].to_csv(index=False),
                       "anomalies.csv")
