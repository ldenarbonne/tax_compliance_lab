import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src import analytics as an
from src import common as C

C.setup("Audit Targeting Model", "🎯")
n, seed = C.key()
res = C.models(n, seed)
data = res["data"]
te = data.loc[res["idx_te"]]
pos_te = data.index.get_indexer(res["idx_te"])

st.markdown("Predictive models that estimate the probability that an audit leads to a **material adjustment** "
            "(adjustment > max(250, 5% of tax due)). An interpretable logistic scorecard is the benchmark; "
            "a gradient boosting model is the challenger.")

c1, c2, c3 = st.columns(3)
c1.metric("Audited cases (training data)", f"{len(data):,}")
c2.metric("Adjustment rate", f"{data.adjusted.mean():.1%}")
c3.metric("Random-programme audits", f"{(data.programme == 'Random').sum():,}")

st.subheader("Discrimination")
st.dataframe(pd.DataFrame(res["metrics"]).T.style.format("{:.3f}"), width="stretch")
st.caption("Selection bias: most audits come from the existing risk-based programme. The AUC measured on "
           "random-programme audits is the least biased view of performance on the whole population.")

st.subheader("Capacity-constrained selection (test set)")
cap = st.slider("Audit capacity – share of cases that can be audited", 0.05, 0.50, 0.20, 0.05)
fig = go.Figure()
summary = []
for name, score in res["scores"].items():
    cc = an.capture_curve(te.adjusted.values.astype(int), te.adjustment.values, score[pos_te])
    fig.add_scatter(x=cc.share_selected, y=cc.yield_capture, name=name, mode="lines")
    row = cc[cc.share_selected >= cap].iloc[0]
    summary.append((name, row.hit_rate, row.hit_capture, row.yield_capture))
fig.add_scatter(x=[0, 1], y=[0, 1], name="Random selection", mode="lines", line=dict(dash="dash"))
fig.add_vline(x=cap, line_dash="dot")
fig.update_layout(xaxis_title="Share of cases audited", yaxis_title="Share of additional tax captured",
                  xaxis_tickformat=".0%", yaxis_tickformat=".0%", height=420)
st.plotly_chart(fig, width="stretch")
st.dataframe(pd.DataFrame(summary, columns=["model", "hit rate", "adjusted cases captured", "yield captured"])
            .style.format({c: "{:.1%}" for c in ["hit rate", "adjusted cases captured", "yield captured"]}),
            hide_index=True, width="stretch")
st.caption("Hit rate = share of selected audits ending with an adjustment. Yield captured = share of the "
          "total additional tax found in the test set that the selected cases represent.")

st.subheader("Explainability")
a, b = st.columns(2)
with a:
    gb = res["models"]["Gradient boosting (challenger)"]
    imp = an.importance(gb, te[an.NUM_FEATURES + an.CAT_FEATURES], te.adjusted.astype(int), seed=seed)
    fig = px.bar(imp.head(12).iloc[::-1], x="importance", y="feature", error_x="std", orientation="h",
                 title="Challenger – permutation importance (AUC drop)", height=420)
    st.plotly_chart(fig, width="stretch")
with b:
    coef = an.scorecard_coefficients(res["models"]["Logistic scorecard (benchmark)"]).head(12)
    fig = px.bar(coef.iloc[::-1], x="coefficient", y="feature", orientation="h", height=420,
                 color=np.sign(coef.iloc[::-1].coefficient).map({1: "raises risk", -1: "lowers risk"}),
                 title="Benchmark scorecard – standardised coefficients")
    st.plotly_chart(fig, width="stretch")

st.subheader("Audit plan – scoring of the whole population")
pop = C.population_scores(n, seed)
k = st.number_input("Number of audits in the plan", 10, len(pop), min(150, len(pop)), step=10)
plan = pop.head(int(k))
c1, c2, c3 = st.columns(3)
c1.metric("Mean risk score in plan", f"{plan.risk_score.mean():.1%}")
c2.metric("Expected additional tax", C.fmt_money(plan.expected_yield.sum()))
c3.metric("Sectors covered", plan.sector.nunique())
st.dataframe(plan.round({"risk_score": 3, "expected_yield": 0, "declared_turnover": 0, "tax_due": 0}),
             hide_index=True, width="stretch", height=350)
st.download_button("Download audit plan (CSV)", plan.to_csv(index=False), "audit_plan.csv")
st.caption("Expected yield = risk score × average adjustment observed for the size segment. "
           "Model governance (validation, monitoring, overrides) should frame any use of the scores.")
