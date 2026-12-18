import pandas as pd
import streamlit as st

from src import common as C

C.setup("Tax Compliance Risk Lab", "🏛️")
n, seed = C.key()
p = C.pipeline(n, seed)
r = C.raw(n, seed)

st.markdown(
    "An end-to-end **risk data and modelling workbench** for a tax administration: from the "
    "acquisition and validation of tax data to predictive audit targeting, tax gap monitoring, "
    "executive reporting and the analysis of data received through international exchange mechanisms."
)
st.info(C.DISCLAIMER, icon="ℹ️")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Registered taxpayers (clean)", f"{len(p['registry']):,}")
c2.metric("Tax returns (5 periods)", f"{len(p['returns']):,}")
c3.metric("Completed audits", f"{len(r['audits']):,}")
c4.metric("Records received via exchange", f"{len(r['exchange']):,}")

st.subheader("What each page covers")
st.dataframe(pd.DataFrame([
    ("1 · Data Pipeline & Governance", "Acquisition, validation, cleansing, storage; data dictionary, metadata, role-based access, SQL workbench",
     "Tax Data Assets & Governance"),
    ("2 · Exploratory Risk Analytics", "Sector profiles, Benford's law tests, unsupervised anomaly detection",
     "Risk Data Analysis"),
    ("3 · Audit Targeting Model", "Interpretable scorecard vs gradient boosting, capacity-constrained case selection, explainability",
     "Predictive & analytical models"),
    ("4 · Tax Gap Monitoring", "Bottom-up gap estimate (random audit extrapolation, non-filing, non-payment) vs synthetic ground truth",
     "Monitoring of tax gaps"),
    ("5 · Executive Dashboard", "Compliance KPIs, trends, sectoral insights, downloadable management report",
     "Dashboards & Strategic Insights"),
    ("6 · International Data Exchange", "Matching of exchanged account records to the registry, undeclared foreign income, relevance scoring",
     "Tools, Systems & International Data"),
    ("7 · Data Gaps & Requests", "Register of missing or incomplete data, rapid taxpayer briefs for urgent and international requests",
     "Stakeholder Engagement · Internal & External Requests"),
], columns=["Page", "Content", "Responsibility addressed"]), hide_index=True, width="stretch")

st.subheader("Architecture")
st.markdown(
    """
| Layer | Implementation |
|---|---|
| Sources | Taxpayer registry, e-filing & payments, audit case management, exchange of information (all simulated) |
| Validation | Rule-based checks on completeness, validity, uniqueness, consistency and timeliness |
| Cleansing | Standardisation, derivation, recomputation, quarantine with reason codes |
| Storage & access | In-memory analytical tables queryable in SQL (DuckDB), sensitivity-based masking by role |
| Analytics | pandas, scikit-learn (logistic regression, gradient boosting, isolation forest), permutation importance |
| Delivery | Streamlit pages, Plotly charts, CSV / Excel exports |
"""
)
st.caption("Use the sidebar to change the random seed or the population size: every page is recomputed consistently.")
