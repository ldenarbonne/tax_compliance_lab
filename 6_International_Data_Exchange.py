import plotly.express as px
import streamlit as st

from src import analytics as an
from src import common as C

C.setup("International Data Exchange", "🌐")
n, seed = C.key()
p = C.pipeline(n, seed)

st.markdown("Financial account records received from partner jurisdictions through an **automatic exchange of "
            "information** mechanism are matched with the taxpayer registry, then compared with the foreign "
            "income declared, to assess their relevance for risk analysis and compliance activities.")
thr = st.slider("Fuzzy-matching threshold (name similarity)", 0.70, 0.98, 0.88, 0.01)
m = C.matched_exchange(n, seed, thr)

matched = m.matched_tin.notna()
c1, c2, c3, c4 = st.columns(4)
c1.metric("Records received", f"{len(m):,}")
c2.metric("Matched", f"{matched.mean():.1%}")
prec = (m.matched_tin[matched] == m._true_tin[matched]).mean()
has_true = m._true_tin.notna()
rec = (m.matched_tin[has_true] == m._true_tin[has_true]).mean()
c3.metric("Matching precision", f"{prec:.1%}", help="Share of matches pointing to the right taxpayer (synthetic ground truth).")
c4.metric("Matching recall", f"{rec:.1%}", help="Share of records with a real domestic counterpart that were matched correctly.")

a, b = st.columns(2)
with a:
    fig = px.pie(m, names="match_type", title="Match type", height=340, hole=0.45)
    st.plotly_chart(fig, width="stretch")
with b:
    jq = m.assign(tin_missing=m.reported_tin.isna(), unmatched=~matched).groupby("sending_jurisdiction")[
        ["tin_missing", "unmatched"]].mean().reset_index()
    fig = px.bar(jq.melt(id_vars="sending_jurisdiction"), x="sending_jurisdiction", y="value", color="variable",
                 barmode="group", height=340, title="Data quality by sending jurisdiction")
    fig.update_layout(yaxis_tickformat=".0%", xaxis_title=None, yaxis_title=None, legend_title_text="")
    st.plotly_chart(fig, width="stretch")
st.caption("Lowering the threshold raises recall but creates false matches: the precision/recall trade-off "
           "is set according to how the matches will be used (automatic letters vs analyst review).")

st.subheader("Relevance for risk analysis")
rel = an.exchange_relevance(m, p["registry"])
c1, c2, c3 = st.columns(3)
c1.metric("Taxpayers with exchanged accounts", f"{len(rel):,}")
c2.metric("With undeclared foreign income", f"{(rel.undeclared_income > 0).sum():,}")
c3.metric("Undeclared income identified", C.fmt_money(rel.undeclared_income.sum()))
st.dataframe(rel.head(100).round({"total_balance": 0, "reported_income": 0, "foreign_income_declared": 0,
                                  "undeclared_income": 0, "undeclared_share": 3}),
             hide_index=True, width="stretch", height=380)
st.download_button("Download relevance ranking (CSV)", rel.to_csv(index=False), "eoi_relevance.csv")
st.caption("Relevance score = 50% rank of undeclared income + 30% undeclared share + 20% match confidence.")

with st.expander(f"Unmatched records ({int((~matched).sum())}) – candidates for feedback to partner jurisdictions"):
    st.dataframe(m[~matched].drop(columns=["_true_tin", "matched_tin"]), hide_index=True, width="stretch")
