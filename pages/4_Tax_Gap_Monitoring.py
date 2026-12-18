import pandas as pd
import plotly.express as px
import streamlit as st

from src import analytics as an
from src import common as C
from src.data import MODEL_YEAR

C.setup("Tax Gap Monitoring", "📉")
n, seed = C.key()
r = C.raw(n, seed)
p = C.pipeline(n, seed)

st.markdown(f"Bottom-up estimate of the corporate income tax gap for **{MODEL_YEAR}**, split into "
            "**underreporting**, **non-filing** and **non-payment**.")
uplift = st.slider("Detection uplift applied to audit results", 1.0, 1.6, 1.2, 0.05,
                   help="Audits do not detect all non-compliance. Detection-controlled estimation "
                        "scales observed adjustments up to approximate true underreporting.")
g = an.tax_gap(p["registry"], p["returns"], r["audits"], r["truth_tax"], detection_uplift=uplift)
tab = g["by_sector"]
tot = tab[["underreporting", "non_filing", "non_payment", "total_gap", "collected"]].sum()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Estimated tax gap", C.fmt_money(tot.total_gap))
c2.metric("Gap rate (gap / potential)", f"{tot.total_gap / (tot.total_gap + tot.collected):.1%}")
c3.metric("Tax collected", C.fmt_money(tot.collected))
c4.metric("Random audits used", g["random_audits"])

comp = tab[["underreporting", "non_filing", "non_payment"]].reset_index().melt(
    id_vars="sector", var_name="component", value_name="gap")
fig = px.bar(comp, x="sector", y="gap", color="component", height=420, title="Estimated gap by sector and component")
fig.update_layout(xaxis_title=None)
st.plotly_chart(fig, width="stretch")

a, b = st.columns([3, 2])
with a:
    st.dataframe(tab.style.format({c: "{:,.0f}" for c in ["underreporting", "non_filing", "non_payment",
                                                          "total_gap", "collected"]} | {"gap_rate": "{:.1%}"}),
                 width="stretch")
with b:
    st.markdown("**Back-test against the synthetic ground truth**")
    truth = g["truth"]
    bt = pd.DataFrame({"estimate": [tot.underreporting, tot.non_filing, tot.non_payment, tot.total_gap],
                       "truth": [truth["underreporting"], truth["non_filing"], truth["non_payment"], truth["total_gap"]]},
                      index=["Underreporting", "Non-filing", "Non-payment", "Total"])
    bt["error"] = bt.estimate / bt.truth - 1
    st.dataframe(bt.style.format({"estimate": "{:,.0f}", "truth": "{:,.0f}", "error": "{:+.1%}"}),
                 width="stretch")
    st.caption("Only possible because the data is simulated: in a real administration the true gap is unknown, "
               "which is why random audit programmes matter.")

with st.expander("Methodology"):
    st.markdown(f"""
* **Underreporting** – ratio of additional tax to declared tax observed in random audits, by sector, shrunk
  towards the overall ratio (credibility weight n / (n + 10)), multiplied by the detection uplift, then applied
  to the tax declared by all filers of the sector. Overall observed ratio: {g['overall_ratio']:.1%}.
* **Non-filing** – last known tax due of each non-filer (otherwise the sector × size median), increased by the
  underreporting ratio.
* **Non-payment** – tax declared but not paid (observed).
* A top-down approach (macro tax base × statutory rate − collections) would complement this estimate in practice.
""")
