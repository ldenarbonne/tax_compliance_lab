import io

import pandas as pd
import plotly.express as px
import streamlit as st

from src import analytics as an
from src import common as C
from src.data import MODEL_YEAR

C.setup("Executive Dashboard", "📈")
n, seed = C.key()
r = C.raw(n, seed)
p = C.pipeline(n, seed)
ret = p["returns"].merge(p["registry"][["tin", "sector", "size", "region"]], on="tin")


def kpis(df):
    f = df[df.filed]
    return pd.Series({
        "registered": df.tin.nunique(),
        "filing_rate": df.filed.mean(),
        "on_time_rate": (f.filing_delay_days == 0).mean(),
        "tax_due": f.tax_due.sum(),
        "tax_collected": df.tax_paid.sum(),
        "payment_compliance": f.tax_paid.sum() / f.tax_due.sum(),
        "effective_tax_rate": f.tax_due.sum() / f.declared_turnover.sum(),
    })


yearly = ret.groupby("year").apply(kpis, include_groups=False)
last, prev = yearly.iloc[-1], yearly.iloc[-2]
year = yearly.index[-1]

st.markdown(f"Key compliance and revenue indicators – latest period **{year}**.")
c = st.columns(5)
c[0].metric("Tax collected", C.fmt_money(last.tax_collected), f"{last.tax_collected / prev.tax_collected - 1:+.1%}")
c[1].metric("Filing rate", f"{last.filing_rate:.1%}", f"{(last.filing_rate - prev.filing_rate) * 100:+.1f} pts")
c[2].metric("On-time filing", f"{last.on_time_rate:.1%}", f"{(last.on_time_rate - prev.on_time_rate) * 100:+.1f} pts")
c[3].metric("Payment compliance", f"{last.payment_compliance:.1%}",
            f"{(last.payment_compliance - prev.payment_compliance) * 100:+.1f} pts")
gap = an.tax_gap(p["registry"], p["returns"], r["audits"], r["truth_tax"])
gtot = gap["by_sector"][["total_gap", "collected"]].sum()
c[4].metric(f"Tax gap rate ({MODEL_YEAR})", f"{gtot.total_gap / gtot.sum():.1%}")

a, b = st.columns(2)
with a:
    y = yearly.reset_index()
    fig = px.bar(y, x="year", y=["tax_due", "tax_collected"], barmode="group", height=360,
                 title="Tax declared vs collected")
    fig.update_layout(legend_title_text="", yaxis_title=None)
    st.plotly_chart(fig, width="stretch")
with b:
    fig = px.line(y, x="year", y=["filing_rate", "on_time_rate", "payment_compliance"], markers=True,
                  height=360, title="Compliance rates")
    fig.update_layout(yaxis_tickformat=".0%", legend_title_text="", yaxis_title=None)
    st.plotly_chart(fig, width="stretch")

st.subheader(f"Sectoral insights – {year}")
cur = ret[ret.year == year]
sec = cur.groupby("sector").apply(kpis, include_groups=False)
pop = C.population_scores(n, seed)
sec["mean_risk_score"] = pop.groupby("sector").risk_score.mean()
sec["share_of_revenue"] = sec.tax_collected / sec.tax_collected.sum()
sec = sec.sort_values("tax_collected", ascending=False)
st.dataframe(sec.style.format({"registered": "{:,.0f}", "tax_due": "{:,.0f}", "tax_collected": "{:,.0f}",
                               "filing_rate": "{:.1%}", "on_time_rate": "{:.1%}", "payment_compliance": "{:.1%}",
                               "effective_tax_rate": "{:.2%}", "mean_risk_score": "{:.1%}",
                               "share_of_revenue": "{:.1%}"}), width="stretch")

a, b = st.columns(2)
with a:
    reg = cur.groupby("region").apply(kpis, include_groups=False).reset_index()
    fig = px.bar(reg, x="region", y="on_time_rate", height=340, title="On-time filing by region", text_auto=".1%")
    fig.update_layout(yaxis_tickformat=".0%", xaxis_title=None)
    st.plotly_chart(fig, width="stretch")
with b:
    fig = px.scatter(sec.reset_index(), x="effective_tax_rate", y="mean_risk_score", size="tax_collected",
                     text="sector", height=340, title="Sector positioning: effective tax rate vs model risk")
    fig.update_traces(textposition="top center")
    fig.update_layout(xaxis_tickformat=".1%", yaxis_tickformat=".0%")
    st.plotly_chart(fig, width="stretch")

st.subheader("Management report")
buf = io.BytesIO()
with pd.ExcelWriter(buf, engine="openpyxl") as xw:
    yearly.to_excel(xw, sheet_name="KPIs by year")
    sec.to_excel(xw, sheet_name=f"Sectors {year}")
    gap["by_sector"].to_excel(xw, sheet_name=f"Tax gap {MODEL_YEAR}")
    pop.head(100).to_excel(xw, sheet_name="Top 100 risk cases", index=False)
    p["scorecard"].to_excel(xw, sheet_name="Data quality", index=False)
st.download_button("Download management report (Excel)", buf.getvalue(), "management_report.xlsx",
                   mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", type="primary")
