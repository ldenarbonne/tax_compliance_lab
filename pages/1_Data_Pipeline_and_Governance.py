import duckdb
import pandas as pd
import plotly.express as px
import streamlit as st

from src import common as C
from src import quality as dq

C.setup("Data Pipeline & Governance", "🗄️")
n, seed = C.key()
r = C.raw(n, seed)
p = C.pipeline(n, seed)

st.markdown("End-to-end cycle of tax data: **acquisition → validation → cleansing → storage → evaluation**, "
            "with a central data dictionary and sensitivity-based access control.")

t1, t2, t3, t4, t5 = st.tabs(["Pipeline", "Quality scorecard", "Data catalogue", "Access control", "SQL workbench"])

with t1:
    raw_n = len(r["raw_registry"]) + len(r["raw_returns"])
    clean_n = len(p["registry"]) + len(p["returns"])
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Records acquired", f"{raw_n:,}")
    c2.metric("Issues detected", f"{len(p['issues']):,}")
    c3.metric("Records quarantined", f"{len(p['quarantine']):,}")
    c4.metric("Records in clean layer", f"{clean_n:,}")

    st.markdown("**Acquisition**")
    st.dataframe(pd.DataFrame([
        ("Taxpayer Registry", "registry", len(r["raw_registry"]), "Daily batch"),
        ("e-Filing / Payments", "returns", len(r["raw_returns"]), "Daily batch"),
        ("Audit Case Management", "audits", len(r["audits"]), "Weekly batch"),
        ("Exchange of Information", "exchange", len(r["exchange"]), "Annual / on receipt"),
    ], columns=["Source system", "Table", "Records", "Frequency"]), hide_index=True, width="stretch")

    a, b = st.columns(2)
    with a:
        st.markdown("**Validation – issues by rule**")
        cnt = p["issues"].groupby(["table", "rule", "dimension"]).size().reset_index(name="issues")
        fig = px.bar(cnt.sort_values("issues"), x="issues", y="rule", color="dimension", orientation="h",
                     height=380)
        fig.update_layout(yaxis_title=None, margin=dict(l=0, r=0, t=10, b=0))
        st.plotly_chart(fig, width="stretch")
    with b:
        st.markdown("**Cleansing – rules applied**")
        st.dataframe(p["log"], hide_index=True, width="stretch")
        st.caption("'Filed late' is a timeliness indicator of taxpayer behaviour, not a defect to correct.")

    with st.expander(f"Quarantine ({len(p['quarantine'])} records awaiting review)"):
        st.dataframe(p["quarantine"].groupby(["source_system", "reason"]).size().reset_index(name="records"),
                     hide_index=True)
        st.dataframe(p["quarantine"].head(200), hide_index=True, width="stretch")

with t2:
    sc = p["scorecard"]
    fig = px.bar(sc, x="dimension", y="pass_rate", color="table", barmode="group", text_auto=".1%",
                 range_y=[0.7, 1.0], height=380)
    fig.update_layout(yaxis_tickformat=".0%", margin=dict(t=10))
    st.plotly_chart(fig, width="stretch")
    st.dataframe(sc.style.format({"pass_rate": "{:.2%}"}), hide_index=True, width="stretch")
    st.caption("Pass rate = 1 − records failing the dimension's rules / records in the source table.")

with t3:
    cat = dq.catalogue()
    f1, f2 = st.columns(2)
    tables = f1.multiselect("Table", sorted(cat.table.unique()), default=sorted(cat.table.unique()))
    sens = f2.multiselect("Sensitivity", ["Public", "Internal", "Confidential", "Restricted"],
                          default=["Internal", "Confidential", "Restricted"])
    view = cat[cat.table.isin(tables) & cat.sensitivity.isin(sens)]
    st.dataframe(view, hide_index=True, width="stretch", height=420)
    st.download_button("Download data dictionary (CSV)", cat.to_csv(index=False), "data_dictionary.csv")

with t4:
    role = st.selectbox("View the registry as…", list(dq.ROLE_ACCESS))
    st.write("Granted sensitivity levels:", ", ".join(sorted(dq.ROLE_ACCESS[role])))
    st.dataframe(dq.apply_access(p["registry"].head(25), "registry", role), hide_index=True,
                 width="stretch")
    st.caption("Columns above the role's clearance are masked (text) or blanked (numbers), "
               "following the sensitivity defined in the data dictionary.")

with t5:
    st.markdown("Query the clean analytical layer in SQL. Tables: `registry`, `returns`, `audits`, `exchange`.")
    default = """SELECT r.sector,
       COUNT(*)                                  AS returns_filed,
       ROUND(SUM(t.tax_due) / 1e6, 2)            AS tax_due_m,
       ROUND(AVG(t.filing_delay_days > 0), 3)    AS late_share
FROM returns t JOIN registry r USING (tin)
WHERE t.filed AND t.year = 2025
GROUP BY r.sector
ORDER BY tax_due_m DESC"""
    q = st.text_area("SQL", default, height=200)
    if st.button("Run query", type="primary"):
        if not q.strip().lower().startswith(("select", "with")):
            st.error("Only read-only SELECT / WITH queries are allowed.")
        else:
            con = duckdb.connect()
            con.register("registry", p["registry"])
            con.register("returns", p["returns"])
            con.register("audits", r["audits"])
            con.register("exchange", r["exchange"].drop(columns="_true_tin"))
            try:
                st.dataframe(con.execute(q).df(), hide_index=True, width="stretch")
            except Exception as e:  # noqa: BLE001
                st.error(f"Query error: {e}")
            finally:
                con.close()
