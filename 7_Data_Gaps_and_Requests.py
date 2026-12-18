import pandas as pd
import streamlit as st

from src import analytics as an
from src import common as C
from src import quality as dq

C.setup("Data Gaps & Requests", "🗂️")
n, seed = C.key()
r = C.raw(n, seed)
p = C.pipeline(n, seed)

t1, t2 = st.tabs(["Data gap register", "Rapid information request"])

with t1:
    st.markdown("Register of **missing or incomplete tax data** needed for official tasks and risk analysis, "
                "built from the validation results and the exchange-of-information matching. "
                "Owners, priorities and status can be edited, then exported for the coordination meeting.")
    iss = p["issues"]
    m = C.matched_exchange(n, seed, 0.88)
    cat = dq.catalogue().set_index(["table", "field"])
    usage = {
        "sector": "Risk model, sector benchmarks, tax gap", "declared_expenses": "Margin indicators, risk model",
        "tin": "All linkages", "reg_year": "Exchange matching", "declared_turnover": "All indicators",
        "declared_profit": "Tax assessment, risk model", "filing_delay_days": "Compliance KPIs",
    }
    rows = []
    for (table, rule, field), g in iss.groupby(["table", "rule", "field"]):
        if rule == "Filed late":
            continue
        owner = cat.loc[(table, field), "data_owner"] if (table, field) in cat.index else "Data Office"
        cnt = len(g)
        rows.append((table, field, rule, cnt, owner, usage.get(field, "Analytics"),
                     "High" if cnt > 100 or field == "tin" else "Medium", "Open"))
    rows.append(("exchange", "reported_tin", "TIN missing in received records", int(m.reported_tin.isna().sum()),
                 "International Cooperation Dept.", "Exchange matching", "High", "Open"))
    rows.append(("exchange", "holder_name", "Record not matched to registry", int(m.matched_tin.isna().sum()),
                 "International Cooperation Dept.", "Undeclared income analysis", "Medium", "Open"))
    reg = pd.DataFrame(rows, columns=["table", "field", "gap", "records", "data_owner", "used_for",
                                      "priority", "status"])
    edited = st.data_editor(
        reg, hide_index=True, width="stretch", num_rows="dynamic",
        column_config={
            "priority": st.column_config.SelectboxColumn(options=["High", "Medium", "Low"]),
            "status": st.column_config.SelectboxColumn(options=["Open", "Requested", "In progress", "Closed"]),
        })
    st.download_button("Download register (CSV)", edited.to_csv(index=False), "data_gap_register.csv")

with t2:
    st.markdown("Prepare a **taxpayer brief** quickly for an urgent internal case or for a request handled by "
                "the International Cooperation department. Fields are filtered by the requester's clearance.")
    reg_df = p["registry"]
    c1, c2 = st.columns(2)
    requester = c1.selectbox("Requester", ["Risk Analyst", "Auditor", "Senior Management", "International Cooperation"])
    pop = C.population_scores(n, seed)
    default = pop.tin.iloc[0]
    tin = c2.selectbox("Taxpayer (TIN)", reg_df.tin.sort_values(), index=int(reg_df.tin.sort_values().tolist().index(default)))

    info = dq.apply_access(reg_df[reg_df.tin == tin], "registry", requester)
    rets = dq.apply_access(p["returns"][p["returns"].tin == tin].drop(columns="source_system"), "returns", requester)
    score = pop.loc[pop.tin == tin, "risk_score"]
    m = C.matched_exchange(n, seed, 0.88)
    eoi = m[m.matched_tin == tin].drop(columns=["_true_tin"])
    aud = r["audits"][r["audits"].tin == tin]
    issues = p["issues"][p["issues"].tin == tin]

    st.markdown("#### Registry information")
    st.dataframe(info.drop(columns="source_system"), hide_index=True, width="stretch")
    c1, c2, c3 = st.columns(3)
    c1.metric("Model risk score", f"{score.iloc[0]:.1%}" if len(score) else "n/a")
    c2.metric("Exchanged account records", len(eoi))
    c3.metric("Data-quality issues on file", len(issues))
    st.markdown("#### Filing and payment history")
    st.dataframe(rets, hide_index=True, width="stretch")
    if requester in ("Auditor", "International Cooperation"):
        st.markdown("#### Exchange of information")
        st.dataframe(eoi, hide_index=True, width="stretch")
    st.markdown("#### Audit history")
    st.dataframe(aud, hide_index=True, width="stretch")

    brief = [f"TAXPAYER BRIEF – {tin}", f"Prepared for: {requester}", "",
             "Registry:", info.drop(columns="source_system").T.to_string(header=False), "",
             f"Model risk score: {score.iloc[0]:.1%}" if len(score) else "Model risk score: n/a", "",
             "Filing history:", rets.to_string(index=False), "",
             f"Exchanged account records: {len(eoi)}", f"Audits on file: {len(aud)}",
             f"Data-quality issues: {len(issues)}", "",
             "Synthetic data – for demonstration only. Information shared with a partner jurisdiction must be "
             "limited to what the applicable exchange agreement allows."]
    st.download_button("Download brief (TXT)", "\n".join(brief), f"brief_{tin}.txt", type="primary")
