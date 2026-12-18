# Tax Compliance Risk Lab

An end-to-end **risk data and modelling workbench for a tax administration**, built with Python and Streamlit.
It covers the full cycle of tax data, from acquisition and governance to predictive audit targeting,
tax gap monitoring, executive reporting and the analysis of data received through international exchange
of information.

> **All data is synthetic.** The app simulates a generic GCC-style tax administration. Tax rates and
> thresholds are illustrative parameters, not the rules of any real jurisdiction.

## Pages

| # | Page | What it does |
|---|------|--------------|
| – | **Overview** | Headline figures, page map, architecture |
| 1 | **Data Pipeline & Governance** | Acquisition from four source systems, rule-based validation (completeness, validity, uniqueness, consistency, timeliness), cleansing with quarantine and reason codes, data-quality scorecard, central data dictionary with metadata and sensitivity levels, role-based masking, read-only SQL workbench (DuckDB) |
| 2 | **Exploratory Risk Analytics** | Sector profiles (effective tax rate, deductions, margins), first-digit Benford tests with Nigrini MAD thresholds, Isolation Forest anomaly detection |
| 3 | **Audit Targeting Model** | Logistic scorecard (benchmark) vs gradient boosting (challenger), AUC on test and on random audits (selection-bias check), capacity-constrained hit rate and yield capture, permutation importance, population scoring and downloadable audit plan |
| 4 | **Tax Gap Monitoring** | Bottom-up gap estimate (random-audit extrapolation with credibility weighting and detection uplift, non-filing, non-payment) back-tested against the synthetic ground truth |
| 5 | **Executive Dashboard** | Compliance and revenue KPIs, trends, sectoral and regional insights, Excel management report |
| 6 | **International Data Exchange** | Matching of exchanged account records to the registry (exact TIN, then blocked fuzzy name matching), precision/recall, data quality by partner jurisdiction, undeclared foreign income and relevance ranking |
| 7 | **Data Gaps & Requests** | Editable register of missing or incomplete data with owners and priorities; rapid taxpayer brief for urgent cases and international cooperation requests, filtered by clearance |

## Synthetic data model

* **Registry** – taxpayers with sector, size, region, ownership, cash intensity, related-party share.
* **Returns** – five tax periods (2021–2025): turnover, expenses, deductions, profit, tax due and paid, filing delay, withholding tax.
* **Hidden behaviour** – a latent non-compliance propensity drives underreporting (turnover suppression, expense inflation, fabricated deductions), non-filing, late filing and non-payment.
* **Audits** – risk-based programme plus a random audit programme on 2024 returns.
* **Exchange of information** – account records from eight partner jurisdictions, with noisy names and missing or wrong TINs.
* **Data defects** – duplicates, invalid TINs, missing values, sign errors, inconsistencies and orphan records are injected into the raw extracts.

Because the data is simulated, the true tax gap and the true identity behind each exchanged record are known:
the app uses them to **back-test** the gap estimate and to measure **matching precision and recall**.

## Run locally

```bash
git clone https://github.com/ldenarbonne/tax-compliance-risk-lab.git
cd tax-compliance-risk-lab
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## Deploy on Streamlit Community Cloud

1. Push the repository to GitHub.
2. On [share.streamlit.io](https://share.streamlit.io), click **Create app → Deploy a public app from GitHub**.
3. Select the repository and branch `main`. The main file path is **`streamlit_app.py`**, the Community Cloud default.
4. Optionally choose a custom subdomain (e.g. `tax-compliance-risk-lab`) and click **Deploy**.

## Project structure

```
tax-compliance-risk-lab/
├── streamlit_app.py            # entry point: grouped navigation (st.navigation)
├── Overview.py                 # home page
├── pages/                      # one file per page (1–7), registered in streamlit_app.py
├── src/
│   ├── data.py                 # synthetic data generator
│   ├── quality.py              # validation, cleansing, data dictionary, access control
│   ├── analytics.py            # features, Benford, anomalies, models, tax gap, EOI matching
│   └── common.py               # cached pipeline and shared layout
├── .streamlit/config.toml
└── requirements.txt
```

## Limitations

* Synthetic data only; parameters are illustrative.
* Models are trained on a few hundred audits and are meant to demonstrate the method, not production performance.
* A production set-up would add model governance (independent validation, monitoring, override policy), lineage tracking and persistent storage.

## Author

Laurent Motais de Narbonne – [LinkedIn](https://www.linkedin.com/in/laurent-motais-de-narbonne/) · [Publications](https://ldenarbonne.github.io/)
