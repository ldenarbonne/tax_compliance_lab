"""Data validation, cleansing and data catalogue."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from src.data import CIT_RATE

TIN_RE = re.compile(r"^TIN\d{9}$")
CURRENT_YEAR = 2026

# --------------------------------------------------------------------------- catalogue
CATALOGUE = [
    # table, field, description, type, source, owner, sensitivity, validation rule
    ("registry", "tin", "Taxpayer identification number (primary key)", "string", "Taxpayer Registry", "Registration Dept.", "Restricted", "Matches ^TIN\\d{9}$; unique"),
    ("registry", "name", "Registered legal name", "string", "Taxpayer Registry", "Registration Dept.", "Confidential", "Not null"),
    ("registry", "sector", "Main economic activity (sector)", "category", "Taxpayer Registry", "Registration Dept.", "Internal", "In reference list"),
    ("registry", "size", "Size segment based on turnover band", "category", "Taxpayer Registry", "Registration Dept.", "Internal", "In {Micro, Small, Medium, Large}"),
    ("registry", "region", "Administrative region of registered address", "category", "Taxpayer Registry", "Registration Dept.", "Internal", "In reference list"),
    ("registry", "ownership", "Ownership structure", "category", "Taxpayer Registry", "Registration Dept.", "Internal", "In {Domestic, Foreign, Mixed}"),
    ("registry", "reg_year", "Year of registration / incorporation", "integer", "Taxpayer Registry", "Registration Dept.", "Internal", f"1950 <= value <= {CURRENT_YEAR}"),
    ("registry", "cash_intensity", "Share of cash receipts in turnover (declared profile)", "float", "Taxpayer Registry", "Registration Dept.", "Confidential", "0 <= value <= 1"),
    ("registry", "related_party_share", "Share of transactions with related parties", "float", "Taxpayer Registry", "Registration Dept.", "Confidential", "0 <= value <= 1"),
    ("registry", "excise_registered", "Registered for excise tax", "boolean", "Taxpayer Registry", "Registration Dept.", "Internal", "Boolean"),
    ("registry", "foreign_income_declared", "Foreign-source income declared in the latest return", "float", "e-Filing", "Returns Processing Dept.", "Confidential", ">= 0"),
    ("returns", "year", "Tax period (calendar year)", "integer", "e-Filing", "Returns Processing Dept.", "Internal", "In covered periods"),
    ("returns", "filed", "Return filed for the period", "boolean", "e-Filing", "Returns Processing Dept.", "Internal", "Boolean"),
    ("returns", "declared_turnover", "Declared turnover", "float", "e-Filing", "Returns Processing Dept.", "Confidential", ">= 0 when filed"),
    ("returns", "declared_expenses", "Declared deductible expenses", "float", "e-Filing", "Returns Processing Dept.", "Confidential", "Not null when filed"),
    ("returns", "declared_deductions", "Other deductions (subset of expenses)", "float", "e-Filing", "Returns Processing Dept.", "Confidential", ">= 0 when filed"),
    ("returns", "declared_profit", "Declared taxable profit", "float", "e-Filing", "Returns Processing Dept.", "Confidential", "= turnover - expenses (tolerance 1)"),
    ("returns", "tax_due", "Tax assessed on the return", "float", "e-Filing", "Returns Processing Dept.", "Confidential", ">= 0"),
    ("returns", "tax_paid", "Tax paid for the period", "float", "Payments", "Collection Dept.", "Confidential", ">= 0"),
    ("returns", "filing_delay_days", "Days between deadline and filing date", "integer", "e-Filing", "Returns Processing Dept.", "Internal", ">= 0"),
    ("returns", "wht_declared", "Withholding tax declared on cross-border payments", "float", "e-Filing", "Returns Processing Dept.", "Confidential", ">= 0"),
    ("exchange", "record_id", "Identifier of the received record", "string", "Exchange of Information", "International Cooperation Dept.", "Restricted", "Unique"),
    ("exchange", "sending_jurisdiction", "Partner jurisdiction that sent the record", "category", "Exchange of Information", "International Cooperation Dept.", "Restricted", "In partner list"),
    ("exchange", "holder_name", "Account holder name as reported", "string", "Exchange of Information", "International Cooperation Dept.", "Restricted", "Not null"),
    ("exchange", "reported_tin", "Domestic TIN as reported by the partner (may be missing)", "string", "Exchange of Information", "International Cooperation Dept.", "Restricted", "Format check when present"),
    ("exchange", "account_balance", "Year-end account balance", "float", "Exchange of Information", "International Cooperation Dept.", "Restricted", ">= 0"),
    ("exchange", "account_income", "Gross income credited to the account", "float", "Exchange of Information", "International Cooperation Dept.", "Restricted", ">= 0"),
    ("audits", "programme", "Audit programme (risk-based or random)", "category", "Audit Case Management", "Audit Dept.", "Confidential", "In {Risk-based, Random}"),
    ("audits", "adjustment", "Additional tax assessed after audit", "float", "Audit Case Management", "Audit Dept.", "Confidential", ">= 0"),
]
CATALOGUE_COLS = ["table", "field", "description", "type", "source_system", "data_owner",
                  "sensitivity", "validation_rule"]


def catalogue() -> pd.DataFrame:
    return pd.DataFrame(CATALOGUE, columns=CATALOGUE_COLS)


# --------------------------------------------------------------------------- validation
def validate(raw_registry: pd.DataFrame, raw_returns: pd.DataFrame) -> pd.DataFrame:
    """Return one row per detected issue."""
    issues = []

    def add(table, rule, dimension, field, mask, df, key="tin"):
        for k in df.loc[mask, key].astype(str):
            issues.append((table, rule, dimension, field, k))

    r = raw_registry
    add("registry", "TIN format invalid", "Validity", "tin", ~r.tin.str.match(TIN_RE), r)
    add("registry", "Duplicate record", "Uniqueness", "tin", r.duplicated(keep="first"), r)
    add("registry", "Sector missing", "Completeness", "sector", r.sector.isna(), r)
    add("registry", "Registration year in the future", "Validity", "reg_year", r.reg_year > CURRENT_YEAR, r)

    t = raw_returns
    f = t.filed
    known = set(r.tin.str.upper())
    add("returns", "Unknown taxpayer (orphan return)", "Consistency", "tin", ~t.tin.isin(known), t)
    add("returns", "Expenses missing", "Completeness", "declared_expenses", f & t.declared_expenses.isna(), t)
    add("returns", "Negative turnover", "Validity", "declared_turnover", f & (t.declared_turnover < 0), t)
    calc = t.declared_turnover - t.declared_expenses
    add("returns", "Profit != turnover - expenses", "Consistency", "declared_profit",
        f & t.declared_expenses.notna() & ((t.declared_profit - calc).abs() > 1) & (t.declared_turnover >= 0), t)
    add("returns", "Filed late", "Timeliness", "filing_delay_days", f & (t.filing_delay_days > 0), t)
    return pd.DataFrame(issues, columns=["table", "rule", "dimension", "field", "tin"])


def dq_scorecard(raw_registry, raw_returns, issues) -> pd.DataFrame:
    """Share of records passing each data-quality dimension, by source table."""
    out = []
    sizes = {"registry": len(raw_registry), "returns": len(raw_returns)}
    for (table, dim), g in issues.groupby(["table", "dimension"]):
        out.append((table, dim, len(g), 1 - len(g) / sizes[table]))
    sc = pd.DataFrame(out, columns=["table", "dimension", "issues", "pass_rate"])
    return sc


# --------------------------------------------------------------------------- cleansing
def cleanse(raw_registry: pd.DataFrame, raw_returns: pd.DataFrame):
    """Apply cleansing rules. Returns (registry, returns, quarantine, log)."""
    log = []
    r = raw_registry.copy()
    n0 = len(r)
    r = r.drop_duplicates()
    log.append(("registry", "Remove exact duplicates", n0 - len(r)))
    fixable = ~r.tin.str.match(TIN_RE) & r.tin.str.upper().str.match(TIN_RE)
    r.loc[fixable, "tin"] = r.loc[fixable, "tin"].str.upper()
    log.append(("registry", "Standardise TIN case", int(fixable.sum())))
    bad = ~r.tin.str.match(TIN_RE)
    q_reg = r[bad].assign(reason="Unrecoverable TIN format")
    r = r[~bad]
    log.append(("registry", "Quarantine unrecoverable TIN", int(bad.sum())))
    fut = r.reg_year > CURRENT_YEAR
    r.loc[fut, "reg_year"] = np.nan
    log.append(("registry", "Set future registration year to null (for review)", int(fut.sum())))
    miss = r.sector.isna()
    r.loc[miss, "sector"] = "Unknown"
    log.append(("registry", "Flag missing sector as 'Unknown'", int(miss.sum())))

    t = raw_returns.copy()
    orphan = ~t.tin.isin(set(r.tin))
    q_ret = t[orphan].assign(reason="Unknown taxpayer")
    t = t[~orphan]
    log.append(("returns", "Quarantine orphan returns", int(orphan.sum())))
    neg = t.filed & (t.declared_turnover < 0)
    q_ret = pd.concat([q_ret, t[neg].assign(reason="Negative turnover")])
    t = t[~neg]
    log.append(("returns", "Quarantine negative turnover", int(neg.sum())))
    miss = t.filed & t.declared_expenses.isna()
    t.loc[miss, "declared_expenses"] = t.loc[miss, "declared_turnover"] - t.loc[miss, "declared_profit"]
    log.append(("returns", "Derive missing expenses from turnover - profit", int(miss.sum())))
    calc = t.declared_turnover - t.declared_expenses
    inc = t.filed & ((t.declared_profit - calc).abs() > 1)
    t.loc[inc, "declared_profit"] = calc[inc]
    t.loc[inc, "tax_due"] = np.maximum(calc[inc], 0) * CIT_RATE
    log.append(("returns", "Recompute inconsistent profit and tax due", int(inc.sum())))

    quarantine = pd.concat([q_reg[["tin", "source_system", "reason"]],
                            q_ret[["tin", "source_system", "reason"]]], ignore_index=True)
    log = pd.DataFrame(log, columns=["table", "rule", "records_affected"])
    return r.reset_index(drop=True), t.reset_index(drop=True), quarantine, log


# --------------------------------------------------------------------------- access control
ROLE_ACCESS = {
    "Risk Analyst": {"Public", "Internal", "Confidential"},
    "Auditor": {"Public", "Internal", "Confidential", "Restricted"},
    "Senior Management": {"Public", "Internal"},
    "International Cooperation": {"Public", "Internal", "Confidential", "Restricted"},
}


def apply_access(df: pd.DataFrame, table: str, role: str) -> pd.DataFrame:
    """Mask columns whose sensitivity level is not granted to the role."""
    cat = catalogue()
    allowed = ROLE_ACCESS[role]
    out = df.copy()
    for _, c in cat[cat.table == table].iterrows():
        if c.field in out.columns and c.sensitivity not in allowed:
            if out[c.field].dtype == object:
                out[c.field] = out[c.field].astype(str).str[:3] + "•••••"
            else:
                out[c.field] = np.nan
    return out
