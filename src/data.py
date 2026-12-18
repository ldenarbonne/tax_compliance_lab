"""Synthetic tax data generator for a generic GCC-style tax administration.

All data is fictitious. Rates and thresholds are illustrative parameters,
not the rules of any real jurisdiction.

The generator produces:
  * truth tables (hidden behaviour: who is non-compliant, true tax liability)
  * "raw" source-system extracts with injected data-quality defects
  * an audit history (risk-based programme + random audit programme)
  * records received through an automatic exchange of information mechanism
"""
from __future__ import annotations

import numpy as np
import pandas as pd

YEARS = [2021, 2022, 2023, 2024, 2025]
MODEL_YEAR = 2024          # latest year with completed audits
CIT_RATE = 0.10            # illustrative corporate income tax rate
WHT_RATE = 0.05            # illustrative withholding rate on cross-border payments

# sector: (risk loading, mean cash intensity, mean true margin)
SECTORS = {
    "Construction": (0.60, 0.35, 0.10),
    "Retail Trade": (0.50, 0.55, 0.07),
    "Hospitality": (0.55, 0.60, 0.09),
    "Real Estate": (0.40, 0.20, 0.18),
    "Professional Services": (0.30, 0.25, 0.15),
    "Manufacturing": (0.10, 0.10, 0.11),
    "Logistics & Transport": (0.20, 0.20, 0.08),
    "ICT": (0.00, 0.10, 0.14),
    "Energy Services": (-0.10, 0.05, 0.16),
    "Financial Services": (-0.30, 0.02, 0.20),
}
ACTIVITY = {
    "Construction": "Contracting", "Retail Trade": "Trading", "Hospitality": "Hospitality",
    "Real Estate": "Properties", "Professional Services": "Consulting",
    "Manufacturing": "Industries", "Logistics & Transport": "Logistics", "ICT": "Technologies",
    "Energy Services": "Energy Services", "Financial Services": "Investments",
}
# size: (mean log turnover, population share, risk effect)
SIZES = {"Micro": (11.8, 0.30, 0.5), "Small": (13.2, 0.35, 0.3),
         "Medium": (14.9, 0.25, 0.0), "Large": (17.0, 0.10, -0.4)}
REGIONS = ["Region North", "Region South", "Region East", "Region West", "Capital District"]
OWNERSHIP = ["Domestic", "Foreign", "Mixed"]
JURISDICTIONS = [f"Jurisdiction {c}" for c in "ABCDEFGH"]
LEGAL_FORMS = ["LLC", "WLL", "Co.", "Holding", "Group", "Est."]
P1 = ["Al Noor", "Gulf Star", "Desert Rose", "Pearl", "Falcon", "Oasis", "Crescent", "Horizon",
      "Dune", "Marina", "Summit", "Atlas", "Zenith", "Coral", "Lighthouse", "Sapphire", "Palm",
      "Silverline", "Bayan", "Rawda", "Nakheel", "Sidra", "Lusail", "Mirage", "Barakah"]
P2 = ["United", "National", "Modern", "Global", "Royal", "Prime", "First", "Golden", "Eastern",
      "Western", "Integrated", "Advanced", "Premier", "Classic", "Smart", "Unique", "Elite"]


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _make_names(rng, sectors):
    names, seen = [], set()
    for s in sectors:
        for _ in range(20):
            n = f"{rng.choice(P1)} {rng.choice(P2)} {ACTIVITY[s]} {rng.choice(LEGAL_FORMS)}"
            if n not in seen:
                break
        else:  # very unlikely: make unique
            n = f"{n} {len(seen)}"
        seen.add(n)
        names.append(n)
    return names


def _fabricated_amount(rng, magnitude):
    """Amounts invented by a person: leading digits skewed away from 1 (violates Benford)."""
    lead = rng.choice(np.arange(1, 10), size=len(magnitude),
                      p=np.array([4, 5, 8, 11, 13, 14, 15, 15, 15]) / 100)
    rest = rng.uniform(0, 1, size=len(magnitude))
    amt = (lead + rest) * 10.0 ** magnitude
    # people also like round numbers
    roundme = rng.random(len(amt)) < 0.5
    amt[roundme] = np.round(amt[roundme], -3)
    return amt


def generate(n: int = 4000, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)

    # ------------------------------------------------------------------ registry
    sector = rng.choice(list(SECTORS), size=n, p=[.14, .16, .08, .09, .12, .09, .09, .09, .07, .07])
    size = rng.choice(list(SIZES), size=n, p=[v[1] for v in SIZES.values()])
    ownership = rng.choice(OWNERSHIP, size=n, p=[.60, .25, .15])
    tin = np.array([f"TIN{x:09d}" for x in rng.choice(10**9, size=n, replace=False)])
    reg = pd.DataFrame({
        "tin": tin,
        "name": _make_names(rng, sector),
        "sector": sector,
        "size": size,
        "region": rng.choice(REGIONS, size=n, p=[.18, .17, .15, .15, .35]),
        "ownership": ownership,
        "reg_year": rng.integers(1995, 2021, size=n),
        "cash_intensity": np.clip([rng.normal(SECTORS[s][1], 0.08) for s in sector], 0, 0.95).round(3),
        "related_party_share": np.clip(rng.beta(1.2, 8, size=n) + (ownership != "Domestic") * 0.08, 0, 0.9).round(3),
        "excise_registered": rng.random(n) < np.where(np.isin(sector, ["Retail Trade", "Hospitality"]), 0.35, 0.05),
    })

    # ------------------------------------------------------------------ hidden behaviour
    z = (-2.0 + np.array([SECTORS[s][0] for s in sector]) + 1.5 * reg.cash_intensity
         + 2.0 * reg.related_party_share + 0.4 * (ownership == "Foreign")
         + np.array([SIZES[s][2] for s in size]) + rng.normal(0, 0.5, n))
    propensity = _sigmoid(z)
    noncompliant = rng.random(n) < propensity
    u = np.where(noncompliant, rng.beta(2, 4, n) * 0.7, rng.beta(1, 30, n) * 0.05)
    fabricates = noncompliant & (rng.random(n) < 0.45)
    truth = pd.DataFrame({"tin": tin, "propensity": propensity.round(4),
                          "noncompliant": noncompliant, "underreport_share": u.round(4),
                          "fabricates_deductions": fabricates})

    # ------------------------------------------------------------------ returns panel
    base = np.exp(np.array([SIZES[s][0] for s in size]) + rng.normal(0, 0.6, n))
    growth = rng.normal(1.04, 0.05, n)
    sector_margin = np.array([SECTORS[s][2] for s in sector])
    rows = []
    for k, y in enumerate(YEARS):
        tt = base * growth ** k * rng.lognormal(0, 0.08, n)
        margin = np.clip(sector_margin + rng.normal(0, 0.04, n), -0.10, 0.40)
        te = tt * (1 - margin)
        tp = tt - te
        dt = tt * (1 - 0.15 * u)
        ded = tt * rng.uniform(0.02, 0.08, n)                 # other deductions (natural, Benford-like)
        fab_ded = _fabricated_amount(rng, np.floor(np.log10(ded * 1.6)))
        ded = np.where(fabricates, fab_ded, ded)
        core = te - tt * 0.05
        de = core * (1 + 0.08 * u) + ded
        dp = dt - de
        filed = rng.random(n) > (0.02 + 0.12 * propensity)
        late = rng.random(n) < (0.08 + 0.45 * propensity)
        delay = np.where(late, np.ceil(rng.exponential(35, n)), 0)
        full_pay = rng.random(n) < (0.92 - 0.35 * propensity)
        pay_ratio = np.where(full_pay, 1.0, rng.uniform(0.3, 0.95, n))
        due = np.maximum(dp, 0) * CIT_RATE
        wht_true = tt * reg.related_party_share.values * 0.4 * WHT_RATE
        df = pd.DataFrame({
            "tin": tin, "year": y, "filed": filed,
            "declared_turnover": np.where(filed, dt, np.nan),
            "declared_expenses": np.where(filed, de, np.nan),
            "declared_deductions": np.where(filed, ded, np.nan),
            "declared_profit": np.where(filed, dp, np.nan),
            "tax_due": np.where(filed, due, np.nan),
            "tax_paid": np.where(filed, due * pay_ratio, 0.0),
            "filing_delay_days": np.where(filed, delay, np.nan),
            "wht_declared": np.where(filed, wht_true * (1 - 0.6 * u), np.nan),
            "true_tax": np.maximum(tp, 0) * CIT_RATE,
        })
        rows.append(df)
    returns_full = pd.concat(rows, ignore_index=True)
    money = ["declared_turnover", "declared_expenses", "declared_deductions", "declared_profit",
             "tax_due", "tax_paid", "wht_declared", "true_tax"]
    returns_full[money] = returns_full[money].round(2)
    truth_tax = returns_full[["tin", "year", "true_tax"]].copy()
    returns = returns_full.drop(columns="true_tax")

    # ------------------------------------------------------------------ audits (year MODEL_YEAR)
    r24 = returns[(returns.year == MODEL_YEAR) & returns.filed].merge(reg, on="tin").merge(truth, on="tin")
    r24 = r24.merge(truth_tax[truth_tax.year == MODEL_YEAR], on=["tin", "year"])
    sec_med = (r24.declared_profit / r24.declared_turnover).groupby(r24.sector).transform("median")
    rule = (-(r24.declared_profit / r24.declared_turnover - sec_med) * 5 + r24.cash_intensity
            + (r24.filing_delay_days > 0) * 0.3 + rng.normal(0, 0.6, len(r24)))
    risk_sel = rule.rank(pct=True) > 0.90
    rand_sel = (~risk_sel) & (rng.random(len(r24)) < 0.06)
    aud = r24[risk_sel | rand_sel].copy()
    aud["programme"] = np.where(rand_sel[risk_sel | rand_sel], "Random", "Risk-based")
    gap = np.maximum(aud.true_tax - aud.tax_due, 0)
    detect = rng.uniform(0.6, 1.0, len(aud))
    noise = rng.normal(0, 1, len(aud)) * (0.02 * aud.tax_due + 20)
    aud["adjustment"] = np.maximum(gap * detect + noise, 0).round(2)
    aud["adjusted"] = aud.adjustment > np.maximum(250, 0.05 * aud.tax_due)
    audits = aud[["tin", "year", "programme", "adjustment", "adjusted"]].reset_index(drop=True)

    # prior audit history (2021-2022), used as a feature
    prior_audited = rng.random(n) < 0.10
    prior_adjusted = prior_audited & (rng.random(n) < np.where(noncompliant, 0.75, 0.08))
    reg["prior_audited"] = prior_audited
    reg["prior_adjusted"] = prior_adjusted

    # ------------------------------------------------------------------ exchange of information
    exchange, foreign_declared = _exchange_records(rng, reg, truth)
    reg["foreign_income_declared"] = foreign_declared.round(2)

    # ------------------------------------------------------------------ raw extracts with defects
    raw_registry, raw_returns = _inject_defects(rng, reg, returns)

    return {
        "raw_registry": raw_registry, "raw_returns": raw_returns, "audits": audits,
        "exchange": exchange, "truth": truth, "truth_tax": truth_tax,
    }


def _perturb_name(rng, name):
    words = name.split()
    if words[-1] in LEGAL_FORMS and rng.random() < 0.5:      # drop legal form
        words = words[:-1]
    s = " ".join(words)
    r = rng.random()
    if r < 0.25 and len(s) > 6:                              # transpose two letters (not the first)
        i = rng.integers(2, len(s) - 2)
        s = s[:i] + s[i + 1] + s[i] + s[i + 2:]
    elif r < 0.45:
        s = s.replace("Al ", "Al-")
    elif r < 0.60:
        s = s.replace(" Co.", " Company").replace(" Est.", " Establishment")
    return s.upper() if rng.random() < 0.5 else s


def _exchange_records(rng, reg, truth):
    n = len(reg)
    w = np.where(truth.noncompliant, 3.0, 1.0) * np.where(reg.ownership != "Domestic", 2.0, 1.0)
    holders = rng.choice(n, size=int(0.18 * n), replace=False, p=w / w.sum())
    recs, foreign_income = [], np.zeros(n)
    for i in holders:
        for _ in range(rng.integers(1, 3)):
            bal = rng.lognormal(13.0, 1.2)
            inc = bal * rng.uniform(0.01, 0.06)
            foreign_income[i] += inc
            t = reg.tin.iat[i]
            r = rng.random()
            rep_tin = t if r < 0.6 else (None if r < 0.8 else t[:-2] + f"{rng.integers(0, 100):02d}")
            yr = reg.reg_year.iat[i] + (0 if rng.random() < 0.9 else int(rng.choice([-1, 1])))
            recs.append((rng.choice(JURISDICTIONS), _perturb_name(rng, reg.name.iat[i]), rep_tin,
                         yr, bal, inc, t))
    for _ in range(int(0.05 * n)):                        # records with no domestic counterpart
        bal = rng.lognormal(12.5, 1.2)
        nm = f"{rng.choice(P1)} {rng.choice(['Overseas', 'Offshore', 'International'])} {rng.choice(LEGAL_FORMS)}"
        recs.append((rng.choice(JURISDICTIONS), nm, f"TIN{rng.integers(0, 10**9):09d}",
                     int(rng.integers(1995, 2021)), bal, bal * rng.uniform(0.01, 0.06), None))
    ex = pd.DataFrame(recs, columns=["sending_jurisdiction", "holder_name", "reported_tin",
                                     "incorporation_year", "account_balance", "account_income",
                                     "_true_tin"])
    ex.insert(0, "record_id", [f"EOI{k:06d}" for k in range(len(ex))])
    ex[["account_balance", "account_income"]] = ex[["account_balance", "account_income"]].round(2)
    # what taxpayers actually declared as foreign income
    nc = truth.noncompliant.values
    declared = np.where(nc, foreign_income * np.where(rng.random(n) < 0.5, 0, rng.uniform(0.2, 0.7, n)),
                        foreign_income * rng.uniform(0.95, 1.05, n))
    return ex, declared


def _inject_defects(rng, reg, returns):
    r = reg.drop(columns=[]).copy()
    n = len(r)
    idx = rng.choice(n, int(0.015 * n), replace=False)
    r.loc[idx, "sector"] = None                                        # missing sector
    idx = rng.choice(n, int(0.012 * n), replace=False)
    r.loc[idx, "tin"] = r.loc[idx, "tin"].str.lower()                  # recoverable format error
    idx = rng.choice(n, int(0.004 * n), replace=False)
    r.loc[idx, "tin"] = r.loc[idx, "tin"].str[:-1]                     # unrecoverable format error
    idx = rng.choice(n, int(0.004 * n), replace=False)
    r.loc[idx, "reg_year"] = 2031                                      # future date
    dups = r.sample(frac=0.008, random_state=int(rng.integers(1e9)))
    r = pd.concat([r, dups], ignore_index=True)                        # duplicate records
    r["source_system"] = "Taxpayer Registry"

    t = returns.copy()
    m = len(t)
    filed = t.index[t.filed]
    idx = rng.choice(filed, int(0.02 * len(filed)), replace=False)
    t.loc[idx, "declared_expenses"] = np.nan                           # missing (recoverable)
    idx = rng.choice(filed, int(0.004 * len(filed)), replace=False)
    t.loc[idx, "declared_turnover"] = -t.loc[idx, "declared_turnover"]  # invalid sign
    idx = rng.choice(filed, int(0.01 * len(filed)), replace=False)
    t.loc[idx, "declared_profit"] = (t.loc[idx, "declared_profit"] * 1.37).round(2)  # inconsistency
    orphans = t.sample(n=int(0.005 * m), random_state=int(rng.integers(1e9))).copy()
    orphans["tin"] = [f"TIN{x:09d}" for x in rng.integers(0, 10**9, len(orphans))]
    t = pd.concat([t, orphans], ignore_index=True)                     # unknown taxpayer
    t["source_system"] = "e-Filing / Payments"
    return r, t
