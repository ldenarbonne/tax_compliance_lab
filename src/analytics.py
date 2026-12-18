"""Feature engineering, risk models, tax gap estimation, exchange-of-information matching."""
from __future__ import annotations

import re
from difflib import SequenceMatcher

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data import MODEL_YEAR

NUM_FEATURES = ["log_turnover", "margin", "margin_vs_sector", "etr", "turnover_growth",
                "late_filings", "years_not_filed", "payment_ratio", "deductions_ratio",
                "round_deductions", "wht_ratio", "cash_intensity", "related_party_share",
                "prior_audited", "prior_adjusted", "excise_registered"]
CAT_FEATURES = ["sector", "size", "ownership"]


# --------------------------------------------------------------------------- features
def build_features(registry: pd.DataFrame, returns: pd.DataFrame, year: int = MODEL_YEAR) -> pd.DataFrame:
    hist = returns[returns.year <= year]
    cur = returns[(returns.year == year) & returns.filed]
    prev = returns[(returns.year == year - 1) & returns.filed][["tin", "declared_turnover"]]
    df = cur.merge(registry, on="tin", how="inner", suffixes=("", "_reg"))
    df = df.merge(prev.rename(columns={"declared_turnover": "prev_turnover"}), on="tin", how="left")
    to = df.declared_turnover.clip(lower=1)
    df["log_turnover"] = np.log10(to)
    df["margin"] = (df.declared_profit / to).clip(-1, 1)
    df["margin_vs_sector"] = df.margin - df.groupby("sector").margin.transform("median")
    df["etr"] = (df.tax_due / to).clip(0, 0.5)
    df["turnover_growth"] = (df.declared_turnover / df.prev_turnover - 1).clip(-1, 2).fillna(0)
    g = hist.groupby("tin")
    late = g.filing_delay_days.apply(lambda s: (s > 0).sum()).rename("late_filings")
    nf = hist[hist.year < year].groupby("tin").filed.apply(lambda s: (~s).sum()).rename("years_not_filed")
    paid = g.tax_paid.sum()
    due = g.tax_due.sum()
    pr = (paid / due.replace(0, np.nan)).clip(0, 1).fillna(1).rename("payment_ratio")
    df = df.merge(late, on="tin", how="left").merge(nf, on="tin", how="left").merge(pr, on="tin", how="left")
    df["deductions_ratio"] = (df.declared_deductions / to).clip(0, 1)
    df["round_deductions"] = (df.declared_deductions.round(0) % 1000 == 0).astype(int)
    df["wht_ratio"] = (df.wht_declared / to).clip(0, 1)
    for c in ["prior_audited", "prior_adjusted", "excise_registered"]:
        df[c] = df[c].astype(int)
    df[["late_filings", "years_not_filed"]] = df[["late_filings", "years_not_filed"]].fillna(0)
    return df


# --------------------------------------------------------------------------- exploratory
BENFORD = np.log10(1 + 1 / np.arange(1, 10))


def benford(values: pd.Series) -> dict:
    v = values[values > 0].dropna()
    first = (v / 10 ** np.floor(np.log10(v))).astype(int).clip(1, 9)
    obs = first.value_counts(normalize=True).reindex(range(1, 10), fill_value=0).values
    mad = float(np.mean(np.abs(obs - BENFORD)))
    n = len(v)
    chi2 = float(n * np.sum((obs - BENFORD) ** 2 / BENFORD))
    if mad < 0.006:
        verdict = "Close conformity"
    elif mad < 0.012:
        verdict = "Acceptable conformity"
    elif mad < 0.015:
        verdict = "Marginal conformity"
    else:
        verdict = "Nonconformity"
    return {"observed": obs, "expected": BENFORD, "mad": mad, "chi2": chi2, "n": n, "verdict": verdict}


def anomalies(feat: pd.DataFrame, contamination: float = 0.03, seed: int = 0) -> pd.DataFrame:
    X = feat[NUM_FEATURES].fillna(0)
    iso = IsolationForest(n_estimators=200, contamination=contamination, random_state=seed)
    iso.fit(X)
    out = feat[["tin", "name", "sector", "size"] + NUM_FEATURES[:6]].copy()
    out["anomaly_score"] = -iso.score_samples(X)
    out["is_anomaly"] = iso.predict(X) == -1
    return out.sort_values("anomaly_score", ascending=False)


# --------------------------------------------------------------------------- risk models
def _preprocessor():
    return ColumnTransformer([
        ("num", StandardScaler(), NUM_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_FEATURES),
    ])


def train_models(feat: pd.DataFrame, audits: pd.DataFrame, seed: int = 0) -> dict:
    data = feat.merge(audits[["tin", "programme", "adjustment", "adjusted"]], on="tin", how="inner")
    X = data[NUM_FEATURES + CAT_FEATURES]
    y = data.adjusted.astype(int)
    idx_tr, idx_te = train_test_split(data.index, test_size=0.3, stratify=y, random_state=seed)
    models = {
        "Logistic scorecard (benchmark)": Pipeline([("prep", _preprocessor()),
                                                    ("clf", LogisticRegression(max_iter=2000, C=0.5))]),
        "Gradient boosting (challenger)": Pipeline([("prep", _preprocessor()),
                                                    ("clf", HistGradientBoostingClassifier(
                                                        max_depth=3, learning_rate=0.05, max_iter=150, min_samples_leaf=30,
                                                        l2_regularization=2.0, random_state=seed))]),
    }
    res = {"data": data, "idx_tr": idx_tr, "idx_te": idx_te, "models": {}, "scores": {}}
    for name, m in models.items():
        m.fit(X.loc[idx_tr], y.loc[idx_tr])
        p = m.predict_proba(X)[:, 1]
        te = data.loc[idx_te]
        rnd = te.programme == "Random"
        res["models"][name] = m
        res["scores"][name] = p
        res.setdefault("metrics", {})[name] = {
            "AUC (test)": roc_auc_score(y.loc[idx_te], p[data.index.get_indexer(idx_te)]),
            "AUC (train)": roc_auc_score(y.loc[idx_tr], p[data.index.get_indexer(idx_tr)]),
            "AUC (random audits, test)": (roc_auc_score(te.adjusted[rnd], p[data.index.get_indexer(te.index[rnd])])
                                          if te.adjusted[rnd].nunique() == 2 else np.nan),
        }
    return res


def capture_curve(y: np.ndarray, adj: np.ndarray, score: np.ndarray) -> pd.DataFrame:
    order = np.argsort(-score)
    y, adj = y[order], adj[order]
    k = np.arange(1, len(y) + 1)
    return pd.DataFrame({
        "share_selected": k / len(y),
        "hit_capture": np.cumsum(y) / max(y.sum(), 1),
        "yield_capture": np.cumsum(adj) / max(adj.sum(), 1),
        "hit_rate": np.cumsum(y) / k,
    })


def importance(model, X: pd.DataFrame, y: pd.Series, seed: int = 0) -> pd.DataFrame:
    r = permutation_importance(model, X, y, n_repeats=5, random_state=seed, scoring="roc_auc")
    return (pd.DataFrame({"feature": X.columns, "importance": r.importances_mean, "std": r.importances_std})
            .sort_values("importance", ascending=False))


def scorecard_coefficients(model) -> pd.DataFrame:
    names = model.named_steps["prep"].get_feature_names_out()
    coef = model.named_steps["clf"].coef_[0]
    return (pd.DataFrame({"feature": [n.split("__", 1)[1] for n in names], "coefficient": coef})
            .assign(abs=lambda d: d.coefficient.abs()).sort_values("abs", ascending=False).drop(columns="abs"))


# --------------------------------------------------------------------------- tax gap
def tax_gap(registry, returns, audits, truth_tax, year: int = MODEL_YEAR, detection_uplift: float = 1.2) -> dict:
    cur = returns[returns.year == year].merge(registry[["tin", "sector", "size"]], on="tin")
    filers = cur[cur.filed]
    nonfilers = cur[~cur.filed]

    # 1. underreporting: extrapolate random audit results by sector
    rnd = audits[(audits.programme == "Random") & (audits.year == year)].merge(filers, on=["tin", "year"])
    overall = rnd.adjustment.sum() / max(rnd.tax_due.sum(), 1)
    by_sec = rnd.groupby("sector").agg(n=("tin", "size"), adj=("adjustment", "sum"), due=("tax_due", "sum"))
    by_sec["ratio_raw"] = by_sec.adj / by_sec.due.replace(0, np.nan)
    w = by_sec.n / (by_sec.n + 10)                       # credibility weighting towards overall ratio
    by_sec["ratio"] = (w * by_sec.ratio_raw.fillna(overall) + (1 - w) * overall) * detection_uplift
    base = filers.groupby("sector").tax_due.sum()
    ratio = by_sec.ratio.reindex(base.index).fillna(overall * detection_uplift)
    under = (ratio * base).rename("underreporting")

    # 2. non-filing: last known liability, otherwise sector x size median
    hist = returns[(returns.year < year) & returns.filed].sort_values("year")
    last_due = hist.groupby("tin").tax_due.last()
    med = filers.groupby(["sector", "size"]).tax_due.median()
    est = nonfilers.tin.map(last_due)
    fallback = pd.Series([med.get((s, z), np.nan) for s, z in zip(nonfilers.sector, nonfilers["size"])],
                         index=nonfilers.index)
    nonfilers = nonfilers.assign(est_liability=est.fillna(fallback).fillna(0) * (1 + overall * detection_uplift))
    nonfile = nonfilers.groupby("sector").est_liability.sum().rename("non_filing")

    # 3. non-payment (observed)
    nonpay = (filers.tax_due - filers.tax_paid).clip(lower=0).groupby(filers.sector).sum().rename("non_payment")

    est_tab = pd.concat([under, nonfile, nonpay], axis=1).fillna(0)
    est_tab["total_gap"] = est_tab.sum(axis=1)
    est_tab["collected"] = cur.groupby("sector").tax_paid.sum()
    est_tab["gap_rate"] = est_tab.total_gap / (est_tab.total_gap + est_tab.collected)

    # synthetic ground truth (only possible because the data is simulated)
    tt = cur.merge(truth_tax, on=["tin", "year"])
    truth = {
        "underreporting": float((tt[tt.filed].true_tax - tt[tt.filed].tax_due).sum()),
        "non_filing": float(tt[~tt.filed].true_tax.sum()),
        "non_payment": float(nonpay.sum()),
    }
    truth["total_gap"] = sum(truth.values())
    return {"by_sector": est_tab.sort_values("total_gap", ascending=False), "truth": truth,
            "random_audits": len(rnd), "overall_ratio": overall}


# --------------------------------------------------------------------------- exchange of information
_FORMS = r"\b(LLC|WLL|CO|COMPANY|HOLDING|GROUP|EST|ESTABLISHMENT)\b"


def normalise(name: str) -> str:
    s = re.sub(r"[^A-Z0-9 ]", " ", str(name).upper().replace("-", " "))
    s = re.sub(_FORMS, " ", s)
    return re.sub(r"\s+", " ", s).strip()


def match_exchange(exchange: pd.DataFrame, registry: pd.DataFrame, threshold: float = 0.88) -> pd.DataFrame:
    reg = registry[["tin", "name", "reg_year"]].copy()
    reg["norm"] = reg.name.map(normalise)
    reg["key"] = reg.norm.str[:1]
    tins = set(reg.tin)
    blocks = {k: g for k, g in reg.groupby("key")}
    out = []
    for r in exchange.itertuples(index=False):
        if isinstance(r.reported_tin, str) and r.reported_tin in tins:
            out.append((r.record_id, r.reported_tin, "TIN exact", 1.0))
            continue
        nm = normalise(r.holder_name)
        cand = blocks.get(nm[:1])
        best, best_tin = 0.0, None
        if cand is not None:
            c = cand[(cand.reg_year - r.incorporation_year).abs() <= 1]
            for t, n in zip(c.tin, c.norm):
                sm = SequenceMatcher(None, nm, n)
                if sm.quick_ratio() < best:
                    continue
                s = sm.ratio()
                if s > best:
                    best, best_tin = s, t
        if best >= threshold:
            out.append((r.record_id, best_tin, "Name + year (fuzzy)", round(best, 3)))
        else:
            out.append((r.record_id, None, "Unmatched", round(best, 3)))
    m = pd.DataFrame(out, columns=["record_id", "matched_tin", "match_type", "confidence"])
    return exchange.merge(m, on="record_id")


def exchange_relevance(matched: pd.DataFrame, registry: pd.DataFrame) -> pd.DataFrame:
    g = (matched[matched.matched_tin.notna()]
         .groupby("matched_tin")
         .agg(records=("record_id", "size"), jurisdictions=("sending_jurisdiction", "nunique"),
              total_balance=("account_balance", "sum"), reported_income=("account_income", "sum"),
              min_confidence=("confidence", "min"))
         .reset_index().rename(columns={"matched_tin": "tin"}))
    g = g.merge(registry[["tin", "name", "sector", "size", "foreign_income_declared"]], on="tin", how="left")
    g["undeclared_income"] = (g.reported_income - g.foreign_income_declared).clip(lower=0)
    g["undeclared_share"] = g.undeclared_income / g.reported_income.replace(0, np.nan)
    g["relevance_score"] = (0.5 * g.undeclared_income.rank(pct=True) + 0.3 * g.undeclared_share.fillna(0)
                            + 0.2 * g.min_confidence).round(3)
    return g.sort_values("relevance_score", ascending=False)
