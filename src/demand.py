"""O3 demand estimation from a package's observable history.

numpy-only. Reads only history.csv / promo_skus.csv / constraints.json — never the
published demand parameters — so the same code runs on the development package and
on the blind package.

Structure of the estimated demand model (see docs/method.md):
    lam[i,t] = base[i,t] * own[i,t] / D[s,t] * exp(-eta[s] * lb[s,t])
    own[i,t] = exp(-(e[i]*m[t] + beta[s]) * el[i,t])
with el[i,t] the (saturated) log price ratio of the chosen discount tier.
"""
import csv
import json
import math
import os

import numpy as np

TIERS = (0.0, 0.1, 0.2, 0.3, 0.5)
BASE_TIER = 2


# --------------------------------------------------------------------------
# package IO
# --------------------------------------------------------------------------
def load_package(pkg_dir):
    """Read history.csv, promo_skus.csv and constraints.json from a package dir."""
    def read_csv(name):
        with open(os.path.join(pkg_dir, name), encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))
    with open(os.path.join(pkg_dir, "constraints.json"), encoding="utf-8") as f:
        cons = json.load(f)
    return read_csv("history.csv"), read_csv("promo_skus.csv"), cons


def build_arrays(hist, skus, cons):
    """Pack the package's tables into dense arrays indexed by (sku, history-day)."""
    sku_ids = [s["sku_id"] for s in skus]
    idx = {s: i for i, s in enumerate(sku_ids)}
    hist_dates = sorted({r["date"] for r in hist})
    n, T = len(sku_ids), len(hist_dates)
    dcol = {d: t for t, d in enumerate(hist_dates)}
    imp = np.zeros((n, T)); uv = np.zeros((n, T)); atc = np.zeros((n, T))
    sal = np.zeros((n, T)); stk = np.zeros((n, T)); price = np.zeros((n, T))
    ratio = np.zeros((n, T)); ptest = np.zeros((n, T), int)
    site_ev = ["regular"] * T
    for r in hist:
        i = idx[r["sku_id"]]; t = dcol[r["date"]]
        imp[i, t] = float(r["impressions"]); uv[i, t] = float(r["uv"])
        atc[i, t] = float(r["add_to_cart"]); sal[i, t] = float(r["sales"])
        stk[i, t] = float(r["stock_available"]); price[i, t] = float(r["price"])
        ratio[i, t] = price[i, t] / max(float(r["orig_price"]), 1e-9)
        ptest[i, t] = int(r["price_test"])
        site_ev[t] = r["site_event"]
    P0 = np.array([float(s["orig_price"]) for s in skus])
    cost = np.array([float(s["cost"]) for s in skus])
    stock = np.array([float(s["promo_stock"]) for s in skus])
    cats = sorted({s["category"] for s in skus})
    subs = sorted({s["sub_category"] for s in skus})
    cat = np.array([cats.index(s["category"]) for s in skus], int)
    sub = np.array([subs.index(s["sub_category"]) for s in skus], int)
    return dict(sku_ids=sku_ids, hist_dates=hist_dates, imp=imp, uv=uv, atc=atc,
                sal=sal, stk=stk, price=price, ratio=ratio, ptest=ptest, site_ev=site_ev,
                P0=P0, cost=cost, stock=stock, cat=cat, sub=sub,
                cat_names=cats, sub_names=subs, cons=cons)


# --------------------------------------------------------------------------
# price / margin rules (mirrors the published rule constants)
# --------------------------------------------------------------------------
def price_of(P0, disc):
    """售价 = 原价 × (1 − 折扣)，按分四舍五入。"""
    c = int(round(P0 * 100)); k = int(round((1 - disc) * 10000))
    return ((c * k + 5000) // 10000) / 100.0


def margin_ok(P0, cost, disc):
    """毛利率 (售价 − 成本)/售价 ≥ 5%，整数分精确比较。"""
    p = int(round(price_of(P0, disc) * 100)); c = int(round(cost * 100))
    return (p - c) * 100 >= 5 * p


# --------------------------------------------------------------------------
# estimation
# --------------------------------------------------------------------------
def estimate_elasticity(A):
    """Per-SKU own-price elasticity from the randomized single-SKU price rows.

    The official README §7 documents two randomized experiment types: per-SKU
    random repricing (price_test=1) and sub-category random weeks
    (price_test=2). Only the per-SKU arm varies one SKU's price at a time, so
    the within-SKU slope of log(add-to-cart rate) on log(price ratio) on that arm
    is not confounded by the legacy pricing algorithm (which prices off heat and
    stock-out risk — the official warns that a naive price/sales regression is
    biased).

    Sign convention: the kernel's own-price response is
    own = exp(-(e*m + beta) * el) with el = log(ratio) < 0, so a steeper (more
    negative) add-to-cart slope means a HIGHER elasticity.
    """
    lr = np.log(np.maximum(A["ratio"], 1e-9))
    atc, uv = A["atc"], A["uv"]
    rate = np.where(uv > 0, atc / np.maximum(uv, 1e-9), np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        y = np.log(np.maximum(rate, 1e-9))
    n = A["P0"].shape[0]
    slope = np.full(n, np.nan)
    cnt = np.zeros(n)
    for i in range(n):
        m = (A["ptest"][i] == 1) & np.isfinite(y[i]) & (uv[i] > 0) & (atc[i] > 0)
        if m.sum() < 6 or np.ptp(lr[i][m]) < 0.05:
            continue
        X = np.c_[np.ones(m.sum()), lr[i][m]]
        try:
            c, *_ = np.linalg.lstsq(X, y[i][m], rcond=None)
        except np.linalg.LinAlgError:
            continue
        slope[i] = c[1]; cnt[i] = m.sum()
    return slope, cnt


def estimate_category_diversion(A):
    """Sub-category diversion strength from the randomized sub-category weeks.

    On the price_test=2 arm an entire sub-category is repriced together for a
    week, alternating between two price levels. The joint price move shifts the
    sub-category's own demand, and the residual after removing each SKU's own
    price effect identifies how much of the response is category-level.
    """
    lr = np.log(np.maximum(A["ratio"], 1e-9))
    atc, uv = A["atc"], A["uv"]
    with np.errstate(invalid="ignore", divide="ignore"):
        y = np.log(np.maximum(np.where(uv > 0, atc / np.maximum(uv, 1e-9), np.nan), 1e-9))
    n_sub = len(A["sub_names"])
    beta = np.ones(n_sub)
    eta = np.full(n_sub, 0.2)
    for s in range(n_sub):
        ii = np.where(A["sub"] == s)[0]
        if len(ii) < 3:
            continue
        m = (A["ptest"][ii] == 2) & (uv[ii] > 0) & (atc[ii] > 0)
        if m.sum() < 12:
            continue
        # de-mean within SKU so the sub-category mean price is the only regressor
        rows, ys, own, cat_mean = [], [], [], []
        for k, i in enumerate(ii):
            mm = m[k]
            if mm.sum() < 4:
                continue
            xs = lr[i][mm]
            if np.ptp(xs) < 0.05:
                continue
            yy = y[i][mm]
            rows.append(np.ones(mm.sum())); ys.append(yy); own.append(xs)
            cat_mean.append(np.full(mm.sum(), xs.mean()))
        if not rows:
            continue
        X = np.c_[np.concatenate(rows), np.concatenate(own), np.concatenate(cat_mean)]
        Y = np.concatenate(ys)
        try:
            coef, *_ = np.linalg.lstsq(X, Y, rcond=None)
        except np.linalg.LinAlgError:
            continue
        own_b, cat_b = float(coef[1]), float(coef[2])
        # own_b is the SKU's own elasticity proxy; the category coefficient is
        # the marginal response to the sub-category's joint price move.
        if np.isfinite(cat_b) and cat_b < 0:
            beta[s] = float(np.clip(-own_b, 0.3, 3.0))
            eta[s] = float(np.clip(-cat_b, 0.02, 0.8))
    return beta, eta


def estimate_traffic(A):
    """Promo-week traffic shape and elasticity amplification from the history.

    The promo week is a site-wide traffic uplift over regular days that rises
    toward Black Friday, and price sensitivity is amplified near Black Friday.
    The history contains site-wide event days and a warm-up ramp (the official
    README §2/§7); both are site-wide, so they are read off the daily totals.
    """
    daily = A["sal"].sum(0)
    site = A["site_ev"]
    reg = [t for t in range(len(daily)) if site[t] == "regular"]
    evt = [t for t in range(len(daily)) if site[t] == "event"]
    warm = [t for t in range(len(daily)) if site[t] == "warmup"]
    reg_mean = float(np.mean([daily[t] for t in reg])) if reg else float(daily.mean())
    warm_ramp = np.ones(7)
    if len(warm) >= 7:
        for k in range(7):
            warm_ramp[k] = daily[warm[-7 + k]] / max(reg_mean, 1e-9)
    else:
        warm_ramp = np.linspace(1.0, 1.35, 7)
    evt_ratio = float(np.mean([daily[t] for t in evt]) / max(reg_mean, 1e-9)) if evt else 2.0
    return dict(reg_mean=reg_mean, evt_ratio=evt_ratio, warm_ramp=warm_ramp,
                daily=daily, reg_idx=reg, evt_idx=evt, warm_idx=warm)


def estimate_saturation(A, n_cat):
    """Per-category deep-discount saturation from the randomized price arm.

    Beyond a depth threshold the marginal response to a deeper discount decays.
    The saturation coefficient is read off how the add-to-cart response flattens
    in the deepest observed discount bucket relative to the shallow ones.
    """
    lr = np.log(np.maximum(A["ratio"], 1e-9))
    atc, uv = A["atc"], A["uv"]
    with np.errstate(invalid="ignore", divide="ignore"):
        y = np.log(np.maximum(np.where(uv > 0, atc / np.maximum(uv, 1e-9), np.nan), 1e-9))
    sat = np.full(n_cat, 0.4)
    for c in range(n_cat):
        ii = np.where(A["cat"] == c)[0]
        if len(ii) < 8:
            continue
        deep = lr[ii] < -0.45
        shallow = (lr[ii] > -0.25) & (lr[ii] < -0.05)
        if deep.sum() < 20 or shallow.sum() < 20:
            continue
        # response in the deep bucket vs the shallow bucket
        d = y[ii][deep].mean() - y[ii][shallow].mean()
        s = lr[ii][deep].mean() - lr[ii][shallow].mean()
        if not np.isfinite(d) or not np.isfinite(s) or abs(s) < 1e-6:
            continue
        ratio = d / s
        # ratio near 1 => no compression; ratio near 0 => heavy saturation
        sat[c] = float(np.clip(ratio, 0.05, 1.0))
    return sat


def estimate_scenario(A, sat_from=0.3):
    """Assemble an estimated demand scenario from the observable history."""
    n = len(A["sku_ids"])
    n_cat = len(A["cat_names"])
    n_sub = len(A["sub_names"])

    # --- own-price elasticity per SKU -------------------------------------
    slope, cnt = estimate_elasticity(A)
    ok = cnt > 0
    e_raw = np.where(ok, -slope, np.nan)           # higher = more elastic
    med = float(np.nanmedian(e_raw[ok])) if ok.any() else 0.6
    e = np.where(ok, np.maximum(e_raw, 0.02), med)
    wgt = np.clip(cnt / 12.0, 0.0, 1.0)           # shrink low-evidence SKUs
    e = wgt * e + (1.0 - wgt) * med
    e = np.clip(e, 0.02, 4.0)

    # --- category-level parameters ----------------------------------------
    beta, eta = estimate_category_diversion(A)
    sat = estimate_saturation(A, n_cat)

    # --- promo-week base demand -------------------------------------------
    traf = estimate_traffic(A)
    hist_level = A["sal"].mean(1)
    promo_uplift = float(np.mean(traf["warm_ramp"][-3:])) if len(traf["warm_ramp"]) else 1.2
    base = hist_level[:, None] * traf["warm_ramp"][None, :] * promo_uplift

    # --- elasticity amplification across the promo week --------------------
    # Event days in history show the same "sensitivity rises near the peak"
    # pattern the official describes for Black Friday; map the event-day
    # elasticity lift onto the promo week.
    m = np.linspace(1.05, 1.05 + 0.5 * max(traf["evt_ratio"] - 1.0, 0.0), 7)

    # --- exposure weights (traffic share inside the sub-category) ----------
    share = A["sal"].sum(1)
    w = np.ones(n)
    for s in range(n_sub):
        ii = np.where(A["sub"] == s)[0]
        tot = share[ii].sum()
        if tot > 0:
            w[ii] = share[ii] / tot * len(ii)
    w = np.maximum(w, 1e-3)

    return dict(base=base, e=e, m=m, beta=beta, eta=eta, sat=sat,
                cat=A["cat"], sub=A["sub"], w=w, P0=A["P0"], cost=A["cost"],
                stock=A["stock"], sat_from=sat_from,
                diagnostics=dict(elasticity_identified=int(ok.sum()),
                                 elasticity_median=float(med),
                                 traffic=traf))
