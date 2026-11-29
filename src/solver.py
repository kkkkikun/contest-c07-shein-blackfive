"""O3 pricing solver: budget-constrained discount allocation under stock truncation.

numpy-only. The solver keeps two independent safety layers:

1. **Hard budget guard** — the official README §4 publishes a demand-INDEPENDENT
   sufficient condition for budget safety: the "stock-sold subsidy upper bound"
   Σ_SKU promo_stock × max_7d(orig_price − price). We impose it as a hard cap on
   the solver, so the submitted plan cannot overrun the budget under ANY demand
   realisation. Demand-model error can then only cost GMV, never a budget
   overrun.

2. **Lagrangian allocation** — a subsidy shadow price λ prices the budget inside
   the objective; coordinate ascent over SKUs finds the tier mix that maximises
   GMV at that shadow price, with the sequential 7-day shared-inventory
   simulation embedded in every candidate evaluation.
"""
import math

import numpy as np

from .demand import TIERS, BASE_TIER, margin_ok, price_of


def _norm_cdf(z):
    """Standard normal CDF, numpy-only (Abramowitz-Stegun 7.1.26, |err|<1.5e-7)."""
    z = np.asarray(z, float)
    a = np.abs(z)
    t = 1.0 / (1.0 + 0.2316419 * a)
    poly = t * (0.319381530 + t * (-0.356563782 + t * (1.781477937 +
             t * (-1.821255978 + t * 1.330274429))))
    pdf = np.exp(-0.5 * a * a) / np.sqrt(2.0 * np.pi)
    cdf = 1.0 - pdf * poly
    return np.where(z >= 0, cdf, 1.0 - cdf)


def trunc_exp(lam, left):
    """E[min(Poisson(lam), left)] — exact Poisson truncation, numpy-only.

    E[min(X,L)] = L*P(X>=L) + E[X ; X<L] = L*(1-A) + B with A = P(X<=L-1),
    B = E[X ; X<=L-1]. The Poisson mass decays fast, so K = lam + 12*sqrt(lam+1)
    + 30 terms capture it; beyond L-1 the tail is truncated explicitly.
    """
    lam = np.asarray(lam, float)
    left = np.asarray(left, float)
    out = np.zeros_like(lam)
    Lc = np.floor(left).astype(np.int64)
    need = Lc > 0
    if not need.any():
        return out
    l = lam[need]
    L = Lc[need]
    Kcap = np.ceil(l + 12.0 * np.sqrt(l + 1.0) + 30.0).astype(np.int64)
    K = np.minimum(L - 1, Kcap)
    Kmax = int(max(K.max(), 1))
    k = np.arange(Kmax + 1)
    logpmf = (k[None, :] * np.log(np.maximum(l, 1e-300))[:, None] - l[:, None]
              - np.array([math.lgamma(int(kk) + 1) for kk in k])[None, :])
    pmf = np.exp(logpmf)
    rows = np.arange(len(l))
    csum = np.cumsum(pmf, axis=1)
    wsum = np.cumsum(pmf * k[None, :], axis=1)
    exact = (L - 1) <= Kcap
    A = np.where(exact, csum[rows, np.clip(L - 1, 0, Kmax)], 1.0)
    B = np.where(exact, wsum[rows, np.clip(L - 1, 0, Kmax)], l)
    out[need] = np.maximum(L * (1.0 - A) + B, 0.0)
    return np.clip(out, 0.0, left)


class Scenario:
    """An estimated (or reference) demand scenario the solver optimises against."""

    def __init__(self, base, e, m, beta, eta, sat, cat, sub, w, P0, cost, stock,
                 sat_from=0.3):
        self.base = np.asarray(base, float)
        self.e = np.asarray(e, float)
        self.m = np.asarray(m, float)
        self.beta = np.asarray(beta, float)
        self.eta = np.asarray(eta, float)
        self.sat = np.asarray(sat, float)
        self.cat = np.asarray(cat, int)
        self.sub = np.asarray(sub, int)
        self.w = np.asarray(w, float)
        self.P0 = np.asarray(P0, float)
        self.cost = np.asarray(cost, float)
        self.stock = np.asarray(stock, float)
        self.sat_from = float(sat_from)
        self.n, self.T = self.base.shape
        self.n_sub = len(self.beta)
        self.beta_s = self.beta[self.sub]
        self.eta_s = self.eta[self.sub]
        self.wn = self.w / np.bincount(self.sub, self.w, minlength=self.n_sub)[self.sub]
        self.prices = np.array([[price_of(float(p), d) for d in TIERS] for p in self.P0])
        self.feasible = np.array([[margin_ok(float(p), float(c), d) for d in TIERS]
                                  for p, c in zip(self.P0, self.cost)])
        # deepest margin-feasible tier per SKU (the margin rule is a hard red line:
        # an infeasible day zeroes that SKU's whole 7-day scored GMV)
        self.maxfeas = np.array([max([k for k in range(len(TIERS)) if self.feasible[i, k]] or [0])
                                  for i in range(self.n)])
        knot = np.log(1.0 - self.sat_from)
        lr = np.log(self.prices / self.P0[:, None])
        satc = self.sat[self.cat]
        self.el = np.where(lr >= knot, lr, knot + satc[:, None] * (lr - knot))
        self.ar = np.arange(self.n)
        self.cur_tiers = np.minimum(np.full(self.n, 1, int), self.maxfeas)

    # ---------------- demand ----------------
    def _expand(self, tiers):
        t = np.asarray(tiers, int)
        if t.ndim == 1:
            t = np.repeat(t[:, None], self.T, axis=1)
        return t

    def cat_terms(self, tiers):
        """D[s,t] and lb[s,t] — the category-level diversion terms."""
        t = self._expand(tiers)
        el = self.el[self.ar[:, None], t]
        wgt = self.wn[:, None] * np.exp(-self.beta_s[:, None] * el)
        D = np.empty((self.n_sub, self.T))
        lb = np.empty((self.n_sub, self.T))
        for d in range(self.T):
            D[:, d] = np.bincount(self.sub, wgt[:, d], minlength=self.n_sub)
            lb[:, d] = np.bincount(self.sub, self.wn * el[:, d], minlength=self.n_sub)
        return D, lb

    def lam(self, tiers, D, lb):
        t = self._expand(tiers)
        el = self.el[self.ar[:, None], t]
        own = np.exp(-(self.e[:, None] * self.m[None, :] + self.beta_s[:, None]) * el)
        return self.base * own / D[self.sub] * np.exp(-self.eta_s[:, None] * lb[self.sub])

    # ---------------- outcomes ----------------
    def outcome(self, tiers, D=None, lb=None):
        """Full-batch expected outcome: (gmv, subsidy, units) with sequential stock."""
        t = self._expand(tiers)
        if D is None:
            D, lb = self.cat_terms(t)
        lam = self.lam(t, D, lb)
        p = self.prices[self.ar[:, None], t]
        left = self.stock.copy()
        gmv = 0.0; sub = 0.0; units = 0.0
        for d in range(self.T):
            s = np.minimum(trunc_exp(lam[:, d], left), left)
            gmv += float(s @ p[:, d])
            sub += float(s @ (self.P0 - p[:, d]))
            units += float(s.sum())
            left -= s
        return gmv, sub, units

    def sku_outcomes(self, i, cand_tiers, D, lb):
        """Expected outcome of each candidate tier for SKU i (applied to all 7 days)."""
        K = len(cand_tiers)
        s = self.sub[i]
        el_c = self.el[i, cand_tiers]
        old = self.el[i, self.cur_tiers[i]]
        dD = self.wn[i] * (np.exp(-self.beta_s[i] * el_c) - np.exp(-self.beta_s[i] * old))
        dlb = self.wn[i] * (el_c - old)
        Dc = D[s][None, :] + dD[:, None]
        lbc = lb[s][None, :] + dlb[:, None]
        own = np.exp(-(self.e[i] * self.m[None, :] + self.beta_s[i]) * el_c[:, None])
        lam = self.base[i][None, :] * own / Dc * np.exp(-self.eta_s[i] * lbc)
        p = self.prices[i, cand_tiers]
        left = np.full(K, self.stock[i])
        gmv = np.zeros(K); sub = np.zeros(K); units = np.zeros(K)
        for d in range(self.T):
            sd_ = np.minimum(trunc_exp(lam[:, d], left), left)
            gmv += sd_ * p; sub += sd_ * (self.P0[i] - p); units += sd_
            left -= sd_
        return gmv, sub, units

    # ---------------- budget guard ----------------
    def subsidy_bound(self, tiers):
        """Demand-independent subsidy upper bound (official README §4).

        Σ_SKU promo_stock × max_7d(orig_price − price) — the maximum subsidy the
        plan could possibly incur if every SKU sold its whole 7-day stock at its
        deepest discount. If this is ≤ the nominal budget, no demand
        realisation can overrun the budget.
        """
        t = self._expand(tiers)
        p = self.prices[self.ar[:, None], t]
        return float((self.stock[:, None] * (self.P0[:, None] - p)).max(axis=1).sum())


def solve(Sc, budget, lam_list=None, sweeps=6, start=None, guard=True):
    """Solve for the discount plan.

    Returns (tiers, report) where tiers is an (n,) tier index per SKU (constant
    across the 7 promo days) and report holds the diagnostics.
    """
    if lam_list is None:
        lam_list = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.5, 2.0]
    cap = float(budget) if guard else float("inf")
    tiers0 = np.minimum(np.ones(Sc.n, int), Sc.maxfeas) if start is None else start.copy()
    best = None
    for lam in lam_list:
        tiers = tiers0.copy()
        Sc.cur_tiers = tiers
        D, lb = Sc.cat_terms(tiers)
        for _ in range(sweeps):
            changed = 0
            for i in range(Sc.n):
                cand = np.arange(0, Sc.maxfeas[i] + 1)
                g, s, u = Sc.sku_outcomes(i, cand, D, lb)
                J = g - lam * s
                cur = cand == tiers[i]
                curJ = J[cur][0] if cur.any() else -np.inf
                for b in np.argsort(-J):
                    if J[b] <= curJ + 1e-9:
                        break
                    nd = int(cand[b])
                    if nd == tiers[i]:
                        continue
                    if guard:
                        p_all = Sc.prices[Sc.ar, tiers].copy()
                        p_all[i] = Sc.prices[i, nd]
                        if float((Sc.stock * (Sc.P0 - p_all)).sum()) > cap:
                            continue
                    el_old = Sc.el[i, tiers[i]]; el_new = Sc.el[i, nd]
                    D[Sc.sub[i]] -= Sc.wn[i] * (np.exp(-Sc.beta_s[i] * el_new) -
                                                np.exp(-Sc.beta_s[i] * el_old))
                    lb[Sc.sub[i]] -= Sc.wn[i] * (el_new - el_old)
                    tiers[i] = nd
                    changed += 1
                    break
            if changed == 0:
                break
        gmv, sub, units = Sc.outcome(tiers)
        bnd = Sc.subsidy_bound(tiers)
        if bnd > cap + 1.0:
            continue
        score = gmv - 1000.0 * max(0.0, sub - budget)
        if best is None or score > best["objective"]:
            best = dict(objective=score, lam=lam, tiers=tiers, gmv=gmv, subsidy=sub,
                        units=units, bound=bnd)
    if best is None:
        # nothing met the guard: fall back to the shallowest feasible uniform plan
        tiers = np.minimum(np.zeros(Sc.n, int), Sc.maxfeas)
        gmv, sub, units = Sc.outcome(tiers)
        best = dict(objective=gmv, lam=None, tiers=tiers, gmv=gmv, subsidy=sub,
                    units=units, bound=Sc.subsidy_bound(tiers))
    return best["tiers"], best
