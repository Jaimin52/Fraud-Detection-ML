import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

MISSING = "__MISSING__"

class CausalEntityEncoder(BaseEstimator, TransformerMixin):
    """
    Strictly causal history features for ONE entity column.
    Input columns: [entity, TransactionAmt, TransactionDT]
    Outputs:
      {e}_txn_count_log      log1p(# prior txns of this entity)
      {e}_ref_amount         shrinkage mean of prior amounts
      {e}_amt_deviation      current amount - reference
      {e}_log_time_since_prev log1p(seconds since prior txn), -1 if none

    Causality: searchsorted(side='left') counts only history rows with
    time STRICTLY less than the current row's time, so
    fit_transform(X) == fit(X).transform(X) is exactly leak-free
    (same-timestamp rows cannot see each other).
    """
    def __init__(self, entity_column, shrinkage_k=10.0):
        self.entity_column = entity_column
        self.shrinkage_k = shrinkage_k

    def _prep(self, X):
        e = X.iloc[:, 0].fillna(MISSING).astype(str).to_numpy()
        a = pd.to_numeric(X.iloc[:, 1], errors="coerce").to_numpy(dtype=float)
        t = pd.to_numeric(X.iloc[:, 2], errors="coerce").to_numpy(dtype=float)
        return e, a, t

    def fit(self, X, y=None):
        e, a, t = self._prep(X)
        order = np.argsort(t, kind="mergesort")
        self.times_ = t[order]
        nn = ~np.isnan(a[order])
        self.pref_cnt_ = np.concatenate([[0.0], np.cumsum(nn)])
        self.pref_sum_ = np.concatenate([[0.0], np.cumsum(np.where(nn, a[order], 0.0))])
        self.hist_ = {}
        df = pd.DataFrame({"e": e, "a": a, "t": t})
        for ent, g in df[df.e != MISSING].groupby("e", sort=False):
            g = g.sort_values("t", kind="mergesort")
            tt, aa = g.t.to_numpy(float), g.a.to_numpy(float)
            m = ~np.isnan(aa)
            self.hist_[ent] = (
                tt,
                np.concatenate([[0.0], np.cumsum(m)]),
                np.concatenate([[0.0], np.cumsum(np.where(m, aa, 0.0))]),
            )
        return self

    def fit_transform(self, X, y=None, **kw):
        # Strictly prior by construction (searchsorted 'left' on full history).
        return self.fit(X, y).transform(X)

    def transform(self, X):
        if not hasattr(self, "times_"):
            raise RuntimeError("CausalEntityEncoder must be fitted first.")
        e, a, t = self._prep(X)
        n = len(e)
        gpos = np.searchsorted(self.times_, t, "left")
        g_cnt, g_sum = self.pref_cnt_[gpos], self.pref_sum_[gpos]
        g_mean = np.divide(g_sum, g_cnt, out=np.zeros(n), where=g_cnt > 0)

        cnt = np.zeros(n); ref = g_mean.copy(); gap = np.full(n, np.nan)

        for ent, idx in pd.Series(e).groupby(pd.Series(e), sort=False).groups.items():
            if ent == MISSING or ent not in self.hist_:
                continue
            idx = np.asarray(idx, dtype=np.int64)
            ht, hc, hs = self.hist_[ent]
            pos = np.searchsorted(ht, t[idx], "left")
            c, s = hc[pos], hs[pos]
            cnt[idx] = c
            valid = c > 0
            if valid.any():
                w = c[valid] / (c[valid] + self.shrinkage_k)
                r = ref[idx].copy()
                r[valid] = w * (s[valid] / c[valid]) + (1 - w) * g_mean[idx][valid]
                ref[idx] = r
            prior = pos - 1
            has = prior >= 0
            gg = np.full(len(idx), np.nan)
            gg[has] = t[idx][has] - ht[prior[has]]
            gap[idx] = gg

        dev = np.zeros(n)
        usable = (cnt > 0) & ~np.isnan(a)
        dev[usable] = a[usable] - ref[usable]
        gap_feat = np.where(np.isnan(gap), -1.0, np.log1p(np.nan_to_num(gap)))

        return np.column_stack([np.log1p(cnt), ref, dev, gap_feat]).astype(np.float32)

    def get_feature_names_out(self, input_features=None):
        e = self.entity_column
        return np.array([f"{e}_txn_count_log", f"{e}_ref_amount",
                         f"{e}_amt_deviation", f"{e}_log_time_since_prev"], dtype=object)