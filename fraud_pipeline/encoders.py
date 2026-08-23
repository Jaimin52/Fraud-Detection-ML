import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

MISSING_VALUE = "__MISSING__"
MISSING_CARD = "__MISSING_CARD__"

class FrequencyEncoder(BaseEstimator, TransformerMixin):
    def __init__(self):
        self.mappings_ = None
        self.feature_names_in_ = None

    def fit(self, X, y=None):
        if not isinstance(X, pd.DataFrame):
            X_arr = np.asarray(X)
            if X_arr.ndim != 2: raise ValueError("FrequencyEncoder expects a 2D input.")
            columns = [f"x{i}" for i in range(X_arr.shape[1])]
            X = pd.DataFrame(X_arr, columns=columns)
        self.feature_names_in_ = list(X.columns)
        self.mappings_ = {}
        for column in self.feature_names_in_:
            counts = X[column].fillna(MISSING_VALUE).astype(str).value_counts(normalize=True)
            self.mappings_[column] = counts.to_dict()
        return self

    def transform(self, X):
        if self.mappings_ is None: raise RuntimeError("FrequencyEncoder must be fitted before transform.")
        if not isinstance(X, pd.DataFrame):
            X_arr = np.asarray(X)
            if X_arr.ndim != 2 or X_arr.shape[1] != len(self.feature_names_in_): raise ValueError("Feature shape changed.")
            X = pd.DataFrame(X_arr, columns=self.feature_names_in_)
        else:
            missing = [column for column in self.feature_names_in_ if column not in X.columns]
            if missing: raise ValueError(f"FrequencyEncoder is missing columns: {missing}")
            X = X[self.feature_names_in_]
        result = np.zeros((len(X), len(self.feature_names_in_)), dtype=np.float32)
        for j, column in enumerate(self.feature_names_in_):
            result[:, j] = X[column].fillna(MISSING_VALUE).astype(str).map(self.mappings_[column]).fillna(0.0).to_numpy(dtype=np.float32, copy=False)
        return result

    def get_feature_names_out(self, input_features=None):
        if input_features is not None: return np.asarray(input_features, dtype=object)
        if self.feature_names_in_ is not None: return np.asarray(self.feature_names_in_, dtype=object)
        return np.array([f"x{i}" for i in range(len(self.mappings_))], dtype=object)

class CardAggregateEncoder(BaseEstimator, TransformerMixin):
    def __init__(self, shrinkage_k: float = 10.0):
        self.shrinkage_k = shrinkage_k

    @staticmethod
    def _normalize_card(value): return MISSING_CARD if pd.isna(value) else str(value)

    @staticmethod
    def _prepare_input(X):
        if hasattr(X, "iloc"):
            if X.shape[1] != 3: raise ValueError("CardAggregateEncoder expects [card_id, amount, time].")
            cards = X.iloc[:, 0].reset_index(drop=True).map(CardAggregateEncoder._normalize_card)
            amounts = pd.to_numeric(X.iloc[:, 1].reset_index(drop=True), errors="coerce")
            times = pd.to_numeric(X.iloc[:, 2].reset_index(drop=True), errors="coerce")
            return cards, amounts, times
        arr = np.asarray(X, dtype=object)
        if arr.ndim != 2 or arr.shape[1] != 3: raise ValueError("CardAggregateEncoder expects a 2D input with 3 columns.")
        cards = pd.Series(arr[:, 0]).map(CardAggregateEncoder._normalize_card)
        amounts = pd.to_numeric(pd.Series(arr[:, 1]), errors="coerce")
        times = pd.to_numeric(pd.Series(arr[:, 2]), errors="coerce")
        return cards, amounts, times

    def _fit_histories(self, cards, amounts, times):
        n_rows = len(times)
        if n_rows == 0:
            self.global_times_ = np.array([], dtype=np.float64)
            self.global_prefix_txn_count_ = np.zeros(1, dtype=np.float64)
            self.global_prefix_amount_count_ = np.zeros(1, dtype=np.float64)
            self.global_prefix_amount_sum_ = np.zeros(1, dtype=np.float64)
            self.card_history_ = {}
            return
        order = np.argsort(times, kind="mergesort")
        sorted_times = times[order]
        sorted_amounts = amounts[order]
        self.global_times_ = sorted_times
        self.global_prefix_txn_count_ = np.arange(n_rows + 1, dtype=np.float64)
        amount_notna = ~np.isnan(sorted_amounts)
        self.global_prefix_amount_count_ = np.concatenate([[0.0], np.cumsum(amount_notna.astype(np.float64))])
        self.global_prefix_amount_sum_ = np.concatenate([[0.0], np.cumsum(np.where(amount_notna, sorted_amounts, 0.0))])
        self.card_history_ = {}
        frame = pd.DataFrame({"card": cards, "amount": amounts, "time": times})
        known = frame[frame["card"] != MISSING_CARD]
        for card, group in known.groupby("card", sort=False):
            group = group.sort_values("time", kind="mergesort")
            card_times = group["time"].to_numpy(dtype=np.float64)
            card_amounts = group["amount"].to_numpy(dtype=np.float64)
            card_amount_notna = ~np.isnan(card_amounts)
            self.card_history_[card] = (
                card_times,
                np.arange(len(card_times) + 1, dtype=np.float64),
                np.concatenate([[0.0], np.cumsum(card_amount_notna.astype(np.float64))]),
                np.concatenate([[0.0], np.cumsum(np.where(card_amount_notna, card_amounts, 0.0))]),
            )

    def fit(self, X, y=None):
        cards, amounts, times = self._prepare_input(X)
        if times.isna().any(): raise ValueError("TransactionDT contains NaN.")
        if hasattr(X, "columns"): self.feature_names_in_ = list(X.columns)
        else: self.feature_names_in_ = ["card_id", "amount", "time"]
        self.global_mean_ = float(amounts.mean()) if amounts.notna().any() else 0.0
        self._fit_histories(cards.to_numpy(dtype=object), amounts.to_numpy(dtype=np.float64), times.to_numpy(dtype=np.float64))
        return self

    def fit_transform(self, X, y=None, **fit_params):
        self.fit(X, y)
        cards, amounts, times = self._prepare_input(X)
        n_rows = len(cards)
        if n_rows == 0: return np.empty((0, 3), dtype=np.float32)
        work = pd.DataFrame({"_row_index": np.arange(n_rows, dtype=np.int64), "_card": cards.to_numpy(dtype=object, copy=True), "_amount": amounts.to_numpy(dtype=np.float64, copy=True), "_time": times.to_numpy(dtype=np.float64, copy=True)})
        time_agg = work.groupby("_time", sort=True).agg(_txn_count=("_row_index", "size"), _amount_count=("_amount", "count"), _amount_sum=("_amount", "sum")).reset_index()
        time_agg["_prior_txn_count"] = time_agg["_txn_count"].cumsum() - time_agg["_txn_count"]
        time_agg["_prior_amount_count"] = time_agg["_amount_count"].cumsum() - time_agg["_amount_count"]
        time_agg["_prior_amount_sum"] = time_agg["_amount_sum"].cumsum() - time_agg["_amount_sum"]
        time_agg["_prior_global_mean"] = np.divide(time_agg["_prior_amount_sum"], time_agg["_prior_amount_count"], out=np.zeros(len(time_agg), dtype=np.float64), where=time_agg["_prior_amount_count"] > 0)
        work = work.merge(time_agg[["_time", "_prior_global_mean"]], on="_time", how="left", validate="many_to_one")
        known = work[work["_card"] != MISSING_CARD]
        if not known.empty:
            card_time = known.groupby(["_card", "_time"], sort=True).agg(_txn_count=("_row_index", "size"), _amount_count=("_amount", "count"), _amount_sum=("_amount", "sum")).reset_index().sort_values(["_card", "_time"], kind="mergesort")
            card_time["_prior_txn_count"] = card_time.groupby("_card")["_txn_count"].cumsum() - card_time["_txn_count"]
            card_time["_prior_amount_count"] = card_time.groupby("_card")["_amount_count"].cumsum() - card_time["_amount_count"]
            card_time["_prior_amount_sum"] = card_time.groupby("_card")["_amount_sum"].cumsum() - card_time["_amount_sum"]
            valid_card = card_time["_prior_amount_count"] > 0
            card_time["_prior_card_mean"] = np.divide(card_time["_prior_amount_sum"], card_time["_prior_amount_count"], out=np.full(len(card_time), np.nan, dtype=np.float64), where=valid_card)
            card_time = card_time.merge(time_agg[["_time", "_prior_global_mean"]], on="_time", how="left", validate="many_to_one")
            card_time["_prior_card_mean"] = card_time["_prior_card_mean"].fillna(0.0)
            weight = card_time["_prior_amount_count"] / (card_time["_prior_amount_count"] + self.shrinkage_k)
            card_time["_reference"] = np.where(valid_card, weight * card_time["_prior_card_mean"] + (1.0 - weight) * card_time["_prior_global_mean"], card_time["_prior_global_mean"])
            work = work.merge(card_time[["_card", "_time", "_prior_txn_count", "_prior_amount_count", "_reference"]], on=["_card", "_time"], how="left", validate="many_to_one")
            work["_prior_txn_count"] = work["_prior_txn_count"].fillna(0.0)
            work["_prior_amount_count"] = work["_prior_amount_count"].fillna(0.0)
            work["_reference"] = work["_reference"].fillna(work["_prior_global_mean"])
        else:
            work["_prior_txn_count"] = 0.0
            work["_prior_amount_count"] = 0.0
            work["_reference"] = work["_prior_global_mean"]
        work = work.sort_values("_row_index").reset_index(drop=True)
        amount_values = work["_amount"].to_numpy(dtype=np.float64)
        reference = work["_reference"].to_numpy(dtype=np.float64)
        prior_txn_count = work["_prior_txn_count"].to_numpy(dtype=np.float64)
        prior_amount_count = work["_prior_amount_count"].to_numpy(dtype=np.float64)
        known_card = work["_card"].to_numpy(dtype=object) != MISSING_CARD
        usable = known_card & (prior_amount_count > 0.0) & ~np.isnan(amount_values)
        deviation = np.zeros(n_rows, dtype=np.float64)
        deviation[usable] = amount_values[usable] - reference[usable]
        return np.column_stack([np.log1p(prior_txn_count), reference, deviation]).astype(np.float32)

    def transform(self, X):
        if not hasattr(self, "global_times_"): raise RuntimeError("CardAggregateEncoder must be fitted before transform.")
        cards, amounts, times = self._prepare_input(X)
        n_rows = len(cards)
        if n_rows == 0: return np.empty((0, 3), dtype=np.float32)
        cards_arr = cards.to_numpy(dtype=object, copy=True)
        amounts_arr = amounts.to_numpy(dtype=np.float64, copy=True)
        times_arr = times.to_numpy(dtype=np.float64, copy=True)
        if np.isnan(times_arr).any(): raise ValueError("TransactionDT contains NaN.")
        global_idx = np.searchsorted(self.global_times_, times_arr, side="left")
        global_amount_count = self.global_prefix_amount_count_[global_idx]
        global_amount_sum = self.global_prefix_amount_sum_[global_idx]
        global_mean = np.divide(global_amount_sum, global_amount_count, out=np.zeros(n_rows, dtype=np.float64), where=global_amount_count > 0)
        prior_txn_count = np.zeros(n_rows, dtype=np.float64)
        prior_amount_count = np.zeros(n_rows, dtype=np.float64)
        reference = global_mean.copy()
        known_card = np.zeros(n_rows, dtype=bool)
        card_series = pd.Series(cards_arr)
        for card, idx in card_series.groupby(card_series, sort=False).groups.items():
            if card == MISSING_CARD or card not in self.card_history_: continue
            idx = np.asarray(idx, dtype=np.int64)
            hist_times, hist_txn_prefix, hist_amount_count_prefix, hist_amount_sum_prefix = self.card_history_[card]
            pos = np.searchsorted(hist_times, times_arr[idx], side="left")
            card_txn_count = hist_txn_prefix[pos]
            card_amount_count = hist_amount_count_prefix[pos]
            card_amount_sum = hist_amount_sum_prefix[pos]
            prior_txn_count[idx] = card_txn_count
            prior_amount_count[idx] = card_amount_count
            known_card[idx] = True
            valid = card_amount_count > 0
            if np.any(valid):
                raw_mean = np.zeros(len(idx), dtype=np.float64)
                np.divide(card_amount_sum, card_amount_count, out=raw_mean, where=card_amount_count > 0)
                weight = card_amount_count / (card_amount_count + self.shrinkage_k)
                g_mean = global_mean[idx]
                ref_values = reference[idx].copy()
                ref_values[valid] = weight[valid] * raw_mean[valid] + (1.0 - weight[valid]) * g_mean[valid]
                reference[idx] = ref_values
        usable = known_card & (prior_amount_count > 0.0) & ~np.isnan(amounts_arr)
        deviation = np.zeros(n_rows, dtype=np.float64)
        deviation[usable] = amounts_arr[usable] - reference[usable]
        return np.column_stack([np.log1p(prior_txn_count), reference, deviation]).astype(np.float32)

    def get_feature_names_out(self, input_features=None):
        return np.array(["card_txn_count_log", "card_historical_avg_amount", "amt_vs_causal_reference"], dtype=object)
