import re
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from .utils import downcast_dataframe

_D_COLUMN_PATTERN = re.compile(r"^D\d+$")

class FeatureEngineer(BaseEstimator, TransformerMixin):
    def __init__(self, transaction_time_column="TransactionDT", amount_column="TransactionAmt", card_id_column="card1", drop_columns=()):
        self.transaction_time_column = transaction_time_column
        self.amount_column = amount_column
        self.card_id_column = card_id_column
        self.drop_columns = tuple(drop_columns)

    def fit(self, X, y=None):
        self.input_columns_ = list(X.columns)
        self.required_input_columns_ = [c for c in X.columns if c not in set(self.drop_columns)]
        return self

    def transform(self, X):
        cols = [c for c in self.input_columns_ if c in X.columns]
        out = X[cols].copy()
        
        # 1. Time-based features
        if self.transaction_time_column in out.columns:
            t = out[self.transaction_time_column]
            out["hour_of_elapsed_day"] = ((t // 3600) % 24).astype("int16")
            out["relative_day"] = (t // 86400).astype("int32")
            out["relative_week_day"] = ((t // 86400) % 7).astype("int8")
            
        # 2. Amount-based features
        if self.amount_column in out.columns:
            a = out[self.amount_column]
            out["TransactionAmt_log"] = np.sign(a) * np.log1p(np.abs(a))
            out["is_refund"] = (a < 0).astype("int8")
            out["TransactionAmt_decimal"] = (a - np.floor(a)).round(3)
            
        # 3. Missing value count
        excl = set(self.drop_columns) | {self.transaction_time_column}
        miss_cols = [c for c in out.columns if c not in excl]
        if miss_cols: 
            out["row_missing_count"] = out[miss_cols].isna().sum(axis=1).astype("int16")
            
        # 4. Identity availability
        if "DeviceType" in out.columns: 
            out["identity_available"] = out["DeviceType"].notna().astype("int8")
            
        # 5. Card ID cleaning
        if self.card_id_column in out.columns: 
            out[self.card_id_column] = out[self.card_id_column].astype(object).where(out[self.card_id_column].notna(), np.nan)

        # ==========================================
        # 🚀 IEEE-CIS "SECRET SAUCE" FEATURES
        # ==========================================
        # 1. D-column interactions: Time deltas normalized by TransactionDT
        # This creates a "relative age" of the event, which is highly predictive.
        d_cols = [c for c in out.columns if _D_COLUMN_PATTERN.match(c)]
        if d_cols:
            time_base = out[self.transaction_time_column].astype("float32") + 1.0
            for c in d_cols:
                out[f"{c}_ratio"] = (out[c].astype("float32") / time_base).astype("float32")
                
        # 2. C-column interactions: Counts normalized by log transaction amount
        # A high count of matching properties on a very small transaction is a major fraud signal.
        c_cols = [c for c in out.columns if c.startswith('C')]
        if c_cols:
            amt_base = np.log1p(out[self.amount_column].clip(lower=0).astype("float32")) + 1.0
            for c in c_cols:
                out[f"{c}_per_amt"] = (out[c].astype("float32") / amt_base).astype("float32")
        # 7. Composite pseudo-identity (UID). card1 alone is a noisy proxy for "same person" --
        # different genuine cardholders collide on it. Combining card1+card2+addr1 is a well-known,
        # much stronger fingerprint for "likely same underlying customer" on this dataset, and gives
        # the causal entity encoder (see causal_entities.py) something better to build velocity/
        # recency features on than card1 alone. Kept OUT of get_feature_columns' automatic
        # categorical detection (see modeling.py's exclude_columns) since as a raw one-hot/frequency
        # feature it would just be a high-cardinality near-duplicate of its parts -- its value is in
        # feeding the entity encoder, not standing alone as a feature.
        uid_parts = [c for c in ("card1", "card2", "addr1") if c in out.columns]
        if len(uid_parts) >= 2:
            uid = out[uid_parts[0]].astype("Int64").astype(str)
            for c in uid_parts[1:]:
                uid = uid + "_" + out[c].astype("Int64").astype(str)
            # NOTE: plain object dtype, not pandas "category" -- CausalEntityEncoder's
            # fillna(MISSING) hard-errors on a Categorical Series when MISSING isn't already
            # a registered category. uid is excluded from the generic categorical/one-hot
            # feature path anyway (see entity_only_columns), so there's no upside to category
            # dtype here and it only broke the entity encoder on real data.
            out["uid"] = uid.astype(object)

        # ==========================================

        # 6. Drop target/ID columns
        drop_ex = [c for c in self.drop_columns if c in out.columns]
        if drop_ex: 
            out = out.drop(columns=drop_ex)
            
        return downcast_dataframe(out)


def get_feature_columns(X, cat_num, t_time, exclude_columns=()):
    exclude = set(exclude_columns)
    cat = [c for c in X.select_dtypes(include=["object", "string", "category"]).columns.tolist() if c not in exclude]
    for c in cat_num:
        if c in X.columns and c not in cat and c not in exclude: 
            cat.append(c)
    num = [c for c in X.columns if c not in cat and c != t_time and c not in exclude]
    return num, cat