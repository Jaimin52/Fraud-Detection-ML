import numpy as np, pandas as pd
from scipy import sparse
def json_safe(v):
    if isinstance(v, np.integer): return int(v)
    if isinstance(v, np.floating): return float(v)
    if isinstance(v, np.bool_): return bool(v)
    if v is None: return None
    try:
        if pd.isna(v): return None
    except: pass
    return v
def safe_model_filename(n): return n.lower().replace(" ", "_").replace("+", "plus").replace("/", "_").replace("(", "").replace(")", "").replace(",", "")
def downcast_dataframe(df):
    for c in df.select_dtypes(include=["int64"]).columns: df[c] = pd.to_numeric(df[c], downcast="integer")
    for c in df.select_dtypes(include=["float64"]).columns: df[c] = pd.to_numeric(df[c], downcast="float")
    return df
def ensure_float32_matrix(X, dense=False):
    if sparse.issparse(X): return np.asarray(X.toarray(), dtype=np.float32) if dense else X.astype(np.float32)
    if dense: return np.asarray(X, dtype=np.float32)
    if hasattr(X, "astype"):
        try: return X.astype(np.float32, copy=False)
        except: return np.asarray(X, dtype=np.float32)
    return np.asarray(X, dtype=np.float32)
