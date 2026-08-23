import platform, sys, numpy as np, pandas as pd
from datetime import datetime, timezone
class FraudInferenceBundle:
    def __init__(self, pipeline, threshold, model_name, required_input_columns):
        self.pipeline = pipeline; self.threshold = float(threshold); self.model_name = model_name; self.required_input_columns = list(required_input_columns)
    def _prepare_raw(self, X):
        if not isinstance(X, pd.DataFrame): raise TypeError("Need DataFrame")
        miss = [c for c in self.required_input_columns if c not in X.columns]
        if miss: raise ValueError(f"Missing raw cols: {miss[:20]}")
        return X
    def predict_proba(self, X): return self.pipeline.predict_proba(self._prepare_raw(X))[:, 1]
    def predict(self, X): return (self.predict_proba(X) >= self.threshold).astype(np.int8)

def collect_environment_metadata(cfg):
    m = {"python_version": sys.version, "platform": platform.platform(), "pipeline_version": cfg.pipeline_version, "run_utc": datetime.now(timezone.utc).isoformat(), "numpy": np.__version__, "pandas": pd.__version__}
    try: import sklearn; m["sklearn"] = sklearn.__version__
    except: pass
    return m
