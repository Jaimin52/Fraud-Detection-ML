import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import sparse
try: import shap; SHAP_AVAILABLE = True
except: shap = None; SHAP_AVAILABLE = False

def run_shap_explainability(est, X, names, cfg, logger):
    if not SHAP_AVAILABLE: logger.info("SHAP missing"); return
    try:
        rng = np.random.RandomState(cfg.random_state)
        sz = min(cfg.shap_sample_size, X.shape[0])
        idx = rng.choice(X.shape[0], size=sz, replace=False)
        X_s = np.asarray(X[idx].toarray() if sparse.issparse(X[idx]) else X[idx], dtype=np.float32)
        logger.info(f"SHAP on {sz} rows")
        try:
            exp = shap.TreeExplainer(est); sv = exp.shap_values(X_s)
        except:
            exp = shap.Explainer(est, X_s); sv = exp(X_s).values
        if isinstance(sv, list): sv_p = sv[1] if len(sv)==2 else sv[0]
        else: sv_p = np.asarray(sv)
        if sv_p.ndim == 3: sv_p = sv_p[:, :, 1 if sv_p.shape[-1]==2 else 0]
        plt.figure(); shap.summary_plot(sv_p, X_s, feature_names=list(names), show=False)
        plt.tight_layout(); plt.savefig(cfg.report_dir / "shap_summary.png", dpi=160, bbox_inches="tight"); plt.close()
    except Exception as e: logger.info(f"SHAP failed: {e}")
