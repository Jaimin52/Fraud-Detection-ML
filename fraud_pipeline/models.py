from dataclasses import dataclass
from typing import Any
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import SGDClassifier
from lightgbm import LGBMClassifier

@dataclass(frozen=True)
class ModelSpec:
    name: str
    estimator: Any
    kind: str
    needs_sample_weight: bool = False
    needs_smote: bool = False

def build_models(cfg, smotenc_available: bool):
    specs = [
        ModelSpec(name="Linear SGD + class_weight", estimator=SGDClassifier(loss="log_loss", penalty="l2", alpha=1e-4, class_weight="balanced", random_state=cfg.random_state, max_iter=100, tol=1e-3, n_jobs=-1), kind="linear", needs_sample_weight=False, needs_smote=False),
        ModelSpec(name="Random Forest + class_weight", estimator=RandomForestClassifier(n_estimators=150, max_depth=12, min_samples_leaf=5, class_weight="balanced_subsample", random_state=cfg.random_state, n_jobs=-1), kind="tree", needs_sample_weight=False, needs_smote=False),

        # HGB hyperparameter sweep. NOTE: varying only max_iter (as this used to) is close to a no-op
        # whenever early_stopping=True stops training well short of the cap on both settings -- confirmed
        # on smoke-test data, where the old "iter=500" and "iter=1500" variants scored identically.
        # early_stopping picks its own effective iteration count internally, so the real levers are
        # learning_rate, max_leaf_nodes, and l2_regularization -- swept here instead.
        ModelSpec(name="HistGradientBoosting (Native, lr=0.05, leaves=31)", estimator=HistGradientBoostingClassifier(max_iter=2000, max_leaf_nodes=31, learning_rate=0.05, l2_regularization=1.0, early_stopping=True, validation_fraction=0.1, n_iter_no_change=20, tol=1e-4, random_state=cfg.random_state), kind="hgb_native", needs_sample_weight=True, needs_smote=False),
        ModelSpec(name="HistGradientBoosting (Native, lr=0.1, leaves=63)", estimator=HistGradientBoostingClassifier(max_iter=2000, max_leaf_nodes=63, learning_rate=0.1, l2_regularization=1.0, early_stopping=True, validation_fraction=0.1, n_iter_no_change=20, tol=1e-4, random_state=cfg.random_state), kind="hgb_native", needs_sample_weight=True, needs_smote=False),
        ModelSpec(name="HistGradientBoosting (Native, lr=0.02, leaves=15, l2=3.0)", estimator=HistGradientBoostingClassifier(max_iter=3000, max_leaf_nodes=15, learning_rate=0.02, l2_regularization=3.0, early_stopping=True, validation_fraction=0.1, n_iter_no_change=25, tol=1e-4, random_state=cfg.random_state), kind="hgb_native", needs_sample_weight=True, needs_smote=False),

        # LightGBM hyperparameter sweep (no built-in early stopping here since the shared fit path
        # doesn't plumb an eval_set through -- see fit_with_convergence_check -- so n_estimators is
        # fixed per variant instead of self-tuned).
        ModelSpec(name="LightGBM (Freq Encoded, lr=0.05, leaves=31)", estimator=LGBMClassifier(n_estimators=600, num_leaves=31, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, is_unbalance=True, random_state=cfg.random_state, n_jobs=-1, verbosity=-1), kind="tree", needs_sample_weight=False, needs_smote=False),
        ModelSpec(name="LightGBM (Freq Encoded, lr=0.03, leaves=63, reg)", estimator=LGBMClassifier(n_estimators=1200, num_leaves=63, learning_rate=0.03, subsample=0.7, colsample_bytree=0.7, reg_alpha=0.5, reg_lambda=0.5, is_unbalance=True, random_state=cfg.random_state, n_jobs=-1, verbosity=-1), kind="tree", needs_sample_weight=False, needs_smote=False),
        ModelSpec(name="LightGBM (Freq Encoded, lr=0.1, leaves=15, fast)", estimator=LGBMClassifier(n_estimators=300, num_leaves=15, learning_rate=0.1, subsample=0.9, colsample_bytree=0.9, is_unbalance=True, random_state=cfg.random_state, n_jobs=-1, verbosity=-1), kind="tree", needs_sample_weight=False, needs_smote=False),

        ModelSpec(name="HistGradientBoosting (Frequency Encoded)", estimator=HistGradientBoostingClassifier(max_iter=500, max_depth=8, learning_rate=0.05, l2_regularization=1.0, early_stopping=True, validation_fraction=0.1, n_iter_no_change=20, tol=1e-4, random_state=cfg.random_state), kind="tree", needs_sample_weight=True, needs_smote=False),
    ]
    if smotenc_available and cfg.smotenc_enabled:
        specs.append(ModelSpec(name="Random Forest + SMOTENC", estimator=RandomForestClassifier(n_estimators=150, max_depth=12, min_samples_leaf=5, class_weight=None, random_state=cfg.random_state, n_jobs=-1), kind="smote_tree", needs_sample_weight=False, needs_smote=True))
    return specs
