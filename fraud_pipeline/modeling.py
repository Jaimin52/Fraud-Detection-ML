import warnings
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.utils.class_weight import compute_sample_weight
from .evaluation import evaluate_probabilities, find_best_f1_threshold, save_pr_curve
from .features import FeatureEngineer, get_feature_columns
from .models import build_models
from .preprocessing import (
    choose_smotenc_categorical_columns, make_linear_preprocessor, make_smote_tree_preprocessor, 
    make_tree_preprocessor, make_hgb_native_preprocessor
)
from .utils import ensure_float32_matrix, safe_model_filename

try:
    from imblearn.over_sampling import SMOTENC
    SMOTENC_AVAILABLE = True
except ImportError:
    SMOTENC = None
    SMOTENC_AVAILABLE = False

def fit_with_convergence_check(estimator, X, y, sample_weight=None):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", category=ConvergenceWarning)
        if sample_weight is not None: estimator.fit(X, y, sample_weight=sample_weight)
        else: estimator.fit(X, y)
        convergence_warnings = [str(w.message) for w in caught if issubclass(w.category, ConvergenceWarning)]
    return len(convergence_warnings) == 0, convergence_warnings

def estimate_smotenc_new_samples(y, sampling_strategy: float):
    y_arr = np.asarray(y)
    n_majority = int(np.sum(y_arr == 0))
    n_minority = int(np.sum(y_arr == 1))
    target_minority = int(np.ceil(n_majority * sampling_strategy))
    return max(0, target_minority - n_minority), n_majority, n_minority, target_minority

def estimate_smotenc_working_memory_gb(n_new_samples, n_neighbors, encoded_dimensions):
    return (n_new_samples * n_neighbors * encoded_dimensions * 8) / (1024**3)

def train_candidates(train_df, valid_df, cfg, logger):
    feature_engineer = FeatureEngineer(
        transaction_time_column=cfg.transaction_time_column, amount_column=cfg.amount_column,
        card_id_column=cfg.card_id_column, drop_columns=cfg.drop_columns
    )
    X_train_eng = feature_engineer.fit_transform(train_df)
    X_valid_eng = feature_engineer.transform(valid_df)
    
    y_train = train_df[cfg.target_column].astype(np.int8).to_numpy()
    y_valid = valid_df[cfg.target_column].astype(np.int8).to_numpy()
    
    if np.unique(y_train).size != 2 or np.unique(y_valid).size != 2:
        raise RuntimeError("Train and validation must each contain both target classes.")

    numeric_columns, categorical_columns = get_feature_columns(X_train_eng, cfg.categorical_numeric_columns, cfg.transaction_time_column, exclude_columns=cfg.entity_only_columns)
    include_card_aggregate = all(c in X_train_eng.columns for c in cfg.card_aggregate_columns)
    low_card, high_card, smote_stats, smote_total = choose_smotenc_categorical_columns(X_train_eng, categorical_columns, cfg)

    # HistGradientBoostingClassifier's native categorical support hard-errors above 255 categories
    # (e.g. card1 with thousands of distinct values), so split categorical_columns by cardinality
    # just for that preprocessor -- anything too wide gets frequency-encoded instead.
    HGB_NATIVE_MAX_CATEGORIES = 200  # safety margin under sklearn's hard cap of 255
    hgb_native_categorical, hgb_high_card_categorical = [], []
    for c in categorical_columns:
        (hgb_native_categorical if X_train_eng[c].nunique(dropna=True) <= HGB_NATIVE_MAX_CATEGORIES else hgb_high_card_categorical).append(c)

    entity_columns = tuple(
        c for c in cfg.entity_columns
        if c in X_train_eng.columns and cfg.amount_column in X_train_eng.columns and cfg.transaction_time_column in X_train_eng.columns
    )

    logger.info("=" * 80)
    logger.info("FEATURE INFORMATION")
    logger.info(f"Numeric: {len(numeric_columns)} | Categorical: {len(categorical_columns)} | Card Agg: {include_card_aggregate} | Entity history: {entity_columns}")
    if hgb_high_card_categorical:
        logger.info(f"HGB-native cardinality cap routed to frequency encoding instead: {hgb_high_card_categorical}")
    logger.info("=" * 80)

    specs = build_models(cfg, SMOTENC_AVAILABLE)
    validation_results = []
    model_store = {}

    for spec in specs:
        logger.info(f"Training: {spec.name}")
        try:
            if spec.kind == "linear":
                preprocessor = make_linear_preprocessor(numeric_columns, categorical_columns, include_card_aggregate, cfg.card_aggregate_columns, cfg.card_aggregate_shrinkage_k, entity_columns, cfg.amount_column, cfg.transaction_time_column)
            elif spec.kind == "tree":
                preprocessor = make_tree_preprocessor(numeric_columns, categorical_columns, include_card_aggregate, cfg.card_aggregate_columns, cfg.card_aggregate_shrinkage_k, entity_columns, cfg.amount_column, cfg.transaction_time_column)
            elif spec.kind == "hgb_native":
                preprocessor = make_hgb_native_preprocessor(numeric_columns, hgb_native_categorical, hgb_high_card_categorical, include_card_aggregate, cfg.card_aggregate_columns, cfg.card_aggregate_shrinkage_k, entity_columns, cfg.amount_column, cfg.transaction_time_column)
            elif spec.kind == "smote_tree":
                preprocessor = make_smote_tree_preprocessor(numeric_columns, low_card, high_card, include_card_aggregate, cfg.card_aggregate_columns, cfg.card_aggregate_shrinkage_k, entity_columns, cfg.amount_column, cfg.transaction_time_column)
            else:
                raise ValueError(f"Unknown kind: {spec.kind}")

            X_tr = preprocessor.fit_transform(X_train_eng, y_train)
            X_val = preprocessor.transform(X_valid_eng)
            dense_required = spec.kind in {"tree", "smote_tree", "hgb_native"} or spec.needs_smote
            X_val = ensure_float32_matrix(X_val, dense=dense_required)
            y_tr = y_train

            if spec.needs_smote:
                if not SMOTENC_AVAILABLE or len(low_card) == 0: continue
                X_tr_dense = ensure_float32_matrix(X_tr, dense=True)
                n_new, n_maj, n_min, target_min = estimate_smotenc_new_samples(y_train, cfg.smotenc_sampling_strategy)
                est_gb = estimate_smotenc_working_memory_gb(n_new, cfg.smotenc_k_neighbors, X_tr_dense.shape[1] + smote_total)
                logger.info(f"SMOTENC heuristic memory estimate: {est_gb:.2f} GiB")
                if est_gb > cfg.smotenc_max_estimated_working_memory_gb: continue
                
                cat_indices = list(range(len(numeric_columns), len(numeric_columns) + len(low_card)))
                smotenc = SMOTENC(categorical_features=cat_indices, sampling_strategy=cfg.smotenc_sampling_strategy, random_state=cfg.random_state, k_neighbors=cfg.smotenc_k_neighbors)
                X_tr, y_tr = smotenc.fit_resample(X_tr_dense, y_train)
                X_tr = ensure_float32_matrix(X_tr, dense=True)
                y_tr = np.asarray(y_tr, dtype=np.int8)
            else:
                X_tr = ensure_float32_matrix(X_tr, dense=dense_required)

            if spec.kind == "hgb_native":
                spec.estimator.set_params(categorical_features=preprocessor.categorical_mask_)

            if spec.needs_sample_weight:
                sw = compute_sample_weight(class_weight="balanced", y=y_tr)
                converged, msgs = fit_with_convergence_check(spec.estimator, X_tr, y_tr, sample_weight=sw)
            else:
                converged, msgs = fit_with_convergence_check(spec.estimator, X_tr, y_tr)

            val_probs = spec.estimator.predict_proba(X_val)[:, 1]
            val_metrics = evaluate_probabilities(y_valid, val_probs, 0.5)
            f1_thresh, tuned_metrics = find_best_f1_threshold(y_valid, val_probs)

            validation_results.append({
                "model": spec.name, "status": "completed", "pr_auc": val_metrics["pr_auc"], "roc_auc": val_metrics["roc_auc"],
                "precision_default": val_metrics["precision"], "recall_default": val_metrics["recall"], "f1_default": val_metrics["f1"],
                "f1_threshold": f1_thresh, "precision_tuned": tuned_metrics["precision"], "recall_tuned": tuned_metrics["recall"],
                "f1_tuned": tuned_metrics["f1"], "converged": converged
            })
            model_store[spec.name] = {"estimator": spec.estimator, "preprocessor": preprocessor, "kind": spec.kind, "validation_f1_threshold": f1_thresh, "validation_probabilities": val_probs, "converged": converged}

        except Exception as exc:
            logger.exception(f"Candidate failed: {spec.name}")
            validation_results.append({
                "model": spec.name, "status": "failed", "pr_auc": np.nan, "roc_auc": np.nan,
                "precision_default": np.nan, "recall_default": np.nan, "f1_default": np.nan,
                "f1_threshold": np.nan, "precision_tuned": np.nan, "recall_tuned": np.nan,
                "f1_tuned": np.nan, "converged": False
            })
            continue

    validation_results_df = pd.DataFrame(validation_results).sort_values(["pr_auc", "roc_auc", "f1_tuned"], ascending=[False, False, False], kind="stable").reset_index(drop=True)
    if validation_results_df.empty: raise RuntimeError("No candidate model completed successfully.")
    
    return {
        "feature_engineer": feature_engineer, "numeric_columns": numeric_columns, "categorical_columns": categorical_columns,
        "smotenc_categorical_columns": low_card, "high_cardinality_categorical_columns": high_card,
        "smote_candidate_stats": smote_stats, "smote_total_categories": smote_total,
        "validation_results": validation_results_df, "model_store": model_store, "y_valid": y_valid
    }
