import json
import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.pipeline import Pipeline
from lightgbm import LGBMClassifier

from .artifacts import FraudInferenceBundle, collect_environment_metadata
from .config import Config
from .data import load_and_merge
from .evaluation import (
    evaluate_frozen_operating_points,
    evaluate_probabilities,
    find_best_f1_threshold,
    print_metrics,
    save_pr_curve,
    select_validation_operating_points,
)
from .explainability import run_shap_explainability
from .logging_setup import setup_logger
from .modeling import train_candidates
from .split import chronological_split
from .utils import ensure_float32_matrix, json_safe, safe_model_filename

def _select_best_model(validation_results: pd.DataFrame, logger):
    eligible = validation_results[
        (validation_results["converged"] == True) & 
        (validation_results["status"] == "completed")
    ].copy()
    if eligible.empty:
        raise RuntimeError("No converged, completed candidate model is available for selection.")
    
    eligible = eligible.sort_values(["pr_auc", "roc_auc", "f1_tuned"], ascending=[False, False, False], kind="stable").reset_index(drop=True)
    best_model_name = eligible.iloc[0]["model"]
    
    logger.info("=" * 80)
    logger.info("MODEL COMPARISON — VALIDATION")
    logger.info(validation_results.round(4).to_string(index=False))
    return best_model_name

def run(cfg: Config = None):
    if cfg is None:
        cfg = Config()
    cfg.report_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger()
    
    df = load_and_merge(cfg, logger)
    train_df, validation_df, test_df = chronological_split(df, cfg, logger)
    train_output = train_candidates(train_df, validation_df, cfg, logger)
    
    best_model_name = _select_best_model(train_output["validation_results"], logger)
    selected = train_output["model_store"][best_model_name]
    
    selected_pipeline = Pipeline([
        ("features", train_output["feature_engineer"]),
        ("preprocessor", selected["preprocessor"]),
        ("model", selected["estimator"])
    ])

    logger.info("=" * 80)
    logger.info("PROBABILITY CALIBRATION")
    # The raw model's predict_proba output isn't necessarily a well-calibrated probability --
    # it's fine for ranking/threshold selection but not for e.g. dollar-cost-weighted decisions
    # downstream. Calibrate on the (still untouched-by-training) validation set. Isotonic needs
    # more data to avoid overfitting the calibration curve itself; fall back to sigmoid (Platt)
    # for small validation sets.
    y_valid_full = validation_df[cfg.target_column].astype(np.int8).to_numpy()
    calibration_method = "isotonic" if len(validation_df) >= 1000 else "sigmoid"
    logger.info(f"Calibrating '{best_model_name}' via {calibration_method} regression on validation set (n={len(validation_df)}).")

    try:
        from sklearn.frozen import FrozenEstimator  # sklearn >= 1.6
        calibrated_pipeline = CalibratedClassifierCV(FrozenEstimator(selected_pipeline), method=calibration_method).fit(validation_df, y_valid_full)
    except ImportError:
        calibrated_pipeline = CalibratedClassifierCV(selected_pipeline, method=calibration_method, cv="prefit").fit(validation_df, y_valid_full)

    calibrated_valid_probs = calibrated_pipeline.predict_proba(validation_df)[:, 1]
    calibrated_f1_threshold, calibrated_tuned_metrics = find_best_f1_threshold(y_valid_full, calibrated_valid_probs)
    logger.info(f"Post-calibration validation F1-optimal threshold: {calibrated_f1_threshold:.4f} (pre-calibration was {selected['validation_f1_threshold']:.4f})")

    logger.info("=" * 80)
    logger.info("TEST EVALUATION")
    logger.info("Model and threshold decisions are now frozen.")
    
    y_test = test_df[cfg.target_column].astype(np.int8).to_numpy()
    if np.unique(y_test).size != 2:
        raise RuntimeError("TEST target does not contain both classes.")

    logger.info("Generating TEST predictions using the calibrated pipeline...")
    test_probs = calibrated_pipeline.predict_proba(test_df)[:, 1]
    
    test_default_metrics = evaluate_probabilities(y_test, test_probs, 0.5)
    test_tuned_metrics = evaluate_probabilities(y_test, test_probs, calibrated_f1_threshold)
    
    selected_validation_operating_points = select_validation_operating_points(
        y_valid_full, calibrated_valid_probs, cfg.recall_targets
    )
    selected_test_operating_points = evaluate_frozen_operating_points(
        y_test, test_probs, selected_validation_operating_points
    )
    
    final_test_predictions = (test_probs >= calibrated_f1_threshold).astype(np.int8)
    
    test_results_df = pd.DataFrame([{
        "model": best_model_name,
        "pr_auc": test_default_metrics["pr_auc"],
        "roc_auc": test_default_metrics["roc_auc"],
        "threshold_from_validation": calibrated_f1_threshold,
        "precision_default": test_default_metrics["precision"],
        "recall_default": test_default_metrics["recall"],
        "f1_default": test_default_metrics["f1"],
        "precision_at_validation_f1": test_tuned_metrics["precision"],
        "recall_at_validation_f1": test_tuned_metrics["recall"],
        "f1_at_validation_f1": test_tuned_metrics["f1"],
    }])

    logger.info("=" * 80)
    logger.info("FINAL TEST PERFORMANCE")
    print_metrics(logger, "@ 0.5", test_default_metrics)
    print_metrics(logger, "@ validation-selected F1 threshold", test_tuned_metrics)
    
    logger.info("Classification report on untouched TEST set:")
    logger.info(classification_report(y_test, final_test_predictions, digits=4, zero_division=0))
    
    confusion = confusion_matrix(y_test, final_test_predictions)
    logger.info("Confusion matrix:")
    logger.info(confusion)

    logger.info("=" * 80)
    logger.info("EXPLAINABILITY (SHAP)")
    try:
        feature_names = selected["preprocessor"].get_feature_names_out()
    except Exception as exc:
        logger.info(f"Could not retrieve transformed feature names: {exc}")
        feature_names = np.array([f"feature_{i}" for i in range(100)], dtype=object)

    with open(cfg.report_dir / "feature_names.json", "w", encoding="utf-8") as f:
        json.dump(list(map(str, feature_names)), f, indent=2)

    if isinstance(selected["estimator"], (RandomForestClassifier, HistGradientBoostingClassifier, LGBMClassifier)):
        X_test_eng = train_output["feature_engineer"].transform(test_df)
        X_test_selected = selected["preprocessor"].transform(X_test_eng)
        X_test_selected = ensure_float32_matrix(X_test_selected, dense=True)
        run_shap_explainability(selected["estimator"], X_test_selected, feature_names, cfg, logger)
    else:
        # e.g. SGDClassifier -- SHAP's TreeExplainer path isn't applicable here.
        logger.info(f"SHAP tree explainer not supported for {type(selected['estimator']).__name__}; skipped.")

    train_output["validation_results"].to_csv(cfg.report_dir / "validation_results.csv", index=False)
    test_results_df.to_csv(cfg.report_dir / "test_results.csv", index=False)
    selected_validation_operating_points.to_csv(cfg.report_dir / "selected_operating_points_validation.csv", index=False)
    selected_test_operating_points.to_csv(cfg.report_dir / "selected_operating_points_test.csv", index=False)
    pd.DataFrame(confusion, index=["actual_0", "actual_1"], columns=["predicted_0", "predicted_1"]).to_csv(cfg.report_dir / "confusion_matrix.csv")

    model_path = cfg.report_dir / "selected_model.joblib"
    preprocessor_path = cfg.report_dir / "selected_preprocessor.joblib"
    pipeline_path = cfg.report_dir / "selected_pipeline_raw.joblib"
    calibrated_pipeline_path = cfg.report_dir / "selected_pipeline_calibrated.joblib"
    inference_bundle_path = cfg.report_dir / "selected_inference_bundle.joblib"
    threshold_path = cfg.report_dir / "selected_threshold.json"

    joblib.dump(selected["estimator"], model_path, compress=3)
    joblib.dump(selected["preprocessor"], preprocessor_path, compress=3)
    joblib.dump(selected_pipeline, pipeline_path, compress=3)  # uncalibrated, kept for transparency/debugging
    joblib.dump(calibrated_pipeline, calibrated_pipeline_path, compress=3)  # this is the deployable one

    inference_bundle = FraudInferenceBundle(
        pipeline=calibrated_pipeline,
        threshold=calibrated_f1_threshold,
        model_name=best_model_name,
        required_input_columns=train_output["feature_engineer"].required_input_columns_,
    )
    joblib.dump(inference_bundle, inference_bundle_path, compress=3)

    with open(threshold_path, "w", encoding="utf-8") as f:
        json.dump({
            "threshold": float(calibrated_f1_threshold),
            "selection_metric": "validation F1 grid search (post-calibration)",
            "calibration_method": calibration_method,
            "model": best_model_name,
            "pipeline_version": cfg.pipeline_version,
        }, f, indent=2)

    with open(cfg.report_dir / "raw_feature_schema.json", "w", encoding="utf-8") as f:
        json.dump({
            "required_raw_input_columns": train_output["feature_engineer"].required_input_columns_,
            "numeric_columns": train_output["numeric_columns"],
            "categorical_columns": train_output["categorical_columns"],
            "smotenc_categorical_columns": train_output["smotenc_categorical_columns"],
            "high_cardinality_categorical_columns": train_output["high_cardinality_categorical_columns"],
            "card_aggregate_input_columns": list(cfg.card_aggregate_columns),
        }, f, indent=2)

    save_pr_curve(y_test, test_probs, f"Final Precision-Recall Curve — {best_model_name}", cfg.report_dir / "precision_recall_curve_final.png")

    test_predictions_df = pd.DataFrame({
        cfg.transaction_id_column: test_df[cfg.transaction_id_column].to_numpy(copy=True),
        cfg.transaction_time_column: test_df[cfg.transaction_time_column].to_numpy(copy=True),
        "actual_isFraud": y_test,
        "fraud_probability": test_probs,
        "prediction_at_validation_f1": final_test_predictions,
    })
    test_predictions_df.to_csv(cfg.report_dir / "test_predictions.csv", index=False)

    metadata = {
        "pipeline_version": cfg.pipeline_version,
        "random_state": cfg.random_state,
        "selected_model": best_model_name,
        "selected_model_converged": bool(selected["converged"]),
        "selected_f1_threshold": float(calibrated_f1_threshold),
        "calibration_method": calibration_method,
        "test_pr_auc": float(test_default_metrics["pr_auc"]),
        "test_roc_auc": float(test_default_metrics["roc_auc"]),
        "test_f1_tuned": float(test_tuned_metrics["f1"]),
        "environment": collect_environment_metadata(cfg),
    }
    with open(cfg.report_dir / "run_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, default=json_safe)

    logger.info(f"Saved raw (uncalibrated) pipeline to: {pipeline_path.resolve()}")
    logger.info(f"Saved calibrated (deployable) pipeline to: {calibrated_pipeline_path.resolve()}")
    logger.info(f"Saved bundle to: {inference_bundle_path.resolve()}")
    logger.info("Pipeline completed successfully.")
    
    return {
        "validation_results": train_output["validation_results"],
        "test_results": test_results_df,
        "selected_model": best_model_name,
        "pipeline_path": pipeline_path,
        "calibrated_pipeline_path": calibrated_pipeline_path,
        "inference_bundle_path": inference_bundle_path,
    }
