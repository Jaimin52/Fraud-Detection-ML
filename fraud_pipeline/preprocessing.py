import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from .encoders import CardAggregateEncoder, FrequencyEncoder
from .causal_entities import CausalEntityEncoder

def _append_entity_transformers(transformers, entity_columns, amount_column, time_column, shrinkage_k, scale=False):
    # entity_columns: raw columns (e.g. DeviceInfo, P_emaildomain, card1) to build leak-free
    # causal history features for (txn count, shrinkage-mean amount, amount deviation, time-since-prev).
    for entity_col in entity_columns:
        encoder = CausalEntityEncoder(entity_column=entity_col, shrinkage_k=shrinkage_k)
        step = Pipeline([("causal", encoder), ("scaler", StandardScaler())]) if scale else encoder
        transformers.append((f"entity_{entity_col}", step, [entity_col, amount_column, time_column]))

def _make_onehot_encoder():
    try: return OneHotEncoder(handle_unknown="ignore", min_frequency=2, sparse_output=True)
    except TypeError:
        try: return OneHotEncoder(handle_unknown="ignore", min_frequency=2, sparse=True)
        except TypeError: return OneHotEncoder(handle_unknown="ignore", sparse=True)

def _make_ordinal_encoder():
    return OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1, dtype="float32")

def make_linear_preprocessor(numeric_columns, categorical_columns, include_card_aggregate, card_aggregate_columns, shrinkage_k, entity_columns=(), amount_column=None, time_column=None):
    numeric_pipeline = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    categorical_pipeline = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", _make_onehot_encoder())])
    transformers = []
    if numeric_columns: transformers.append(("numeric", numeric_pipeline, list(numeric_columns)))
    if categorical_columns: transformers.append(("categorical", categorical_pipeline, list(categorical_columns)))
    if include_card_aggregate: transformers.append(("card_aggregate", CardAggregateEncoder(shrinkage_k=shrinkage_k), list(card_aggregate_columns)))
    _append_entity_transformers(transformers, entity_columns, amount_column, time_column, shrinkage_k, scale=True)
    return ColumnTransformer(transformers=transformers, remainder="drop")

def make_tree_preprocessor(numeric_columns, categorical_columns, include_card_aggregate, card_aggregate_columns, shrinkage_k, entity_columns=(), amount_column=None, time_column=None):
    numeric_pipeline = Pipeline([("imputer", SimpleImputer(strategy="median"))])
    transformers = []
    if numeric_columns: transformers.append(("numeric", numeric_pipeline, list(numeric_columns)))
    if categorical_columns: transformers.append(("categorical", FrequencyEncoder(), list(categorical_columns)))
    if include_card_aggregate: transformers.append(("card_aggregate", CardAggregateEncoder(shrinkage_k=shrinkage_k), list(card_aggregate_columns)))
    _append_entity_transformers(transformers, entity_columns, amount_column, time_column, shrinkage_k, scale=False)
    return ColumnTransformer(transformers=transformers, remainder="drop", sparse_threshold=0)

def make_hgb_native_preprocessor(numeric_columns, native_categorical_columns, high_cardinality_categorical_columns, include_card_aggregate, card_aggregate_columns, shrinkage_k, entity_columns=(), amount_column=None, time_column=None):
    # FIX: Remove SimpleImputer for numeric columns! 
    # HistGradientBoosting natively handles NaNs and learns the best split direction for them.
    # Imputing with median destroys the highly predictive "missing" signal in fraud data.
    # We use "passthrough" to send raw numeric data (with NaNs intact) directly to the model.
    numeric_pipeline = "passthrough" 
    
    # Keep imputer for categoricals because OrdinalEncoder requires non-null values.
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")), 
        ("ordinal", _make_ordinal_encoder())
    ])
    
    transformers = []
    masks = []
    
    if numeric_columns:
        # Changed from the imputer pipeline to "passthrough"
        transformers.append(("numeric", numeric_pipeline, list(numeric_columns)))
        masks.extend([False] * len(numeric_columns))
        
    if native_categorical_columns:
        # These stay within HGB's native-categorical cardinality cap (<=255) so they get real
        # per-category split handling instead of an artificial ordinal number line.
        transformers.append(("categorical", categorical_pipeline, list(native_categorical_columns)))
        masks.extend([True] * len(native_categorical_columns))

    if high_cardinality_categorical_columns:
        # HistGradientBoostingClassifier hard-errors above 255 native categories (e.g. card1 with
        # ~15k distinct values). Route these through frequency encoding instead -- numeric, so no
        # cardinality limit applies, and it's the same treatment the "Frequency Encoded" HGB variant
        # already uses successfully for this project's high-cardinality columns.
        transformers.append(("high_card_categorical", FrequencyEncoder(), list(high_cardinality_categorical_columns)))
        masks.extend([False] * len(high_cardinality_categorical_columns))

    if include_card_aggregate:
        transformers.append(("card_aggregate", CardAggregateEncoder(shrinkage_k=shrinkage_k), list(card_aggregate_columns)))
        masks.extend([False] * 3)

    if entity_columns:
        _append_entity_transformers(transformers, entity_columns, amount_column, time_column, shrinkage_k, scale=False)
        masks.extend([False] * (4 * len(entity_columns)))  # CausalEntityEncoder emits 4 numeric features per entity column

    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop", sparse_threshold=0)
    preprocessor.categorical_mask_ = np.array(masks, dtype=bool)
    return preprocessor

def make_smote_tree_preprocessor(numeric_columns, low_cardinality_categorical_columns, high_cardinality_categorical_columns, include_card_aggregate, card_aggregate_columns, shrinkage_k, entity_columns=(), amount_column=None, time_column=None):
    numeric_pipeline = Pipeline([("imputer", SimpleImputer(strategy="median"))])
    low_card_pipeline = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("ordinal", _make_ordinal_encoder())])
    transformers = []
    if numeric_columns: transformers.append(("numeric", numeric_pipeline, list(numeric_columns)))
    if low_cardinality_categorical_columns: transformers.append(("low_card_categorical", low_card_pipeline, list(low_cardinality_categorical_columns)))
    if high_cardinality_categorical_columns: transformers.append(("high_card_categorical", FrequencyEncoder(), list(high_cardinality_categorical_columns)))
    if include_card_aggregate: transformers.append(("card_aggregate", CardAggregateEncoder(shrinkage_k=shrinkage_k), list(card_aggregate_columns)))
    _append_entity_transformers(transformers, entity_columns, amount_column, time_column, shrinkage_k, scale=False)
    return ColumnTransformer(transformers=transformers, remainder="drop", sparse_threshold=0)

def choose_smotenc_categorical_columns(X_train, categorical_columns, cfg):
    stats = []
    for column in categorical_columns:
        unique_count = int(X_train[column].nunique(dropna=True))
        if unique_count <= cfg.smotenc_max_unique_categories: stats.append((column, unique_count))
    stats.sort(key=lambda item: (item[1], item[0]))
    selected = []
    total_categories = 0
    for column, unique_count in stats:
        if total_categories + unique_count > cfg.smotenc_max_total_categories: continue
        selected.append(column)
        total_categories += unique_count
    high_cardinality = [column for column in categorical_columns if column not in selected]
    return selected, high_cardinality, stats, total_categories
