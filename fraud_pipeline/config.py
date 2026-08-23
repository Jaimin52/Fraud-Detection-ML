from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

@dataclass(frozen=True)
class Config:
    random_state: int = 42
    data_dir: Path = Path("data")
    report_dir: Path = Path("reports")
    train_frac: float = 0.60
    valid_frac: float = 0.20
    target_column: str = "isFraud"
    transaction_id_column: str = "TransactionID"
    transaction_time_column: str = "TransactionDT"
    amount_column: str = "TransactionAmt"
    card_id_column: str = "card1"
    categorical_numeric_columns: Tuple[str, ...] = ("card1",)
    # NOTE: "uid" (see features.py) is a composite card1+card2+addr1 pseudo-identity -- a
    # well-known signal boost on the FULL 590k-row IEEE-CIS dataset. Tested on this 60k-row
    # subset and found nearly unique per row (31,879 distinct values across 36,000 training
    # rows), so it captures ~zero repeat-customer history here and just adds encoder runtime
    # for nothing. Left out of entity_columns by default; worth re-enabling if/when training
    # on the full dataset, where repeat rates are much higher.
    entity_columns: Tuple[str, ...] = ("card1", "DeviceInfo", "P_emaildomain")
    entity_only_columns: Tuple[str, ...] = ("uid",)  # engineered columns that should feed entity encoders only, never the raw categorical/onehot path
    smotenc_enabled: bool = True
    smotenc_max_unique_categories: int = 20
    smotenc_max_total_categories: int = 250
    smotenc_sampling_strategy: float = 0.15
    smotenc_k_neighbors: int = 3
    smotenc_max_estimated_working_memory_gb: float = 3.0
    shap_sample_size: int = 2000
    recall_targets: Tuple[float, ...] = (0.50, 0.70, 0.80, 0.90)
    card_aggregate_shrinkage_k: float = 10.0
    pipeline_version: str = "6.0.0"

    @property
    def test_frac(self) -> float: return 1.0 - self.train_frac - self.valid_frac
    @property
    def drop_columns(self) -> Tuple[str, ...]: return (self.target_column, self.transaction_id_column)
    @property
    def card_aggregate_columns(self) -> Tuple[str, ...]: return (self.card_id_column, self.amount_column, self.transaction_time_column)
