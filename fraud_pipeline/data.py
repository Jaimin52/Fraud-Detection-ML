import pandas as pd
from .utils import downcast_dataframe
def load_and_merge(cfg, logger):
    t_path, i_path = cfg.data_dir / "train_transaction.csv", cfg.data_dir / "train_identity.csv"
    if not t_path.exists(): raise FileNotFoundError(t_path)
    if not i_path.exists(): raise FileNotFoundError(i_path)
    logger.info("LOADING DATA")
    t = downcast_dataframe(pd.read_csv(t_path))
    i = downcast_dataframe(pd.read_csv(i_path))
    req = {cfg.transaction_id_column, cfg.target_column, cfg.transaction_time_column}
    miss = req - set(t.columns)
    if miss: raise ValueError(f"Missing: {miss}")
    if t[cfg.transaction_id_column].duplicated().any(): raise ValueError("Dup IDs in trans")
    if i[cfg.transaction_id_column].duplicated().any(): raise ValueError("Dup IDs in id")
    df = t.merge(i, on=cfg.transaction_id_column, how="left", validate="one_to_one", suffixes=("", "_id"))
    if len(df) != len(t): raise RuntimeError("Merge changed row count")
    logger.info(f"Merged: {len(df):,} rows")
    return df
