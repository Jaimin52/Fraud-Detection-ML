import numpy as np, pandas as pd
def _choose_timestamp_split_positions(ordered, cfg):
    times = ordered[cfg.transaction_time_column].to_numpy()
    uniq, counts = np.unique(times, return_counts=True)
    if len(uniq) < 3: raise RuntimeError("Need >= 3 unique times")
    cum = np.cumsum(counts)
    n = len(ordered)
    t_train, t_val_end = n * cfg.train_frac, n * (cfg.train_frac + cfg.valid_frac)
    cands = cum[:-1]
    p_train = int(cands[np.argmin(np.abs(cands - t_train))])
    later = cands[cands > p_train]
    if len(later) == 0: raise RuntimeError("No 2nd boundary")
    p_val_end = int(later[np.argmin(np.abs(later - t_val_end))])
    return p_train, p_val_end

def chronological_split(df, cfg, logger):
    ordered = df.sort_values([cfg.transaction_time_column, cfg.transaction_id_column]).reset_index(drop=True)
    p_train, p_val_end = _choose_timestamp_split_positions(ordered, cfg)
    tr, va, te = ordered.iloc[:p_train].copy(), ordered.iloc[p_train:p_val_end].copy(), ordered.iloc[p_val_end:].copy()
    if tr[cfg.transaction_time_column].max() >= va[cfg.transaction_time_column].min(): raise RuntimeError("Train/Val overlap")
    if va[cfg.transaction_time_column].max() >= te[cfg.transaction_time_column].min(): raise RuntimeError("Val/Test overlap")
    logger.info(f"Split: Train={len(tr):,} Val={len(va):,} Test={len(te):,}")
    return tr, va, te
