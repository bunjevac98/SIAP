import os
from pathlib import Path
import pandas as pd
import numpy as np


def process_all(path_csv: str, window: int = 20, lambda_: float = 0.94, start_date: str | None = "2021-01-01", jump_z: float = 2.5):
    p = Path(path_csv)
    df = pd.read_csv(p)

    # Basic info
    print("Original rows, cols:", df.shape)

    # Detect column names (case-insensitive) for expected fields
    def _norm(col: str) -> str:
        # trim, remove BOM, collapse internal whitespace, lowercase
        return " ".join(col.strip().lstrip("\ufeff").split()).lower()

    cols_norm = {_norm(c): c for c in df.columns}

    def find_col(candidates):
        # exact match first
        for cand in candidates:
            cand_n = _norm(cand)
            if cand_n in cols_norm:
                return cols_norm[cand_n]
        # fallback: allow columns like "Volume 1993-03-19"
        for cand in candidates:
            cand_n = _norm(cand)
            for col_n, col in cols_norm.items():
                if col_n.startswith(cand_n):
                    return col
        return None

    ticker_col = find_col(["Name", "name", "ticker", "symbol"])
    date_col = find_col(["date", "Date", "datetime"])
    open_col = find_col(["open", "Open"])
    high_col = find_col(["high", "High"])
    low_col = find_col(["low", "Low"])
    close_col = find_col(["close", "Close", "adjclose", "adj_close"]) or find_col(["close"]) 
    vol_col = find_col(["volume", "Volume", "vol"])

    if ticker_col is None or date_col is None or open_col is None or high_col is None or low_col is None or close_col is None:
        raise ValueError(f"Could not find required columns in CSV. Found: {list(df.columns)[:20]}")

    # Normalize column names to expected ones
    df = df.rename(columns={
        ticker_col: "Name",
        date_col: "date",
        open_col: "open",
        high_col: "high",
        low_col: "low",
        close_col: "close",
    })
    if vol_col is not None:
        df = df.rename(columns={vol_col: "volume"})

    print("Detected columns mapping -> Name,date,open,high,low,close,volume (if present)")
    print("Columns in file:", df.columns.tolist()[:12])

    # Parse dates and sort
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["Name", "date"]).reset_index(drop=True)

    # Filter to only use data from a start date (if provided)
    if start_date is not None:
        start_dt = pd.to_datetime(start_date)
        before_date = len(df)
        df = df[df["date"] >= start_dt].reset_index(drop=True)
        print(f"Filtered to >= {start_dt.date()}: dropped {before_date - len(df)} rows, remaining {len(df)}")

    # Drop rows with missing open/high/low as requested
    before = len(df)
    df = df.dropna(subset=["open", "high", "low"]).reset_index(drop=True)
    print(f"Dropped {before - len(df)} rows with missing open/high/low")

    # Compute log returns per ticker
    df["log_return"] = df.groupby("Name")["close"].transform(lambda x: np.log(x / x.shift(1)))

    # Rolling historical volatility (past window days)
    df["vol_20"] = df.groupby("Name")["log_return"].transform(lambda x: x.rolling(window=window, min_periods=window).std())
    df["vol_5"] = df.groupby("Name")["log_return"].transform(lambda x: x.rolling(window=5, min_periods=5).std())
    df["vol_60"] = df.groupby("Name")["log_return"].transform(lambda x: x.rolling(window=60, min_periods=60).std())

    # Forward/realized volatility for next `window` days (target variant B)
    def forward_realized(s: pd.Series, w: int):
        n = len(s)
        target = np.full(n, np.nan)
        arr = s.values
        for i in range(n - w):
            window_vals = arr[i+1:i+1+w]
            if np.isnan(window_vals).any():
                target[i] = np.nan
            else:
                target[i] = np.std(window_vals, ddof=0)
        return pd.Series(target, index=s.index)

    df["target_vol_20"] = df.groupby("Name")["log_return"].transform(lambda s: forward_realized(s, window))

    # EWMA variance & vol (variance on squared returns)
    df["ewma_var"] = df.groupby("Name")["log_return"].transform(lambda x: (x**2).ewm(alpha=(1 - lambda_), adjust=False).mean())
    df["ewma_vol"] = np.sqrt(df["ewma_var"])

    # Jump flag (large move relative to recent volatility)
    mask_jump = df["log_return"].notna() & df["vol_20"].notna()
    df["jump_flag"] = np.where(
        mask_jump & (df["log_return"].abs() > jump_z * df["vol_20"]),
        1,
        0
    ).astype(float)
    df.loc[~mask_jump, "jump_flag"] = np.nan

    # Baselines
    df["baseline_naive"] = df["vol_20"]  # today's rolling vol as prediction
    df["baseline_ewma"] = df["ewma_vol"]

    # Feature engineering (compact set)
    if "volume" not in df.columns:
        df["volume"] = np.nan
        print("Warning: 'volume' column not found in CSV — creating as NaN")
    # use fillna(0) so log1p works when volume is missing; keep original NaNs if you prefer
    df["log_volume"] = np.log1p(df["volume"].fillna(0))
    df["range_rel"] = (df["high"] - df["low"]) / df["close"]

    # Lagged returns and vol (1..5)
    max_lag = 5
    for lag in range(1, max_lag + 1):
        df[f"ret_lag_{lag}"] = df.groupby("Name")["log_return"].shift(lag)
        df[f"vol_lag_{lag}"] = df.groupby("Name")["vol_20"].shift(lag)

    # Rolling mean/std of returns (as features)
    df["ret_roll_mean_20"] = df.groupby("Name")["log_return"].transform(lambda x: x.rolling(window=window, min_periods=window).mean())
    df["ret_roll_std_20"] = df["vol_20"]

    # Per-ticker chronological split 70/15/15
    splits = []
    for name, g in df.groupby("Name"):
        n = len(g)
        if n == 0:
            continue
        train_end = int(0.7 * n)
        val_end = int(0.85 * n)
        idx = g.index
        s = pd.Series(index=idx, dtype=object)
        s.loc[idx[:train_end]] = "train"
        s.loc[idx[train_end:val_end]] = "val"
        s.loc[idx[val_end:]] = "test"
        splits.append(s)
    split_series = pd.concat(splits).sort_index()
    df["split"] = split_series

    # Keep only useful columns for modeling
    cols_keep = [
        "date", "Name", "open", "high", "low", "close", "volume",
        "log_return", "vol_20", "vol_5", "vol_60", "target_vol_20", "ewma_vol", "baseline_naive", "baseline_ewma",
        "jump_flag", "log_volume", "range_rel", "ret_roll_mean_20", "ret_roll_std_20", "split"
    ]
    # add lag cols
    for lag in range(1, max_lag + 1):
        cols_keep.append(f"ret_lag_{lag}")
        cols_keep.append(f"vol_lag_{lag}")

    out = df[cols_keep].copy()

    # Save processed features
    out_path = p.parent / "processed_features.csv"
    out.to_csv(out_path, index=False)
    print("Saved processed features to:", out_path)

    # Small summary
    print("Processed rows, cols:", out.shape)
    print("Missing in target:", out["target_vol_20"].isna().sum())

    return out


if __name__ == "__main__":
    base = Path(__file__).resolve().parent
    csv_path = base / "sp500_data.csv"
    processed = process_all(csv_path, start_date="2020-01-01")

    # Quick sample view
    print(processed.groupby("Name").size().describe())
