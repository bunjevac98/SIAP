import os
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
import joblib


OUT_DIR = Path("outputs")
MODELS_DIR = Path("models")
OUT_DIR.mkdir(exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)


def load_data(path="processed_features.csv"):
    p = Path(path)
    df = pd.read_csv(p)
    return df


def split_data(df):
    df = df.copy()
    # drop rows with NaN target
    df = df.dropna(subset=["target_vol_20"]).reset_index(drop=True)
    train = df[df["split"] == "train"].reset_index(drop=True)
    val = df[df["split"] == "val"].reset_index(drop=True)
    test = df[df["split"] == "test"].reset_index(drop=True)
    return train, val, test


def eda(df):
    # Target distribution
    df["target_vol_20"].hist(bins=100)
    plt.title("Target volatility distribution (20d realized)")
    plt.savefig(OUT_DIR / "target_dist.png")
    plt.close()

    # Per-ticker vol mean
    pv = df.groupby("Name")["target_vol_20"].mean().sort_values(ascending=False).head(20)
    pv.plot(kind="bar", figsize=(10,4))
    plt.title("Top 20 tickers by mean target volatility")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "top20_by_vol.png")
    plt.close()

    # vol_5 vs vol_60 distribution
    if "vol_5" in df.columns and "vol_60" in df.columns:
        dv = df[["vol_5", "vol_60"]].dropna()
        if not dv.empty:
            plt.figure(figsize=(8, 4))
            plt.hist(dv["vol_5"], bins=100, alpha=0.6, label="vol_5")
            plt.hist(dv["vol_60"], bins=100, alpha=0.6, label="vol_60")
            plt.title("vol_5 vs vol_60 distribution")
            plt.legend()
            plt.tight_layout()
            plt.savefig(OUT_DIR / "vol_5_vs_vol_60.png")
            plt.close()

    # Correlations
    corr = df.select_dtypes(include=[np.number]).corr()["target_vol_20"].sort_values(ascending=False)
    corr.to_csv(OUT_DIR / "feature_target_correlation.csv")


def eval_baselines(test):
    y_true = test["target_vol_20"].values
    results = {}
    for b in ["baseline_naive", "baseline_ewma"]:
        if b in test.columns:
            y_pred = test[b].values
            mask = ~np.isnan(y_true) & ~np.isnan(y_pred)
            mae = mean_absolute_error(y_true[mask], y_pred[mask])
            rmse = np.sqrt(mean_squared_error(y_true[mask], y_pred[mask]))
            mse = mean_squared_error(y_true[mask], y_pred[mask])
            results[b] = {"MAE": mae, "RMSE": rmse, "MSE": mse}
    pd.DataFrame(results).T.to_csv(OUT_DIR / "baseline_metrics.csv")
    return results


def prepare_features(train, val, test):
    def lag_num(col):
        try:
            return int(col.split("_")[-1])
        except Exception:
            return 10**9

    # deterministically order features: ret_lag 1..k, vol_lag 1..k, then others
    ret_lag_cols = sorted([c for c in train.columns if c.startswith("ret_lag_")], key=lag_num)
    vol_lag_cols = sorted([c for c in train.columns if c.startswith("vol_lag_")], key=lag_num)
    other_cols = [c for c in ["log_volume", "range_rel", "ret_roll_mean_20", "ret_roll_std_20", "vol_5", "vol_60"] if c in train.columns]
    feature_cols = ret_lag_cols + vol_lag_cols + other_cols

    # drop rows with missing feature or target values per split
    needed = feature_cols + ["target_vol_20"]
    train = train.dropna(subset=needed).reset_index(drop=True)
    val = val.dropna(subset=needed).reset_index(drop=True)
    test = test.dropna(subset=needed).reset_index(drop=True)

    X_train = train[feature_cols].values
    X_val = val[feature_cols].values
    X_test = test[feature_cols].values
    y_train = train["target_vol_20"].values
    y_val = val["target_vol_20"].values
    y_test = test["target_vol_20"].values

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)
    X_test_s = scaler.transform(X_test)

    joblib.dump(scaler, MODELS_DIR / "scaler.joblib")

    return train, val, test, X_train_s, X_val_s, X_test_s, y_train, y_val, y_test, feature_cols


def train_models(X_train, y_train, X_val, y_val, X_test, y_test, feature_cols):
    metrics = {}
    models = {}

    # Linear Regression
    lr = LinearRegression()
    lr.fit(X_train, y_train)
    y_pred = lr.predict(X_test)
    metrics["LinearRegression"] = {
        "MAE": mean_absolute_error(y_test, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_test, y_pred)),
        "MSE": mean_squared_error(y_test, y_pred)
    }
    models["LinearRegression"] = lr
    joblib.dump(lr, MODELS_DIR / "linear_regression.joblib")

    # Ridge (regularized)
    ridge = Ridge(alpha=1.0)
    ridge.fit(X_train, y_train)
    y_pred = ridge.predict(X_test)
    metrics["Ridge"] = {
        "MAE": mean_absolute_error(y_test, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_test, y_pred)),
        "MSE": mean_squared_error(y_test, y_pred)
    }
    models["Ridge"] = ridge
    joblib.dump(ridge, MODELS_DIR / "ridge.joblib")

    # Random Forest
    rf = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    y_pred = rf.predict(X_test)
    metrics["RandomForest"] = {
        "MAE": mean_absolute_error(y_test, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_test, y_pred)),
        "MSE": mean_squared_error(y_test, y_pred)
    }
    models["RandomForest"] = rf
    joblib.dump(rf, MODELS_DIR / "random_forest.joblib")

    # Gradient Boosting (Histogram-based)
    hgb = HistGradientBoostingRegressor(random_state=42)
    hgb.fit(X_train, y_train)
    y_pred = hgb.predict(X_test)
    metrics["HistGradientBoosting"] = {
        "MAE": mean_absolute_error(y_test, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_test, y_pred)),
        "MSE": mean_squared_error(y_test, y_pred)
    }
    models["HistGradientBoosting"] = hgb
    joblib.dump(hgb, MODELS_DIR / "hist_gradient_boosting.joblib")

    pd.DataFrame(metrics).T.to_csv(OUT_DIR / "ml_metrics.csv")

    # Feature importances from RF
    if hasattr(rf, "feature_importances_"):
        fi = pd.Series(rf.feature_importances_, index=feature_cols).sort_values(ascending=False)
        fi.to_csv(OUT_DIR / "feature_importances_rf.csv")

    return metrics, models


def select_best_model(metrics, models):
    if not metrics:
        return None, None
    best_name = min(metrics.keys(), key=lambda k: metrics[k].get("RMSE", np.inf))
    return best_name, models.get(best_name)


def plot_true_vs_pred(test_df, y_true, y_pred, tickers):
    if test_df.empty:
        return
    if not tickers:
        return
    for t in tickers:
        mask = test_df["Name"] == t
        if mask.sum() == 0:
            continue
        dates = pd.to_datetime(test_df.loc[mask, "date"])
        true_vals = y_true[mask.values]
        pred_vals = y_pred[mask.values]

        plt.figure(figsize=(10, 4))
        plt.plot(dates, true_vals, label="True", linewidth=1.5)
        plt.plot(dates, pred_vals, label="Pred", linewidth=1.5)
        plt.title(f"True vs Pred - {t} (test)")
        plt.xlabel("Date")
        plt.ylabel("target_vol_20")
        plt.legend()
        plt.tight_layout()
        plt.savefig(OUT_DIR / f"true_vs_pred_{t}.png")
        plt.close()


def eval_jump_errors(test_df, y_true, y_pred):
    if "jump_flag" not in test_df.columns:
        return None
    df = test_df[["jump_flag"]].copy()
    df["y_true"] = y_true
    df["y_pred"] = y_pred
    df = df.dropna(subset=["jump_flag"]).reset_index(drop=True)
    if df.empty:
        return None
    df["jump_flag"] = df["jump_flag"].astype(int)
    df["abs_err"] = np.abs(df["y_pred"] - df["y_true"])
    df["sq_err"] = (df["y_pred"] - df["y_true"]) ** 2

    metrics = {}
    for flag, label in [(0, "non_jump"), (1, "jump")]:
        g = df[df["jump_flag"] == flag]
        if len(g) == 0:
            continue
        metrics[label] = {
            "MAE": g["abs_err"].mean(),
            "RMSE": np.sqrt(g["sq_err"].mean()),
            "N": int(len(g))
        }
    if metrics:
        pd.DataFrame(metrics).T.to_csv(OUT_DIR / "jump_error_metrics.csv")
        # simple bar chart of MAE
        labels = list(metrics.keys())
        maes = [metrics[k]["MAE"] for k in labels]
        plt.figure(figsize=(5, 4))
        plt.bar(labels, maes)
        plt.title("MAE on jump vs non-jump (test)")
        plt.ylabel("MAE")
        plt.tight_layout()
        plt.savefig(OUT_DIR / "jump_error_mae.png")
        plt.close()
    return metrics


def try_lstm(X_train, y_train, X_val, y_val, X_test, y_test, feature_cols):
    try:
        import torch
        import torch.nn as nn
        from torch.utils.data import DataLoader, TensorDataset
    except Exception as e:
        print("PyTorch not available or failed to import; skipping LSTM.", e)
        return None

    # reshape inputs to (samples, timesteps, features_per_timestep)
    # we treat each "lag" as a timestep if ret_lag_ columns exist
    lag_cols = [c for c in feature_cols if c.startswith("ret_lag_")]
    if len(lag_cols) == 0:
        print("No lag columns found for LSTM; skipping")
        return None

    timesteps = len(lag_cols)
    # assume ret_lag_1..ret_lag_k are present in order
    lag_cols_sorted = sorted(lag_cols, key=lambda x: int(x.split("_")[-1]))
    X_train_seq = X_train[:, :timesteps].reshape((-1, timesteps, 1))
    X_val_seq = X_val[:, :timesteps].reshape((-1, timesteps, 1))
    X_test_seq = X_test[:, :timesteps].reshape((-1, timesteps, 1))

    torch.manual_seed(42)
    device = torch.device("cpu")

    class LSTMRegressor(nn.Module):
        def __init__(self, input_size=1, hidden_size=32):
            super().__init__()
            self.lstm = nn.LSTM(input_size=input_size, hidden_size=hidden_size, batch_first=True)
            self.fc = nn.Linear(hidden_size, 1)

        def forward(self, x):
            out, _ = self.lstm(x)
            out = out[:, -1, :]
            return self.fc(out)

    model = LSTMRegressor().to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    X_train_t = torch.tensor(X_train_seq, dtype=torch.float32)
    y_train_t = torch.tensor(y_train, dtype=torch.float32).view(-1, 1)
    X_val_t = torch.tensor(X_val_seq, dtype=torch.float32)
    y_val_t = torch.tensor(y_val, dtype=torch.float32).view(-1, 1)

    train_loader = DataLoader(TensorDataset(X_train_t, y_train_t), batch_size=128, shuffle=True)

    epochs = 10
    for _ in range(epochs):
        model.train()
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            pred = model(xb)
            loss = criterion(pred, yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        # simple val pass (no early stopping for now)
        model.eval()
        with torch.no_grad():
            _ = model(X_val_t.to(device))

    model.eval()
    with torch.no_grad():
        y_pred = model(torch.tensor(X_test_seq, dtype=torch.float32).to(device)).cpu().numpy().ravel()
    metrics = {
        "LSTM": {
            "MAE": mean_absolute_error(y_test, y_pred),
            "RMSE": np.sqrt(mean_squared_error(y_test, y_pred)),
            "MSE": mean_squared_error(y_test, y_pred)
        }
    }
    pd.DataFrame(metrics).T.to_csv(OUT_DIR / "lstm_metrics.csv")
    torch.save(model.state_dict(), MODELS_DIR / "lstm_torch.pt")
    return metrics


def main():
    df = load_data()
    eda(df)
    train, val, test = split_data(df)
    baselines = eval_baselines(test)
    train_f, val_f, test_f, X_train, X_val, X_test, y_train, y_val, y_test, feature_cols = prepare_features(train, val, test)
    ml_metrics, ml_models = train_models(X_train, y_train, X_val, y_val, X_test, y_test, feature_cols)
    lstm_metrics = try_lstm(X_train, y_train, X_val, y_val, X_test, y_test, feature_cols)

    # Summary
    summary = pd.concat([
        pd.DataFrame(baselines).T if baselines else pd.DataFrame(),
        pd.DataFrame(ml_metrics).T if ml_metrics else pd.DataFrame(),
        pd.DataFrame(lstm_metrics).T if lstm_metrics else pd.DataFrame()
    ], axis=0)
    summary.to_csv(OUT_DIR / "summary_metrics.csv")

    # True vs Pred plots on test for calm vs wild tickers
    best_name, best_model = select_best_model(ml_metrics, ml_models)
    if best_model is not None and not test_f.empty:
        y_pred_best = best_model.predict(X_test)
        mean_vol = test_f.groupby("Name")["target_vol_20"].mean().dropna()
        wild = mean_vol.sort_values(ascending=False).head(20).index.tolist()
        calm = mean_vol.sort_values(ascending=True).head(20).index.tolist()
        tickers = []
        if calm:
            tickers.append(calm[0])
        if wild:
            if not tickers or wild[0] != tickers[0]:
                tickers.append(wild[0])
        plot_true_vs_pred(test_f, y_test, y_pred_best, tickers)
        eval_jump_errors(test_f, y_test, y_pred_best)

    print("Done. Outputs in:", OUT_DIR, "Models in:", MODELS_DIR)


if __name__ == "__main__":
    main()
