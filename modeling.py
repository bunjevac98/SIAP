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

PLOT_COLORS = {
    "primary": "#1f77b4",
    "secondary": "#ff7f0e",
    "accent": "#e74c3c",
    "neutral": "#4c566a",
    "success": "#2ca02c",
}

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "#d0d7de",
    "axes.grid": True,
    "grid.color": "#d0d7de",
    "grid.linestyle": "--",
    "grid.alpha": 0.45,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titleweight": "semibold",
    "axes.titlesize": 15,
    "axes.labelsize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
})


def _style_axes(ax, title, xlabel=None, ylabel=None, grid_axis="y"):
    ax.set_title(title, pad=12)
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    ax.grid(axis=grid_axis)
    ax.set_axisbelow(True)
    return ax


def _annotate_bars(ax, orientation="v", fmt="{:.4f}"):
    if orientation == "h":
        for patch in ax.patches:
            width = patch.get_width()
            y = patch.get_y() + patch.get_height() / 2
            ax.text(width, y, f" {fmt.format(width)}", va="center", ha="left", fontsize=9, color=PLOT_COLORS["neutral"])
    else:
        for patch in ax.patches:
            height = patch.get_height()
            x = patch.get_x() + patch.get_width() / 2
            ax.text(x, height, fmt.format(height), va="bottom", ha="center", fontsize=9, color=PLOT_COLORS["neutral"])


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
    # Basic data quality summary
    quality = pd.DataFrame({
        "metric": ["rows", "columns", "duplicate_rows", "missing_target_vol_20"],
        "value": [len(df), df.shape[1], int(df.duplicated().sum()), int(df["target_vol_20"].isna().sum())]
    })
    quality.to_csv(OUT_DIR / "eda_quality_summary.csv", index=False)

    missing_pct = (df.isna().mean() * 100).sort_values(ascending=False)
    missing_pct = missing_pct[missing_pct > 0]
    if not missing_pct.empty:
        missing_top = missing_pct.head(12).sort_values()
        fig, ax = plt.subplots(figsize=(11, 6), dpi=150)
        ax.barh(missing_top.index, missing_top.values, color=PLOT_COLORS["neutral"], alpha=0.85)
        _style_axes(ax, "Atributi sa najvise nedostajucih vrednosti", "Nedostajuce vrednosti (%)", "Atribut")
        _annotate_bars(ax, orientation="h", fmt="{:.1f}")
        fig.tight_layout()
        fig.savefig(OUT_DIR / "missing_values.png")
        plt.close(fig)

    # Target distribution
    target = df["target_vol_20"].dropna()
    fig, ax = plt.subplots(figsize=(11, 6), dpi=150)
    ax.hist(target, bins=80, range=(0, 0.2), color=PLOT_COLORS["accent"], edgecolor="white", linewidth=0.5)
    ax.set_xlim(0, 0.2)
    _style_axes(ax, "Raspodela ciljne volatilnosti (20 dana)", "target_vol_20", "Ucestalost")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "target_dist.png")
    plt.close(fig)

    # Boxplot for target to inspect skewness and outliers
    fig, ax = plt.subplots(figsize=(11, 3.5), dpi=150)
    ax.boxplot(
        target,
        vert=False,
        patch_artist=True,
        boxprops={"facecolor": PLOT_COLORS["accent"], "alpha": 0.55},
        medianprops={"color": PLOT_COLORS["neutral"], "linewidth": 2},
        whiskerprops={"color": PLOT_COLORS["neutral"]},
        capprops={"color": PLOT_COLORS["neutral"]},
        flierprops={"marker": "o", "markersize": 2.5, "markerfacecolor": PLOT_COLORS["secondary"], "markeredgecolor": "none", "alpha": 0.35},
    )
    ax.set_xlim(0, 0.2)
    _style_axes(ax, "Kutijasti dijagram ciljne volatilnosti", "target_vol_20", None, grid_axis="x")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "target_boxplot.png")
    plt.close(fig)

    # Per-ticker vol mean
    pv = df.groupby("Name")["target_vol_20"].mean().sort_values(ascending=False).head(20).sort_values()
    fig, ax = plt.subplots(figsize=(11, 7), dpi=150)
    ax.barh(pv.index, pv.values, color=PLOT_COLORS["primary"], alpha=0.9)
    _style_axes(ax, "Top 20 tikera po prosecnoj ciljnoj volatilnosti", "Prosecna target_vol_20", "Tiker")
    _annotate_bars(ax, orientation="h", fmt="{:.3f}")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "top20_by_vol.png")
    plt.close(fig)

    # vol_5 vs vol_60 distribution
    if "vol_5" in df.columns and "vol_60" in df.columns:
        dv = df[["vol_5", "vol_60"]].dropna()
        if not dv.empty:
            x_upper = min(0.2, float(dv.quantile(0.995).max()) * 1.05)
            dv = dv[(dv["vol_5"] <= x_upper) & (dv["vol_60"] <= x_upper)].copy()
            bins = np.linspace(0, x_upper, 16)
            dv["vol_5_bin"] = pd.cut(dv["vol_5"], bins=bins, include_lowest=True)
            grouped = (
                dv.groupby("vol_5_bin", observed=False)
                .agg(
                    vol_60_mean=("vol_60", "mean"),
                    vol_60_q25=("vol_60", lambda s: s.quantile(0.25)),
                    vol_60_q75=("vol_60", lambda s: s.quantile(0.75)),
                    count=("vol_60", "size"),
                )
                .reset_index()
            )
            grouped = grouped[grouped["count"] > 0].copy()
            grouped["vol_5_mid"] = grouped["vol_5_bin"].apply(lambda interval: interval.mid).astype(float)

            fig, ax = plt.subplots(figsize=(11, 6), dpi=150)
            ax.fill_between(
                grouped["vol_5_mid"],
                grouped["vol_60_q25"],
                grouped["vol_60_q75"],
                color=PLOT_COLORS["primary"],
                alpha=0.18,
                label="Srednjih 50% vrednosti",
            )
            ax.plot(
                grouped["vol_5_mid"],
                grouped["vol_60_mean"],
                color=PLOT_COLORS["accent"],
                linewidth=2.2,
                marker="o",
                markersize=4.5,
                label="Prosecna vol_60",
            )
            ax.set_xlim(0, x_upper)
            ax.set_ylim(0, x_upper)
            _style_axes(ax, "Prosecna vol_60 kroz intervale vol_5", "Srediste intervala vol_5", "vol_60", grid_axis="both")
            ax.legend(frameon=False)
            fig.tight_layout()
            fig.savefig(OUT_DIR / "vol_5_vs_vol_60.png")
            plt.close(fig)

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

        fig, ax = plt.subplots(figsize=(12, 5), dpi=150)
        ax.plot(dates, true_vals, label="True", linewidth=1.8, color=PLOT_COLORS["primary"])
        ax.plot(dates, pred_vals, label="Pred", linewidth=1.8, color=PLOT_COLORS["secondary"])
        _style_axes(ax, f"True vs Pred - {t} (test)", "Date", "target_vol_20", grid_axis="both")
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(OUT_DIR / f"true_vs_pred_{t}.png")
        plt.close(fig)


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
        fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
        colors = [PLOT_COLORS["success"], PLOT_COLORS["accent"]]
        ax.bar(labels, maes, color=colors[:len(labels)], width=0.55)
        _style_axes(ax, "MAE on Jump vs Non-jump (test)", "Regime", "MAE")
        _annotate_bars(ax, fmt="{:.4f}")
        fig.tight_layout()
        fig.savefig(OUT_DIR / "jump_error_mae.png")
        plt.close(fig)
    return metrics


def eval_models_by_ticker(test_df, y_true, model_predictions, top_n=10):
    if test_df.empty or not model_predictions:
        return pd.DataFrame()

    rows = []
    for model_name, y_pred in model_predictions.items():
        df = test_df[["Name"]].copy()
        df["y_true"] = y_true
        df["y_pred"] = y_pred
        df["abs_err"] = np.abs(df["y_pred"] - df["y_true"])
        df["sq_err"] = (df["y_pred"] - df["y_true"]) ** 2

        grouped = (
            df.groupby("Name")
            .agg(
                MAE=("abs_err", "mean"),
                RMSE=("sq_err", lambda s: np.sqrt(s.mean())),
                N=("abs_err", "size"),
                mean_target_vol_20=("y_true", "mean"),
            )
            .reset_index()
        )
        grouped["Model"] = model_name
        rows.append(grouped)

    metrics_df = pd.concat(rows, ignore_index=True)
    metrics_df.to_csv(OUT_DIR / "model_ticker_metrics.csv", index=False)

    selected_tickers = (
        metrics_df.groupby("Name")["mean_target_vol_20"]
        .mean()
        .sort_values(ascending=False)
        .head(top_n)
        .index
        .tolist()
    )

    heatmap_df = metrics_df[metrics_df["Name"].isin(selected_tickers)].pivot(
        index="Model", columns="Name", values="MAE"
    )

    model_order = [name for name in model_predictions.keys() if name in heatmap_df.index]
    heatmap_df = heatmap_df.reindex(index=model_order, columns=selected_tickers)

    if not heatmap_df.empty:
        fig_width = max(9, 1.1 * len(selected_tickers) + 3)
        fig_height = max(4.5, 0.9 * len(heatmap_df.index) + 2)
        fig, ax = plt.subplots(figsize=(fig_width, fig_height), dpi=150)
        im = ax.imshow(heatmap_df.values, aspect="auto", cmap="YlOrRd")
        ax.set_xticks(np.arange(len(heatmap_df.columns)))
        ax.set_xticklabels(heatmap_df.columns, rotation=35, ha="right")
        ax.set_yticks(np.arange(len(heatmap_df.index)))
        ax.set_yticklabels(heatmap_df.index)
        _style_axes(ax, "MAE po modelu i ticker-u (najvolatilniji ticker-i)", "Ticker", "Model", grid_axis="both")

        for i in range(len(heatmap_df.index)):
            for j in range(len(heatmap_df.columns)):
                value = heatmap_df.iloc[i, j]
                if pd.notna(value):
                    ax.text(
                        j,
                        i,
                        f"{value:.4f}",
                        ha="center",
                        va="center",
                        fontsize=8.5,
                        color="black",
                    )

        cbar = fig.colorbar(im, ax=ax)
        cbar.set_label("MAE")
        fig.tight_layout()
        fig.savefig(OUT_DIR / "model_ticker_mae_heatmap.png")
        plt.close(fig)

    return metrics_df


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
    if ml_models and not test_f.empty:
        model_predictions = {name: model.predict(X_test) for name, model in ml_models.items()}
        eval_models_by_ticker(test_f, y_test, model_predictions)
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
