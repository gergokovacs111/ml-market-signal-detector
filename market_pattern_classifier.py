#!/usr/bin/env python3
# Market Pattern Classifier (ML) – predict next-day direction from OHLCV
# Features: returns, SMA/EMA gaps, RSI, realized volatility, volume anomaly
# Models: Logistic Regression ('lr') or RandomForest ('rf')
# Optional: mini backtest on predicted signals with T+1 OPEN execution
#
# Examples:
#   python market_pattern_classifier.py --csv ohlcv_5.csv --model rf --threshold 0.55 --out preds_rf.csv
#   python market_pattern_classifier.py --csv ohlcv_5.csv --model lr --splits 5 --bt yes --fee-bps 5

from __future__ import annotations
import argparse
from dataclasses import dataclass
from typing import Tuple
import numpy as np
import pandas as pd

from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

# ---------- feature helpers ----------

def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    d = close.diff()
    up = np.clip(d, 0, None)
    dn = -np.clip(d, None, 0)
    ru = up.rolling(period).mean()
    rd = dn.rolling(period).mean()
    rs = ru / rd.replace(0, np.nan)
    return 100 - (100 / (1 + rs))

def ema(s: pd.Series, span: int) -> pd.Series:
    return s.ewm(span=span, adjust=False).mean()

def realized_vol(ret: pd.Series, window: int = 20) -> pd.Series:
    return ret.rolling(window).std() * np.sqrt(252)

def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Requires: Date, Close (optional: Open, High, Low, Volume)
    Returns a frame with features + target y (next-day up/down)
    """
    df = df.copy()
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date").reset_index(drop=True)

    # basic returns
    df["ret_1"] = df["Close"].pct_change()
    df["ret_5"] = df["Close"].pct_change(5)
    df["ret_10"] = df["Close"].pct_change(10)

    # averages & gaps
    df["sma_5"] = df["Close"].rolling(5).mean()
    df["sma_20"] = df["Close"].rolling(20).mean()
    df["ema_12"] = ema(df["Close"], 12)
    df["ema_26"] = ema(df["Close"], 26)

    df["gap_sma5"] = (df["Close"] - df["sma_5"]) / df["sma_5"]
    df["gap_sma20"] = (df["Close"] - df["sma_20"]) / df["sma_20"]
    df["gap_ema12"] = (df["Close"] - df["ema_12"]) / df["ema_12"]
    df["gap_ema26"] = (df["Close"] - df["ema_26"]) / df["ema_26"]

    # RSI & vol
    df["rsi_14"] = rsi(df["Close"], 14)
    df["vol_20"] = realized_vol(df["ret_1"], 20)

    # volume features (if present)
    if "Volume" in df.columns:
        df["vol_z"] = (df["Volume"] - df["Volume"].rolling(20).mean()) / df["Volume"].rolling(20).std()

    # lags (avoid leakage)
    df["ret_1_lag"] = df["ret_1"].shift(1)
    df["ret_5_lag"] = df["ret_5"].shift(1)
    df["rsi_14_lag"] = df["rsi_14"].shift(1)
    df["gap_sma5_lag"] = df["gap_sma5"].shift(1)
    df["gap_sma20_lag"] = df["gap_sma20"].shift(1)
    df["vol_20_lag"] = df["vol_20"].shift(1)
    if "vol_z" in df.columns:
        df["vol_z_lag"] = df["vol_z"].shift(1)

    # target: next day's direction
    df["y"] = (df["Close"].shift(-1) > df["Close"]).astype(int)

    feat_cols = [
        "ret_1_lag","ret_5_lag","rsi_14_lag",
        "gap_sma5_lag","gap_sma20_lag","vol_20_lag",
        "gap_ema12","gap_ema26"
    ]
    if "vol_z_lag" in df.columns:
        feat_cols.append("vol_z_lag")

    out = df[["Date","Close"] + feat_cols + ["y"]].dropna().reset_index(drop=True)
    return out

# ---------- training & evaluation ----------

@dataclass
class TrainConfig:
    model: str = "lr"          # 'lr' or 'rf'
    threshold: float = 0.50
    splits: int = 5

def make_model(name: str) -> Pipeline:
    if name == "lr":
        clf = LogisticRegression(max_iter=1000)
        return Pipeline([("scaler", StandardScaler()), ("clf", clf)])
    elif name == "rf":
        clf = RandomForestClassifier(n_estimators=400, random_state=42, n_jobs=-1)
        return Pipeline([("clf", clf)])
    else:
        raise ValueError("model must be 'lr' or 'rf'")

def train_eval(df_feat: pd.DataFrame, cfg: TrainConfig) -> tuple[pd.DataFrame, dict]:
    X = df_feat.drop(columns=["Date","Close","y"]).values
    y = df_feat["y"].values
    dates = df_feat["Date"].values

    tscv = TimeSeriesSplit(n_splits=cfg.splits)
    all_pred, all_proba, all_true, all_dates = [], [], [], []

    for tr, te in tscv.split(X):
        model = make_model(cfg.model)
        model.fit(X[tr], y[tr])
        if hasattr(model[-1], "predict_proba"):
            proba = model.predict_proba(X[te])[:, 1]
        else:
            # fallback for models without predict_proba
            proba = model.decision_function(X[te])
            # scale to 0..1 if needed
            proba = (proba - proba.min()) / (proba.max() - proba.min() + 1e-12)

        pred = (proba >= cfg.threshold).astype(int)

        all_pred.append(pred); all_proba.append(proba)
        all_true.append(y[te]); all_dates.append(dates[te])

    y_true = np.concatenate(all_true)
    y_pred = np.concatenate(all_pred)
    y_proba = np.concatenate(all_proba)
    d_test = np.concatenate(all_dates)

    metrics = {
        "report": classification_report(y_true, y_pred, digits=3),
        "confmat": confusion_matrix(y_true, y_pred).tolist(),
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
    }
    preds_df = pd.DataFrame({
        "Date": pd.to_datetime(d_test),
        "y_true": y_true,
        "proba_up": np.round(y_proba, 4),
        "signal_buy": y_pred
    }).sort_values("Date").reset_index(drop=True)

    return preds_df, metrics

# ---------- optional mini backtest on signals ----------

def mini_backtest(preds_df: pd.DataFrame, raw_df: pd.DataFrame, fee_bps: float = 5.0) -> dict:
    """
    Simple long/flat PnL using predicted signals:
      - Execute position changes on next day's OPEN (if available), else on CLOSE.
      - Mark-to-market on each day's CLOSE.
    """
    df = raw_df.copy()
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date").reset_index(drop=True)

    # merge predicted signals to price bars by Date
    sig = preds_df[["Date","signal_buy"]].copy()
    # shift signals forward by 1 day to model T+1 execution
    sig["signal_buy"] = sig["signal_buy"].shift(1).fillna(0).astype(int)

    m = pd.merge(df, sig, on="Date", how="left").fillna({"signal_buy": 0})
    fee = fee_bps / 10_000.0

    def exec_px(row):
        return row["Open"] if "Open" in m.columns and pd.notna(row.get("Open", np.nan)) else row["Close"]

    cash = 10_000.0
    shares = 0.0
    prev_pos = 0
    equity_curve = []

    for _, row in m.iterrows():
        target = int(row["signal_buy"])
        price_exec = exec_px(row)

        if target != prev_pos:
            if target == 1 and prev_pos == 0:
                spendable = cash * (1.0 - fee)
                shares = spendable / price_exec
                cash = 0.0
            elif target == 0 and prev_pos == 1:
                proceeds = shares * price_exec * (1.0 - fee)
                cash = proceeds
                shares = 0.0
        equity = cash + shares * row["Close"]
        equity_curve.append(equity)
        prev_pos = target

    total_return = equity_curve[-1] / equity_curve[0] - 1.0 if equity_curve else 0.0
    # crude CAGR (assuming ~252 trading days/year)
    years = max(1e-9, len(equity_curve) / 252.0)
    cagr = (equity_curve[-1] / equity_curve[0]) ** (1/years) - 1.0 if equity_curve else 0.0

    # max drawdown
    peak = -1e18
    max_dd = 0.0
    for eq in equity_curve:
        if eq > peak: peak = eq
        dd = (eq - peak) / peak if peak > 0 else 0.0
        if dd < max_dd: max_dd = dd

    return {
        "equity_start": equity_curve[0] if equity_curve else 0.0,
        "equity_end": equity_curve[-1] if equity_curve else 0.0,
        "total_return": total_return,
        "cagr": cagr,
        "max_drawdown": max_dd,
        "bars": len(equity_curve),
    }

# ---------- CLI ----------

def main():
    ap = argparse.ArgumentParser(description="Market Pattern Classifier (LogReg / RandomForest)")
    ap.add_argument("--csv", required=True, help="CSV path with columns: Date, Close [,Open,High,Low,Volume]")
    ap.add_argument("--model", choices=["lr","rf"], default="lr")
    ap.add_argument("--threshold", type=float, default=0.50)
    ap.add_argument("--splits", type=int, default=5)
    ap.add_argument("--out", default="predictions.csv")
    ap.add_argument("--bt", choices=["yes","no"], default="no", help="Run mini backtest on predicted signals (default no)")
    ap.add_argument("--fee-bps", type=float, default=5.0, help="Per-side fee in bps for mini backtest")
    args = ap.parse_args()

    df_raw = pd.read_csv(args.csv)
    if not {"Date","Close"}.issubset(df_raw.columns):
        raise SystemExit("CSV must contain at least 'Date' and 'Close' columns.")

    feats = build_features(df_raw)
    cfg = TrainConfig(args.model, args.threshold, args.splits)
    preds, metrics = train_eval(feats, cfg)
    preds.to_csv(args.out, index=False)

    print("\n=== Market Pattern Classifier ===")
    print(f"File: {args.csv} | Rows(after features): {len(feats)}")
    print(f"Model: {args.model.upper()} | Threshold: {args.threshold:.2f} | Splits: {args.splits}")
    print("\n--- Precision / Recall / F1 ---")
    print(metrics["report"])
    print("--- Confusion Matrix [[TN, FP],[FN, TP]] ---")
    print(metrics["confmat"])
    print(f"ROC-AUC: {metrics['roc_auc']:.3f}")
    print(f"Saved predictions to: {args.out}")

    if args.bt == "yes":
        bt = mini_backtest(preds, df_raw, fee_bps=args.fee_bps)
        print("\n--- Mini Backtest on Predicted Signals (T+1 OPEN exec) ---")
        print(f"Bars: {bt['bars']}")
        print(f"Start equity: ${bt['equity_start']:.2f} → End equity: ${bt['equity_end']:.2f}")
        print(f"Total Return: {bt['total_return']*100:.2f}% | CAGR: {bt['cagr']*100:.2f}%")
        print(f"Max Drawdown: {bt['max_drawdown']*100:.2f}%")

if __name__ == "__main__":
    main()
