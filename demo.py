"""Run this project's own data, strategy and risk functions on made-up prices, without TensorFlow or a download.

The prices are random numbers from a fixed seed. The output shows that the code works; it says nothing about how a
strategy would do on a real market. The functions are read from src/ and executed as they are. TA-Lib, TensorFlow and
Yahoo Finance are not loaded, so the neural networks and the full backtest are not run.
"""

import ast
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering

from src.feaure_engineering import feature_selection, scaling

ROOT = Path(__file__).resolve().parent
DAYS, SPLIT, SIZE = 600, 450, 8


def load(module, *names):
    """Execute the named functions of a src/ module without its optional imports."""
    path = ROOT / "src" / f"{module}.py"
    wanted = [node for node in ast.parse(path.read_text(encoding="utf-8")).body
              if isinstance(node, ast.FunctionDef) and node.name in names]
    one_hot = lambda labels, num_classes: np.eye(num_classes)[np.asarray(labels, dtype=int)]
    space = {
        "np": np, "pd": pd, "math": math, "AgglomerativeClustering": AgglomerativeClustering,
        "set_random_seed": lambda seed=42: np.random.seed(seed),
        "tf": SimpleNamespace(keras=SimpleNamespace(utils=SimpleNamespace(to_categorical=one_hot))),
    }
    if module != "configurations":
        space["shift_predictions"] = load("configurations", "shift_predictions")[0]
    exec(compile(ast.Module(body=wanted, type_ignores=[]), str(path), "exec"), space)
    return [space[name] for name in names]


def made_up_prices():
    rng = np.random.default_rng(7)
    close = 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.012, DAYS)))
    spread = close * rng.uniform(0.002, 0.015, DAYS)
    return pd.DataFrame(
        {"Open": close - spread / 4, "High": close + spread, "Low": close - spread, "Close": close},
        index=pd.Index(pd.bdate_range("2020-01-01", periods=DAYS), name="Date"),
    )


def daily_returns(prices, signals):
    """Hold from the day after a buy signal (1) until the day after a sell signal (2)."""
    held = pd.Series(signals, index=prices.index).map({1: 1.0, 2: 0.0}).ffill().fillna(0.0).shift(fill_value=0.0)
    return prices["Close"].pct_change().fillna(0.0) * held


def main():
    create_labels, create_2d_data = load("create_data", "create_labels", "create_2d_data")
    buy_and_hold, ema_crossover, levels = load(
        "create_strategy", "create_buy_and_hold_predictions", "create_ema_crossover_predictions", "calculate_support_resistance")
    _, sharpe_ratio, max_drawdown = load("create_backtest", "volatility", "sharpe_ratio", "max_drawdown")

    prices = made_up_prices()
    labelled = create_labels(prices)
    counts = labelled["Label"].value_counts()
    print(f"Made-up prices: {DAYS} days from a fixed seed (not market data)")
    print(f"Labels: {counts[0]} hold, {counts[1]} buy, {counts[2]} sell")

    for span in (5, 10, 20, 50):
        labelled[f"EMA-{span}"] = labelled["Close"].ewm(span=span, adjust=False).mean()
        labelled[f"Change-{span}"] = labelled["Close"].pct_change(span)
    labelled = labelled.dropna()
    chosen = feature_selection(labelled.iloc[:SPLIT], selected_feature_count=SIZE)
    scaled = scaling(labelled[chosen + ["Label"]], split_index=SPLIT)
    x_train, y_train, x_test, y_test = create_2d_data([(scaled.iloc[:SPLIT], scaled.iloc[SPLIT:])], SIZE)[0]
    print(f"Features kept by the ANOVA test: {len(chosen)} of {labelled.shape[1] - 1}")
    print(f"Image windows for the CNN: {x_train.shape} training, {x_test.shape} test")

    supports = np.sort(levels(prices.copy(), 20, 4, "support"))
    resistances = np.sort(levels(prices.copy(), 20, 4, "resistance"))
    print("Support levels:    " + " ".join(f"{value:7.2f}" for value in supports))
    print("Resistance levels: " + " ".join(f"{value:7.2f}" for value in resistances))

    print("\nStrategy on the made-up prices   Sharpe   largest drop")
    results = {}
    for name, signals in (("buy and hold", buy_and_hold(len(labelled))), ("EMA 10/20 crossover", ema_crossover(labelled))):
        returns = daily_returns(labelled, signals)
        results[name] = (sharpe_ratio(returns, 0.01 / 252), max_drawdown(returns))
        print(f"  {name:<28} {results[name][0]:8.2f} {results[name][1]:13.1%}")

    print("\nSaved models (file contents only, no prediction made)")
    weights = {}
    for path in sorted((ROOT / "models").glob("*.h5")):
        sizes = []
        with h5py.File(path, "r") as file:
            file["model_weights"].visititems(lambda _, item: sizes.append(item.size) if isinstance(item, h5py.Dataset) else None)
        weights[path.name] = sum(sizes)
        print(f"  {path.name:<24} {weights[path.name]:>10,} weights")

    checks = {
        "1 window per day after the first 7": len(x_train) == SPLIT - SIZE + 1 and len(y_test) == len(x_test),
        "training features scaled to at most 1": np.abs(x_train).max() <= 1.0 + 1e-9,
        "resistance above support": resistances.max() > supports.min(),
        "finite risk numbers": np.isfinite(list(results.values())).all(),
        "4 readable model files": len(weights) == 4 and min(weights.values()) > 0,
    }
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        sys.exit("FAILED: " + ", ".join(failed))
    print(f"\nOK: {len(checks)} of {len(checks)} checks passed")


if __name__ == "__main__":
    main()
