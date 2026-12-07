"""Replay two warehouse-to-store ordering policies and compare pilot contribution."""
import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from forecast import Forecast, history_features, local_mean


ROOT = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Finance:
    gross_margin: float = .4059753053850703
    markdown_share: float = .015
    annual_storage_rate: float = .03
    days_in_year: int = 365
    routes_per_cycle: int = 2
    hours_per_route: int = 5
    truck_rub_per_hour: int = 1700


def load_pilot(path):
    with np.load(path, allow_pickle=False) as archive:
        pilot = {key: archive[key] for key in ("first", "shop", "sku", "sales", "stock", "demand")}
    shops, skus = pilot["shop"], pilot["sku"]
    demand = pilot["demand"]
    if len(shops) != len(skus) or len(set(zip(shops, skus))) != len(shops):
        raise ValueError("Expected one row per distinct shop/item pair.")
    if demand.shape != (len(shops), 90) or np.any(demand < 0) or not np.isfinite(demand).all():
        raise ValueError("Expected 90 nonnegative daily demand counts per pair.")
    if not np.equal(demand, np.floor(demand)).all():
        raise ValueError("Demand must be in whole units.")
    if pilot["stock"].shape != (len(shops), 28) or pilot["sales"].shape != pilot["stock"].shape:
        raise ValueError("Expected 28 days of sales and end-of-day stock per pair.")
    opening = pilot["stock"][:, -1]
    if not np.isfinite(opening).all() or np.any(opening < 0) or not np.equal(opening, np.floor(opening)).all():
        raise ValueError("Invalid opening stock.")
    return pilot


def get_prices(path, skus):
    prices = pd.read_csv(path).set_index("sku", verify_integrity=True)["price_rub"]
    chosen = prices.reindex(skus).to_numpy(dtype=float)
    if not np.isfinite(chosen).all() or np.any(chosen <= 0):
        raise ValueError("Each item in the pilot needs a positive retail-price estimate.")
    return chosen


def evaluate(method, panel, prices, finance, model=None):
    history = panel["sales"].copy()
    past_stock = panel["stock"].copy()
    stock = past_stock[:, -1].astype(np.int64)
    opening = int(stock.sum())
    observed_demand = panel["demand"]
    test_days = observed_demand.shape[1]
    first = pd.Timestamp(str(panel["first"]))
    delivered = 0
    units_sold = 0
    revenue = 0.
    daily_stock_value = []
    for offset in range(0, test_days, 3):
        date = first + pd.Timedelta(days=offset)
        if model is None:
            demand_target = local_mean(history, past_stock)
        else:
            features = history_features(history, past_stock, panel["shop"], date.weekday())
            demand_target = model.predict(features)
        target = np.ceil(np.maximum(demand_target, 0) - 1e-9).astype(np.int64)
        shipments = np.maximum(0, target - stock)
        stock += shipments
        delivered += int(shipments.sum())
        for day in range(offset, min(offset + 3, test_days)):
            sold = np.minimum(stock, observed_demand[:, day]).astype(np.int64)
            stock -= sold
            units_sold += int(sold.sum())
            revenue += float(sold @ prices)
            daily_stock_value.append(float(stock @ prices) * (1 - finance.gross_margin))
            history = np.column_stack((history[:, 1:], sold))
            past_stock = np.column_stack((past_stock[:, 1:], stock))
    closing = int(stock.sum())
    if opening + delivered != units_sold + closing:
        raise RuntimeError("Inventory balance did not reconcile.")
    average_stock_cost = np.mean(daily_stock_value)
    gross = revenue * finance.gross_margin
    markdown = revenue * finance.markdown_share
    storage = average_stock_cost * finance.annual_storage_rate * test_days / finance.days_in_year
    route_count = ((test_days + 2) // 3) * finance.routes_per_cycle
    transport = route_count * finance.hours_per_route * finance.truck_rub_per_hour
    return dict(method=method, days=test_days, opening_stock=opening, ordered_units=delivered,
                sold_units=units_sold, closing_stock=closing, revenue_rub=revenue,
                gross_profit_rub=gross, markdown_rub=markdown, average_stock_cost_rub=average_stock_cost,
                storage_rub=storage, transport_rub=transport, pilot_profit_rub=gross-markdown-storage-transport)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--retrain", action="store_true", help="Fit the 40 clusters on the historical training set.")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    panel = load_pilot(args.data_dir / "panel90.npz")
    prices = get_prices(args.data_dir / "prices.csv", panel["sku"])
    if args.retrain:
        first_test_day = pd.Timestamp(str(panel["first"]))
        model = Forecast.train(args.data_dir / "training.csv.gz", first_test_day)
        model.save(args.output_dir / "retrained_kmeans_q95.npz")
    else:
        model = Forecast.load(args.data_dir / "kmeans_q95.npz")
    base = evaluate("plain_mean", panel, prices, Finance())
    ml = evaluate("kmeans_q95", panel, prices, Finance(), model)
    out = pd.DataFrame([base, ml])
    out["delta_vs_mean_rub"] = out["pilot_profit_rub"] - base["pilot_profit_rub"]
    out.to_csv(args.output_dir / "comparison.csv", index=False, float_format="%.2f")
    for result in (base, ml):
        print(f"{result['method']}: {result['sold_units']:,} sold, {result['pilot_profit_rub']:,.2f} RUB pilot profit")
    print(f"Difference: {ml['pilot_profit_rub'] - base['pilot_profit_rub']:+,.2f} RUB")


if __name__ == "__main__":
    main()
