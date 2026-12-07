"""Rebuild the pilot inputs from a supplied copy of the authors' daily history."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import pandas as pd

from forecast import history_features


SHOPS = np.arange(102, 110)
DATES = pd.date_range("2022-01-28", "2023-01-18")
TRAIN_START = DATES.get_loc("2022-07-01")
PILOT_START = DATES.get_loc("2022-10-01")
HORIZON = 90
SCALE = 5
COLUMNS = ["slid", "skuID", "updateDate", "consumption", "atSiteQnt"]
RUSSIAN = dict(zip(["Код магазина", "Код товара", "Дата", "Продано, шт.", "Остаток, шт."], COLUMNS))


def csv_frames(stream):
    header = stream.readline().decode("utf-8-sig")
    stream.seek(0)
    separator = ";" if ";" in header else ","
    for chunk in pd.read_csv(
        stream, sep=separator, decimal="," if "Продано, шт." in header else ".",
        usecols=lambda c: c in COLUMNS or c in RUSSIAN,
        encoding="utf-8-sig", chunksize=200_000,
    ):
        chunk = chunk.rename(columns=RUSSIAN)[COLUMNS]
        yield chunk.loc[chunk.slid.isin(SHOPS)]


def read_history(source):
    if source.suffix.lower() == ".parquet":
        return pd.read_parquet(source, columns=COLUMNS, filters=[("slid", "in", SHOPS.tolist())], engine="pyarrow")
    if source.suffix.lower() == ".zip":
        chunks = []
        with ZipFile(source) as archive:
            for shop in SHOPS:
                with archive.open(f"store_{shop}.csv") as stream:
                    chunks.extend(csv_frames(stream))
        return pd.concat(chunks, ignore_index=True)
    with source.open("rb") as stream:
        return pd.concat(csv_frames(stream), ignore_index=True)


def daily_arrays(frame):
    frame["updateDate"] = pd.to_datetime(frame["updateDate"])
    frame = frame.loc[frame.updateDate.between(DATES[0], DATES[-1])]
    if frame.duplicated(["slid", "skuID", "updateDate"]).any():
        raise ValueError("Multiple observations for a store, SKU and date")
    if set(frame.slid.unique()) != set(SHOPS):
        raise ValueError("All eight stores (102–109) are required")

    skus = pd.Index(sorted(frame.skuID.unique()), dtype="int64")
    positions = (frame.slid.to_numpy() - SHOPS[0], skus.get_indexer(frame.skuID), DATES.get_indexer(frame.updateDate))
    if (positions[2] < 0).any():
        raise ValueError("Dates must be daily observations at midnight")
    arrays = []
    for column in ["consumption", "atSiteQnt"]:
        data = np.full((len(SHOPS), len(skus), len(DATES)), np.nan, dtype="float32")
        data[positions] = frame[column].to_numpy(dtype="float32") * SCALE
        arrays.append(data)
    return arrays[0], arrays[1], skus.to_numpy()


def training_examples(sales, stock):
    rows = []
    for day in range(TRAIN_START, PILOT_START - 2, 3):
        history, prior_stock = sales[:, :, day-28:day], stock[:, :, day-28:day]
        future, end_stock = sales[:, :, day:day+3], stock[:, :, day:day+3]
        eligible = (history > 0).sum(axis=2) >= 3
        eligible &= (np.isfinite(future) & (future >= 0) & np.isfinite(end_stock) & (end_stock >= 0)).all(axis=2)
        exact = (end_stock > 0).all(axis=2)
        total = future.sum(axis=2)
        shops, items = np.where(eligible & (exact | (total > 0)))
        features = history_features(history[shops, items], prior_stock[shops, items], shops, DATES[day].weekday())
        rows.append(features.assign(y=total[shops, items], exact=exact[shops, items], date=DATES[day]))
    return pd.concat(rows, ignore_index=True)


def pilot_panel(sales, stock, skus):
    start = PILOT_START
    history, prior_stock = sales[:, :, start-28:start], stock[:, :, start-28:start]
    future = sales[:, :, start:start+HORIZON]
    eligible = ((history > 0) & (prior_stock > 0)).sum(axis=2) >= 4
    eligible &= np.isfinite(history[:, :, -14:]).sum(axis=2) >= 7
    eligible &= prior_stock[:, :, -1] >= 0
    complete = (np.isfinite(future) & (future >= 0)).all(axis=2)
    shops, items = np.where(eligible & complete)
    return dict(sales=history[shops, items], stock=prior_stock[shops, items], shop=shops,
                sku=skus[items], first=np.array(str(DATES[start].date())),
                demand=future[shops, items].astype("int64"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="sample_daily_history.parquet (requires pyarrow), daily CSV, or eight-store CSV export ZIP")
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "data")
    args = parser.parse_args()
    sales, stock, skus = daily_arrays(read_history(args.source))
    training = training_examples(sales, stock)
    panel = pilot_panel(sales, stock, skus)
    args.output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output) as tmp:
        tmp = Path(tmp)
        training.to_csv(tmp / "training.csv.gz", index=False, date_format="%Y-%m-%d")
        np.savez_compressed(tmp / "panel90.npz", **panel)
        for name in ("training.csv.gz", "panel90.npz"):
            (tmp / name).replace(args.output / name)
    print(f"{len(training)} training rows; {len(panel['shop'])} store/SKU pairs; {len(np.unique(panel['sku']))} SKUs")


if __name__ == "__main__":
    main()
