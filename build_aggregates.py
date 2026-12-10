from __future__ import annotations

import argparse
import ast
import os
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import gc
import pyarrow as pa
import pyarrow.parquet as pq
import gc

def align_table_to_schema(table, schema):
    expected_names = schema.names
    current_names = set(table.column_names)
    for field in schema:
        if field.name not in current_names:
            table = table.append_column(
                field.name,
                pa.nulls(table.num_rows, type=field.type)
            )
    table = table.select(expected_names)
    return table.cast(schema, safe=False)


AGE_TARGET = "bins"
RETAIL_TARGET = "age"

AGE_SEQUENCE_COLS = ["trans_date", "amount_rur", "small_group"]

RETAIL_SEQ_NUMERIC_COLS = [
    "netto", "purchase_sum", "product_quantity",
    "regular_points_spent", "regular_points_received",
    "express_points_spent", "express_points_received",
    "trn_sum_from_iss", "trn_sum_from_red",
    "is_own_trademark", "is_alcohol",
]
RETAIL_SEQ_CATEGORICAL_COLS = [
    "store_id", "product_id", "brand_id", "vendor_id",
    "level_1", "level_2", "level_3", "level_4", "segment_id",
]
RETAIL_CLIENT_CATEGORICAL_COLS = ["gender"]
RETAIL_CLIENT_DATE_COLS = [
    "first_issue_date", "first_redeem_date",
    "_last_transaction_datetime",
]


def is_missing_scalar(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, (list, tuple, np.ndarray, pd.Series)):
        return False
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def to_list(value: Any) -> list:
    if value is None or is_missing_scalar(value):
        return []
    if isinstance(value, (list, tuple, np.ndarray, pd.Series)):
        return list(value)
    if isinstance(value, str):
        s = value.strip()
        if s.startswith("[") and s.endswith("]"):
            try:
                parsed = ast.literal_eval(s)
                if isinstance(parsed, (list, tuple, np.ndarray)):
                    return list(parsed)
            except (ValueError, SyntaxError):
                pass
    return [value]


def numeric_array(values) -> np.ndarray:
    return pd.to_numeric(pd.Series(values), errors="coerce").to_numpy(dtype=float)


def safe_mean(x) -> float:
    return float(np.mean(x)) if len(x) else 0.0


def safe_std(x) -> float:
    return float(np.std(x)) if len(x) else 0.0


def safe_quantile(x, q) -> float:
    return float(np.quantile(x, q)) if len(x) else 0.0


def entropy(values) -> float:
    if not values:
        return 0.0
    p = pd.Series(values).value_counts(normalize=True).to_numpy()
    return float(-(p * np.log(p + 1e-12)).sum())


def categorical_values(values) -> list[str]:
    return ["__MISSING__" if is_missing_scalar(v) else str(v) for v in values]


def switch_rate(values) -> float:
    if len(values) < 2:
        return 0.0
    arr = np.asarray(values, dtype=object)
    return float(np.mean(arr[1:] != arr[:-1]))


def aligned_age_events(row: pd.Series):
    arrays = [to_list(row.get(c, [])) for c in AGE_SEQUENCE_COLS]
    n = min(map(len, arrays)) if arrays else 0
    dates = numeric_array(arrays[0][:n])
    amounts = numeric_array(arrays[1][:n])
    groups = numeric_array(arrays[2][:n])

    valid = np.isfinite(dates) & np.isfinite(amounts) & np.isfinite(groups)
    dates, amounts, groups = dates[valid], amounts[valid], groups[valid]

    if len(dates):
        order = np.argsort(dates, kind="stable")
        dates, amounts, groups = dates[order], amounts[order], groups[order]
    return dates, amounts, groups, n


def extract_age_features(row: pd.Series) -> dict:
    dates, amounts, groups, original_n = aligned_age_events(row)
    f = {"seq_len": int(len(dates)), "seq_len_raw_min": int(original_n)}

    gaps = np.diff(dates)
    f.update({
        "time_span": float(dates[-1] - dates[0]) if len(dates) > 1 else 0.0,
        "active_dates": int(len(np.unique(dates))),
        "gap_mean": safe_mean(gaps),
        "gap_median": float(np.median(gaps)) if len(gaps) else 0.0,
        "gap_std": safe_std(gaps),
        "gap_min": float(np.min(gaps)) if len(gaps) else 0.0,
        "gap_max": float(np.max(gaps)) if len(gaps) else 0.0,
    })

    f.update({
        "amount_sum": float(np.sum(amounts)) if len(amounts) else 0.0,
        "amount_mean": safe_mean(amounts),
        "amount_median": float(np.median(amounts)) if len(amounts) else 0.0,
        "amount_std": safe_std(amounts),
        "amount_min": float(np.min(amounts)) if len(amounts) else 0.0,
        "amount_max": float(np.max(amounts)) if len(amounts) else 0.0,
        "amount_q25": safe_quantile(amounts, .25),
        "amount_q75": safe_quantile(amounts, .75),
    })
    f["amount_cv"] = f["amount_std"] / (abs(f["amount_mean"]) + 1e-8)
    f["amount_skew"] = float(pd.Series(amounts).skew()) if len(amounts) > 2 else 0.0

    group_counts = pd.Series(groups).value_counts(normalize=True) if len(groups) else pd.Series(dtype=float)
    f["group_nunique"] = int(len(group_counts))
    f["group_top1_share"] = float(group_counts.head(1).sum()) if len(group_counts) else 0.0
    f["group_top3_share"] = float(group_counts.head(3).sum()) if len(group_counts) else 0.0
    ent = entropy(groups.tolist())
    f["group_entropy"] = ent
    f["group_entropy_norm"] = ent / np.log(len(group_counts)) if len(group_counts) > 1 else 0.0

    half = len(amounts) // 2
    first = amounts[:half]
    second = amounts[half:]
    f["amount_first_half_mean"] = safe_mean(first)
    f["amount_second_half_mean"] = safe_mean(second)
    f["amount_change_ratio"] = safe_mean(second) / (abs(safe_mean(first)) + 1e-8)
    f["recent_amount_mean"] = safe_mean(amounts[-5:])
    f["group_switch_rate"] = switch_rate(groups.tolist())
    return f


def parse_datetime_values(values) -> pd.DatetimeIndex:
    values = to_list(values)
    if not values:
        return pd.DatetimeIndex([])
    s = pd.Series(values)
    if pd.api.types.is_numeric_dtype(s):
        x = pd.to_numeric(s, errors="coerce")
        finite = x[np.isfinite(x)]
        if len(finite) == 0:
            return pd.DatetimeIndex([])
        magnitude = float(np.nanmedian(np.abs(finite)))
        if magnitude >= 1e17:
            parsed = pd.to_datetime(x, unit="ns", errors="coerce")
        elif magnitude >= 1e14:
            parsed = pd.to_datetime(x, unit="us", errors="coerce")
        elif magnitude >= 1e11:
            parsed = pd.to_datetime(x, unit="ms", errors="coerce")
        elif magnitude >= 1e8:
            parsed = pd.to_datetime(x, unit="s", errors="coerce")
        elif magnitude >= 1e4:
            parsed = pd.to_datetime(x, unit="D", origin="unix", errors="coerce")
        else:
            parsed = pd.to_datetime(x, errors="coerce")
    else:
        parsed = pd.to_datetime(s, errors="coerce")
    idx = pd.DatetimeIndex(parsed.dropna())
    if len(idx):
        if idx.tz is not None:
            idx = idx.tz_convert(None)
        idx = idx.sort_values()
    return idx


def parse_scalar_datetime(value):
    if is_missing_scalar(value):
        return pd.NaT
    parsed = parse_datetime_values([value])
    return parsed[0] if len(parsed) else pd.NaT


def add_numeric_features(f: dict, name: str, values):
    x = numeric_array(values)
    x = x[np.isfinite(x)]
    n = len(x)
    f[f"{name}_count"] = n
    stat_names = [
        "sum", "mean", "median", "std", "min", "max", "q10", "q25",
        "q75", "q90", "cv", "positive_share", "zero_share",
        "first_half_mean", "second_half_mean", "change_ratio", "trend", "skew",
    ]
    if n == 0:
        for stat in stat_names:
            f[f"{name}_{stat}"] = np.nan
        for k in [3, 5, 10, 20]:
            f[f"{name}_last_{k}_mean"] = np.nan
            f[f"{name}_last_{k}_sum"] = np.nan
        return

    f.update({
        f"{name}_sum": float(np.sum(x)),
        f"{name}_mean": float(np.mean(x)),
        f"{name}_median": float(np.median(x)),
        f"{name}_std": float(np.std(x)),
        f"{name}_min": float(np.min(x)),
        f"{name}_max": float(np.max(x)),
        f"{name}_q10": float(np.quantile(x, .10)),
        f"{name}_q25": float(np.quantile(x, .25)),
        f"{name}_q75": float(np.quantile(x, .75)),
        f"{name}_q90": float(np.quantile(x, .90)),
        f"{name}_cv": float(np.std(x) / (abs(np.mean(x)) + 1e-8)),
        f"{name}_positive_share": float(np.mean(x > 0)),
        f"{name}_zero_share": float(np.mean(x == 0)),
    })
    half = n // 2
    if half:
        f[f"{name}_first_half_mean"] = float(np.mean(x[:half]))
        f[f"{name}_second_half_mean"] = float(np.mean(x[half:]))
        f[f"{name}_change_ratio"] = float(np.mean(x[half:]) / (abs(np.mean(x[:half])) + 1e-8))
    else:
        f[f"{name}_first_half_mean"] = np.nan
        f[f"{name}_second_half_mean"] = np.nan
        f[f"{name}_change_ratio"] = np.nan

    for k in [3, 5, 10, 20]:
        recent = x[-k:]
        f[f"{name}_last_{k}_mean"] = float(np.mean(recent))
        f[f"{name}_last_{k}_sum"] = float(np.sum(recent))
    f[f"{name}_trend"] = float(np.polyfit(np.arange(n), x, 1)[0]) if n >= 3 else np.nan
    f[f"{name}_skew"] = float(pd.Series(x).skew()) if n >= 3 and pd.Series(x).nunique() > 1 else np.nan


def add_category_features(f: dict, name: str, values):
    vals = categorical_values(values)
    counts = pd.Series(vals).value_counts(normalize=True) if vals else pd.Series(dtype=float)
    n_unique = len(counts)
    ent = entropy(vals)
    f.update({
        f"{name}_count": len(vals),
        f"{name}_nunique": n_unique,
        f"{name}_top1_share": float(counts.head(1).sum()) if len(counts) else 0.0,
        f"{name}_top3_share": float(counts.head(3).sum()) if len(counts) else 0.0,
        f"{name}_top5_share": float(counts.head(5).sum()) if len(counts) else 0.0,
        f"{name}_entropy": ent,
        f"{name}_entropy_norm": ent / np.log(n_unique) if n_unique > 1 else 0.0,
        f"{name}_switch_rate": switch_rate(vals),
        f"{name}_diversity_ratio": n_unique / (len(vals) + 1e-8),
    })


def add_time_features(f: dict, values):
    dates = parse_datetime_values(values)
    if len(dates) == 0:
        f["date_count"] = 0
        return
    f["date_count"] = len(dates)
    f["time_span_days"] = float((dates[-1] - dates[0]).total_seconds() / 86400)
    f["active_days"] = int(len(dates.normalize().unique()))
    f["active_months"] = int(len(dates.to_period("M").unique()))
    f["active_years"] = int(len(np.unique(dates.year)))
    gaps = np.diff(dates.asi8) / 1e9 / 86400
    f.update({
        "gap_mean": safe_mean(gaps),
        "gap_median": float(np.median(gaps)) if len(gaps) else 0.0,
        "gap_std": safe_std(gaps),
        "gap_min": float(np.min(gaps)) if len(gaps) else 0.0,
        "gap_max": float(np.max(gaps)) if len(gaps) else 0.0,
        "gap_q25": safe_quantile(gaps, .25),
        "gap_q75": safe_quantile(gaps, .75),
        "gap_cv": safe_std(gaps) / (safe_mean(gaps) + 1e-8),
        "hour_mean": float(np.mean(dates.hour)),
        "hour_std": float(np.std(dates.hour, ddof=1)) if len(dates) > 1 else 0.0,
        "night_share": float(np.mean((dates.hour < 6) | (dates.hour >= 22))),
        "morning_share": float(np.mean((dates.hour >= 6) & (dates.hour < 12))),
        "afternoon_share": float(np.mean((dates.hour >= 12) & (dates.hour < 18))),
        "evening_share": float(np.mean((dates.hour >= 18) & (dates.hour < 22))),
    })
    for weekday in range(7):
        f[f"weekday_{weekday}_share"] = float(np.mean(dates.dayofweek == weekday))
    for k in [5, 10, 20]:
        recent = dates[-k:]
        recent_gaps = np.diff(recent.asi8) / 1e9 / 86400
        f[f"last_{k}_gap_mean"] = safe_mean(recent_gaps)
    f["last_transaction_year"] = int(dates[-1].year)
    f["last_transaction_month"] = int(dates[-1].month)
    f["last_transaction_dayofweek"] = int(dates[-1].dayofweek)


def add_client_features(f: dict, row: pd.Series):
    for col in RETAIL_CLIENT_CATEGORICAL_COLS:
        value = row.get(col, np.nan)
        f[col] = str(value) if not is_missing_scalar(value) else "__MISSING__"

    seq_len = row.get("_seq_len", np.nan)
    f["metadata_seq_len"] = float(seq_len) if not is_missing_scalar(seq_len) else 0.0

    parsed = {}
    for col in RETAIL_CLIENT_DATE_COLS:
        dt = parse_scalar_datetime(row.get(col, pd.NaT))
        parsed[col] = dt
        prefix = col.replace("_", "")
        f[f"{prefix}_missing"] = int(pd.isna(dt))
        if pd.notna(dt):
            f.update({
                f"{prefix}_year": int(dt.year),
                f"{prefix}_month": int(dt.month),
                f"{prefix}_day": int(dt.day),
                f"{prefix}_dayofweek": int(dt.dayofweek),
                f"{prefix}_dayofyear": int(dt.dayofyear),
            })
        else:
            f.update({
                f"{prefix}_year": 0, f"{prefix}_month": 0,
                f"{prefix}_day": 0, f"{prefix}_dayofweek": 0,
                f"{prefix}_dayofyear": 0,
            })

    issue, redeem = parsed.get("first_issue_date", pd.NaT), parsed.get("first_redeem_date", pd.NaT)
    last_dt = parsed.get("_last_transaction_datetime", pd.NaT)
    f["issue_redeem_days"] = (redeem - issue).total_seconds() / 86400 if pd.notna(issue) and pd.notna(redeem) else -1.0
    f["card_lifetime_days"] = (last_dt - issue).total_seconds() / 86400 if pd.notna(issue) and pd.notna(last_dt) else 0.0
    f["has_redeem"] = int(pd.notna(redeem))


def extract_retail_features(row: pd.Series) -> dict:
    f = {}
    add_client_features(f, row)
    transaction_ids = [str(v) for v in to_list(row.get("transaction_id", [])) if not is_missing_scalar(v)]
    f["transaction_count"] = len(set(transaction_ids))
    add_time_features(f, row.get("transaction_datetime", []))

    for col in RETAIL_SEQ_NUMERIC_COLS:
        if col in row.index:
            add_numeric_features(f, col, to_list(row[col]))
    for col in RETAIL_SEQ_CATEGORICAL_COLS:
        if col in row.index:
            add_category_features(f, col, to_list(row[col]))

    received = f.get("regular_points_received_sum", 0.0) + f.get("express_points_received_sum", 0.0)
    spent = f.get("regular_points_spent_sum", 0.0) + f.get("express_points_spent_sum", 0.0)
    f["total_points_received"] = received
    f["total_points_spent"] = spent
    f["points_balance_ratio"] = received / (spent + 1e-8)
    tx_count = max(f["transaction_count"], 1)
    f["products_per_transaction"] = f.get("product_id_count", 0) / tx_count
    f["brands_per_transaction"] = f.get("brand_id_count", 0) / tx_count
    return f


def build_feature_frame(df: pd.DataFrame, dataset: str) -> pd.DataFrame:
    if dataset == "age":
        records = [extract_age_features(row) for _, row in df.iterrows()]
    elif dataset == "retail":
        records = [extract_retail_features(row) for _, row in df.iterrows()]
    else:
        raise ValueError("dataset должен быть 'age' или 'retail'")
    features = pd.DataFrame(records, index=df.index)
    return features.replace([np.inf, -np.inf], np.nan)


def save_split(df: pd.DataFrame, dataset: str, split: str, output_dir: str):
    target = AGE_TARGET if dataset == "age" else RETAIL_TARGET
    ids = df["client_id"].reset_index(drop=True) if "client_id" in df else pd.Series(df.index, name="client_id")
    y = df[target].reset_index(drop=True) if target in df.columns else None

    X = build_feature_frame(df.reset_index(drop=True), dataset).reset_index(drop=True)
    out = X.copy()
    out.insert(0, "client_id", ids.astype(str))
    if y is not None:
        out[target] = y
    path = os.path.join(output_dir, f"{dataset}_{split}_features.parquet")
    out.to_parquet(path, index=False)
    print(f"Saved {path}: shape={out.shape}")
    return path


def process_dataset(name, train_path, test_path, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    target = AGE_TARGET if name == "age" else RETAIL_TARGET

    if name == "age":
        required_columns = ["client_id", target, *AGE_SEQUENCE_COLS]
        batch_size = 128
    elif name == "retail":
        required_columns = [
            "client_id", target, "gender", "_seq_len",
            "first_issue_date", "first_redeem_date",
            "_last_transaction_datetime",
            "transaction_id", "transaction_datetime",
            *RETAIL_SEQ_NUMERIC_COLS,
            *RETAIL_SEQ_CATEGORICAL_COLS,
        ]
        batch_size = 32
    else:
        raise ValueError(f"Unknown dataset: {name}")

    for split, path in (("train", train_path), ("test", test_path)):
        if not path:
            raise ValueError(f"Не указан путь для {name} {split}")

        output_path = os.path.join(
            output_dir, f"{name}_{split}_features.parquet"
        )
        print(f"\nProcessing {name} {split}: {path}")
        parquet_file = pq.ParquetFile(path)

        available = set(parquet_file.schema_arrow.names)
        print(f"\n=== SOURCE SCHEMA: {path} ===")
        print("Columns count:", len(available))
        print("Columns:", sorted(available))

        print("\n=== REQUIRED BUT MISSING ===")
        print(sorted(set(required_columns) - available))

        print("================================\n")
        columns = [c for c in required_columns if c in available]
        print("Selected columns:", len(columns))
        print("Selected:", columns)

        if "client_id" not in columns:
            raise ValueError(f"В {path} отсутствует обязательный client_id")

        writer = None
        arrow_schema = None
        rows_written = 0

        try:
            for batch_num, record_batch in enumerate(
                parquet_file.iter_batches(
                    batch_size=batch_size,
                    columns=columns,
                    use_threads=False,
                ),
                start=1,
            ):
                df = record_batch.to_pandas().reset_index(drop=True)

                ids = df["client_id"].astype("string").fillna("__MISSING__")

                if target in df.columns:
                    if name == "retail":
                        y = pd.to_numeric(df[target], errors="coerce").astype("float64")
                    else:
                        y = df[target].astype("string")
                else:
                    y = None

                features = build_feature_frame(df, name).reset_index(drop=True)
                output = features.copy()
                output.insert(0, "client_id", ids.reset_index(drop=True))

                if y is not None:
                    output[target] = y.reset_index(drop=True)

                table = pa.Table.from_pandas(output, preserve_index=False)

                if writer is None:
                    arrow_schema = table.schema
                    writer = pq.ParquetWriter(
                        output_path,
                        arrow_schema,
                        compression="snappy",
                    )
                else:
                    table = align_table_to_schema(table, arrow_schema)

                writer.write_table(table)
                rows_written += len(output)

                if batch_num == 1 or batch_num % 100 == 0:
                    print(
                        f"  batches={batch_num}, rows_written={rows_written}"
                    )

                del df, features, output, table, record_batch
                gc.collect()

            if writer is None:
                raise ValueError(f"Входной parquet пуст: {path}")

            print(
                f"Saved {output_path}: "
                f"rows={rows_written}, columns={len(arrow_schema)}"
            )

        finally:
            if writer is not None:
                writer.close()
            del parquet_file
            gc.collect()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["age", "retail", "all"], default="all")
    parser.add_argument("--age-train")
    parser.add_argument("--age-test")
    parser.add_argument("--retail-train")
    parser.add_argument("--retail-test")
    parser.add_argument("--output-dir", default="./features")
    args = parser.parse_args()

    if args.dataset in ("age", "all"):
        if not args.age_train or not args.age_test:
            parser.error("Для Age укажите --age-train и --age-test")
        process_dataset("age", args.age_train, args.age_test, args.output_dir)
    if args.dataset in ("retail", "all"):
        if not args.retail_train or not args.retail_test:
            parser.error("Для RetailX5 укажите --retail-train и --retail-test")
        process_dataset("retail", args.retail_train, args.retail_test, args.output_dir)


if __name__ == "__main__":
    main()
