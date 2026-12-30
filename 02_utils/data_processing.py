import random
from pathlib import Path

import numpy as np
import pandas as pd

from config import (
    DATA_DIR,
    EVALUATION_SALES_PATH,
    EVALUATION_STORES,
    OOS_PROBABILITY_CUTOFF,
    PRODUCTS_PER_STORE,
    PRODUCT_SAMPLE_SEED,
    SELL_PRICES_PATH,
    VALIDATION_SALES_PATH,
)


def estimate_oos_features(sales, probability_cutoff):
    """Calculate zero-run probabilities and an out-of-sequence sales flag.

    Args:
        sales: Weekly sales values indexed by observation order.
        probability_cutoff: Maximum probability of a zero run that is still flagged.

    Returns:
        A tuple containing the overall zero-sale proportion, each observation's
        probability of its current zero run, and binary OOS flags.
    """
    # Identify every weekly zero and divide the series into consecutive runs.
    zero_sales = sales.eq(0)
    p_zero = float(zero_sales.mean())
    run_id = zero_sales.ne(zero_sales.shift(fill_value=False)).cumsum()
    # Estimate whether a run reaches the cutoff-probability threshold.
    run_length = zero_sales.groupby(run_id).transform("sum")
    run_probability = (p_zero ** run_length).where(zero_sales)
    oos_flag = (
        zero_sales & (run_probability < probability_cutoff)
    ).astype(int)
    return p_zero, run_probability, oos_flag


def load_sales_rows(combinations, sales_path=None):
    """Stream the sales file and return only rows for requested item-store pairs.

    Args:
        combinations: Iterable of ``(item_id, store_id)`` pairs to select.
        sales_path: Optional sales CSV path; defaults to the validation file.

    Returns:
        A dictionary keyed by item-store pair, each value being one sales CSV row.
    """
    selected = set(combinations)
    sales_rows = {}
    source_path = sales_path or VALIDATION_SALES_PATH
    # Stream the large sales table so only matching rows are retained.
    for chunk in pd.read_csv(
        source_path,
        usecols=lambda column: column in {"item_id", "store_id"} or column.startswith("d_"),
        chunksize=1000,
    ):
        matches = chunk.loc[
            [
                (item_id, store_id) in selected
                for item_id, store_id in zip(chunk["item_id"], chunk["store_id"])
            ]
        ]
        for _, row in matches.iterrows():
            key = (row["item_id"], row["store_id"])
            if key in sales_rows:
                raise ValueError(f"Duplicate sales rows found for {key[0]} at {key[1]}.")
            sales_rows[key] = row
        if len(sales_rows) == len(selected):
            break

    missing = selected.difference(sales_rows)
    if missing:
        raise ValueError(f"No sales rows found for: {sorted(missing)}")
    return sales_rows


def load_product_store_combinations(sales_path=None):
    """Return every distinct item-store pair in a sales file, in file order."""
    source_path = sales_path or EVALUATION_SALES_PATH
    combinations = []
    seen = set()
    for chunk in pd.read_csv(
        source_path,
        usecols=["item_id", "store_id"],
        dtype={"item_id": str, "store_id": str},
        chunksize=100_000,
    ):
        for item_id, store_id in chunk.itertuples(index=False, name=None):
            combination = (item_id, store_id)
            if combination in seen:
                raise ValueError(
                    f"Duplicate sales rows found for {item_id} at {store_id}."
                )
            seen.add(combination)
            combinations.append(combination)
    if not combinations:
        raise ValueError(f"No product-store rows found in {source_path}.")
    return combinations


def select_common_product_sample(
    combinations,
    stores,
    products_per_store,
    seed,
):
    """Select the same deterministic sample of products from each requested store."""
    stores = tuple(stores)
    if not stores or len(set(stores)) != len(stores):
        raise ValueError("Configure distinct stores for product sampling.")
    if products_per_store < 1:
        raise ValueError("products_per_store must be a positive integer.")

    products_by_store = {
        store_id: {
            item_id
            for item_id, pair_store in combinations
            if pair_store == store_id
        }
        for store_id in stores
    }
    missing_stores = [
        store_id for store_id, products in products_by_store.items() if not products
    ]
    if missing_stores:
        raise ValueError(
            f"No products were found for configured stores: {missing_stores}."
        )
    common_products = set.intersection(*products_by_store.values())
    if len(common_products) < products_per_store:
        raise ValueError(
            f"Only {len(common_products)} products are present in every selected "
            f"store; {products_per_store} are required."
        )

    selected_products = sorted(
        random.Random(seed).sample(sorted(common_products), products_per_store)
    )
    return [
        (item_id, store_id)
        for store_id in stores
        for item_id in selected_products
    ]


def load_configured_product_sample():
    """Load the configured deterministic sample shared by every workflow."""
    combinations = load_product_store_combinations(EVALUATION_SALES_PATH)
    return select_common_product_sample(
        combinations,
        EVALUATION_STORES,
        PRODUCTS_PER_STORE,
        PRODUCT_SAMPLE_SEED,
    )


def iter_evaluation_row_batches(chunksize=1_000):
    """Yield matching validation/evaluation sales chunks after schema checks."""
    if chunksize < 1:
        raise ValueError("chunksize must be a positive integer.")
    validation_reader = pd.read_csv(
        VALIDATION_SALES_PATH,
        chunksize=chunksize,
    )
    evaluation_reader = pd.read_csv(
        EVALUATION_SALES_PATH,
        chunksize=chunksize,
    )
    try:
        while True:
            validation_chunk = next(validation_reader, None)
            evaluation_chunk = next(evaluation_reader, None)
            if validation_chunk is None or evaluation_chunk is None:
                if validation_chunk is not evaluation_chunk:
                    raise ValueError(
                        "Validation and evaluation sales files have different "
                        "numbers of product-store rows."
                    )
                break

            if len(validation_chunk) != len(evaluation_chunk):
                raise ValueError(
                    "Validation and evaluation sales chunks have different row counts."
                )
            validation_keys = validation_chunk[["item_id", "store_id"]].to_numpy()
            evaluation_keys = evaluation_chunk[["item_id", "store_id"]].to_numpy()
            if not np.array_equal(validation_keys, evaluation_keys):
                mismatch = np.flatnonzero(
                    np.any(validation_keys != evaluation_keys, axis=1)
                )[0]
                raise ValueError(
                    "Validation and evaluation rows are not aligned at chunk row "
                    f"{mismatch}: {tuple(validation_keys[mismatch])} != "
                    f"{tuple(evaluation_keys[mismatch])}."
                )

            validation_days = [
                column
                for column in validation_chunk.columns
                if column.startswith("d_")
            ]
            missing_days = set(validation_days).difference(evaluation_chunk.columns)
            if missing_days:
                raise ValueError(
                    "Evaluation data is missing validation days: "
                    f"{sorted(missing_days)[:3]}"
                )
            yield validation_chunk, evaluation_chunk
    finally:
        validation_reader.close()
        evaluation_reader.close()


def validate_evaluation_prefix(validation_row, evaluation_row):
    """Verify one evaluation row preserves the corresponding validation history."""
    validation_days = [
        column
        for column in validation_row.index
        if column.startswith("d_")
    ]
    missing_days = set(validation_days).difference(evaluation_row.index)
    combination = (validation_row["item_id"], validation_row["store_id"])
    if missing_days:
        raise ValueError(
            f"Evaluation data is missing validation days for {combination}: "
            f"{sorted(missing_days)[:3]}"
        )
    validation_values = validation_row[validation_days].to_numpy(dtype=float)
    evaluation_values = evaluation_row[validation_days].to_numpy(dtype=float)
    if not np.array_equal(validation_values, evaluation_values):
        raise ValueError(
            "Validation history differs from the evaluation-file prefix for "
            f"{combination}."
        )


def load_prices(combinations):
    """Stream weekly selling prices and group them by item-store pair.

    Args:
        combinations: Iterable of ``(item_id, store_id)`` pairs to select.

    Returns:
        A dictionary mapping each item-store pair to its weekly price table.
    """
    selected = set(combinations)
    price_chunks = {combination: [] for combination in selected}
    # Collect price history in chunks for only the selected item-store pairs.
    for chunk in pd.read_csv(
        SELL_PRICES_PATH,
        usecols=["store_id", "item_id", "wm_yr_wk", "sell_price"],
        chunksize=100_000,
    ):
        matches = chunk.loc[
            [
                (item_id, store_id) in selected
                for item_id, store_id in zip(chunk["item_id"], chunk["store_id"])
            ]
        ]
        for (item_id, store_id), group in matches.groupby(["item_id", "store_id"]):
            price_chunks[(item_id, store_id)].append(
                group[["wm_yr_wk", "sell_price"]]
            )

    prices = {}
    for combination, chunks in price_chunks.items():
        if not chunks:
            prices[combination] = pd.DataFrame(
                columns=["wm_yr_wk", "sell_price"]
            )
            continue
        item_prices = pd.concat(chunks, ignore_index=True)
        prices[combination] = item_prices
    return prices


def prepare_weekly_sales(sales_row, prices, calendar, item_id, store_id):
    """Convert a daily sales row into a post-first-sale weekly sales table.

    Args:
        sales_row: One sales training row containing daily ``d_*`` columns.
        prices: Weekly price rows for this item-store pair.
        calendar: Mapping of day IDs to dates and M5 week numbers.
        item_id: Item identifier used in validation messages.
        store_id: Store identifier used in validation messages.

    Returns:
        Weekly rows with ``week``, ``sales``, and ``price`` columns.
    """
    day_columns = [column for column in sales_row.index if column.startswith("d_")]
    # Expand the one wide sales row into a day-level table.
    daily_sales = pd.DataFrame(
        {
            "d": day_columns,
            "sales": sales_row[day_columns].to_numpy(dtype=float),
        }
    ).merge(
        calendar,
        on="d",
        how="left",
        validate="many_to_one",
    )
    if daily_sales["wm_yr_wk"].isna().any():
        raise ValueError(f"Some daily sales could not be calendar-matched for {item_id} at {store_id}.")

    # Sum days into calendar weeks and attach the matching selling price.
    weekly_sales = (
        daily_sales.groupby("wm_yr_wk", as_index=False)
        .agg(week=("date", "min"), sales=("sales", "sum"))
    )
    df_weekly = weekly_sales.merge(
        prices.rename(columns={"sell_price": "price"}),
        on="wm_yr_wk",
        how="left",
        validate="one_to_one",
    )
    df_weekly = (
        df_weekly[["week", "sales", "price"]]
        .sort_values("week")
        .reset_index(drop=True)
    )

    # Remove the leading period before the first positive sale.
    first_sale = df_weekly.index[df_weekly["sales"] > 0]
    if first_sale.empty:
        raise ValueError(f"No positive sales found for {item_id} at {store_id}.")
    return df_weekly.loc[first_sale[0]:].reset_index(drop=True)


def add_oos_features(df_weekly):
    """Append out-of-sequence probability and flag columns to weekly data.

    Args:
        df_weekly: Weekly table containing a ``sales`` column.

    Returns:
        A copy of the table with ``zero_run_probability`` and ``oos_flag`` added.
    """
    df_weekly = df_weekly.copy()
    _, run_probability, oos_flag = estimate_oos_features(
        df_weekly["sales"],
        OOS_PROBABILITY_CUTOFF,
    )
    df_weekly["zero_run_probability"] = run_probability
    df_weekly["oos_flag"] = oos_flag
    return df_weekly


def load_calendar():
    """Load the day-to-date and retail-week calendar mapping."""
    calendar = pd.read_csv(
        DATA_DIR / "calendar.csv",
        usecols=["d", "date", "wm_yr_wk"],
    )
    calendar["date"] = pd.to_datetime(calendar["date"])
    return calendar


def load_evaluation_rows(combinations):
    """Load evaluation sales and verify the shared validation history."""
    validation_rows = load_sales_rows(combinations, VALIDATION_SALES_PATH)
    evaluation_rows = load_sales_rows(combinations, EVALUATION_SALES_PATH)
    for combination, validation_row in validation_rows.items():
        validate_evaluation_prefix(validation_row, evaluation_rows[combination])
    return evaluation_rows
