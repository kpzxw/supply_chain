"""Compare forecasting candidates and select model parameters for each series."""

import warnings
from math import ceil

import pandas as pd

from config import (
    EVALUATION_METRIC,
    FORECAST_SUMMARY_PATH,
    HORIZON_WEEKS,
    OUTPUT_DIR,
    RACE_KEEP_FRACTION,
    RACE_MIN_CANDIDATES,
    RACE_ROLLS_PER_STAGE,
    ROLL_STEP_WEEKS,
    TEST_WEEKS,
)
from forecasting.cross_validation import evaluate_origins
from forecasting.metrics import (
    SUPPORTED_EVALUATION_METRICS,
    score_candidates,
)
from forecasting.models import build_candidates, predict_candidate
from utils.data_processing import (
    add_oos_features,
    load_calendar,
    load_prices,
    load_configured_product_sample,
    load_sales_rows,
    prepare_weekly_sales,
)
from utils.rolling_windows import rolling_window_plan, resolve_rolling_window


def run_forecasting_workflow(
    df_weekly,
    item_id,
    store_id,
    evaluation_metric=EVALUATION_METRIC[0],
    test_weeks=TEST_WEEKS,
):
    """Run rolling-origin evaluation and candidate racing for one series.

    Args:
        df_weekly: Prepared weekly table with ``week``, ``sales``, and ``price``.
        item_id: Item identifier used for errors and result fields.
        store_id: Store identifier used for errors and result fields.
        evaluation_metric: Metric used to rank model candidates.
        test_weeks: Rolling-origin evaluation window, in weekly observations.

    Returns:
        A result dictionary comparing exhaustive and racing model selections.
    """
    if evaluation_metric not in {"AVG_BIAS", "MAD", "MAPE", "WMAPE"}:
        raise ValueError(
            "evaluation_metric must be one of: AVG_BIAS, MAD, MAPE, WMAPE."
        )

    effective_test_weeks, origins = rolling_window_plan(
        len(df_weekly),
        test_weeks,
        HORIZON_WEEKS,
        ROLL_STEP_WEEKS,
        "test_weeks",
    )
    if effective_test_weeks != test_weeks:
        warnings.warn(
            f"test_weeks={test_weeks} does not align with the "
            f"{HORIZON_WEEKS}-week horizon and {ROLL_STEP_WEEKS}-week step; "
            f"the latest {effective_test_weeks} weeks will be evaluated "
            f"({len(origins)} rolling origins).",
            UserWarning,
            stacklevel=2,
        )
    if df_weekly["price"].isna().any():
        raise ValueError(f"Missing prices found for {item_id} at {store_id}.")

    first_origin = origins[0]
    candidates = build_candidates(first_origin)
    if not candidates:
        raise ValueError(
            f"No forecast candidates have enough training data for {item_id} at {store_id}."
        )

    def evaluate(search_candidates, roll_indices):
        return evaluate_origins(
            df_weekly,
            origins,
            search_candidates,
            roll_indices,
            predict_candidate,
            item_id,
            store_id,
        )

    all_roll_indices = list(range(len(origins)))
    # Exhaustive reference pass: fit every candidate at every forecast origin.
    df_exhaustive_forecasts = pd.DataFrame(
        evaluate(candidates, all_roll_indices)
    )
    df_exhaustive_metrics = score_candidates(
        df_exhaustive_forecasts,
        evaluation_metric,
    )

    active_candidates = candidates.copy()
    racing_records = []
    optimized_fit_count = 0
    # Racing pass: evaluate all candidates only for the current stage.
    for stage_start in range(0, len(origins), RACE_ROLLS_PER_STAGE):
        stage_end = min(stage_start + RACE_ROLLS_PER_STAGE, len(origins))
        stage_roll_indices = list(range(stage_start, stage_end))
        optimized_fit_count += len(active_candidates) * len(stage_roll_indices)
        racing_records.extend(
            evaluate(active_candidates, stage_roll_indices)
        )
        active_ids = {
            candidate["candidate_id"] for candidate in active_candidates
        }
        completed = pd.DataFrame(racing_records)
        completed = completed.loc[completed["candidate_id"].isin(active_ids)]
        stage_scores = score_candidates(completed, evaluation_metric)

        # Retain a fraction of the strongest candidates for later stages.
        if stage_end < len(origins) and len(active_candidates) > RACE_MIN_CANDIDATES:
            keep_count = max(
                RACE_MIN_CANDIDATES,
                ceil(len(active_candidates) * RACE_KEEP_FRACTION),
            )
            kept_ids = set(stage_scores.head(keep_count)["candidate_id"])
            active_candidates = [
                candidate
                for candidate in active_candidates
                if candidate["candidate_id"] in kept_ids
            ]

    finalist_ids = {
        candidate["candidate_id"] for candidate in active_candidates
    }
    # Restrict racing forecasts to finalists before producing its final metrics.
    df_racing_forecasts = pd.DataFrame(racing_records)
    df_racing_forecasts = df_racing_forecasts.loc[
        df_racing_forecasts["candidate_id"].isin(finalist_ids)
    ].copy()
    df_racing_metrics = score_candidates(
        df_racing_forecasts,
        evaluation_metric,
    )

    exhaustive_winner = df_exhaustive_metrics.iloc[0]
    optimized_winner = df_racing_metrics.iloc[0]
    selected_metric_column = {
        "AVG_BIAS": "AVG_BIAS",
        "MAD": "MAD",
        "MAPE": "MAPE_pct",
        "WMAPE": "WMAPE_pct",
    }[evaluation_metric]
    # Compare fit cost against the exhaustive baseline.
    exhaustive_fit_count = len(candidates) * len(origins)
    fits_saved = exhaustive_fit_count - optimized_fit_count

    return {
        "item_id": item_id,
        "store_id": store_id,
        "evaluation_metric": evaluation_metric,
        "exhaustive_best_model": exhaustive_winner["candidate_id"],
        "exhaustive_selected_metric_value": float(
            exhaustive_winner[selected_metric_column]
        ),
        "exhaustive_AVG_BIAS": float(exhaustive_winner["AVG_BIAS"]),
        "exhaustive_MAD": float(exhaustive_winner["MAD"]),
        "exhaustive_MAPE_pct": float(exhaustive_winner["MAPE_pct"]),
        "exhaustive_WMAPE_pct": float(exhaustive_winner["WMAPE_pct"]),
        "optimized_best_model": optimized_winner["candidate_id"],
        "optimized_selected_metric_value": float(
            optimized_winner[selected_metric_column]
        ),
        "optimized_AVG_BIAS": float(optimized_winner["AVG_BIAS"]),
        "optimized_MAD": float(optimized_winner["MAD"]),
        "optimized_MAPE_pct": float(optimized_winner["MAPE_pct"]),
        "optimized_WMAPE_pct": float(optimized_winner["WMAPE_pct"]),
        "same_best_model": (
            exhaustive_winner["candidate_id"]
            == optimized_winner["candidate_id"]
        ),
        "rolling_origins": len(origins),
        "requested_test_weeks": test_weeks,
        "effective_test_weeks": effective_test_weeks,
        "horizon_weeks": HORIZON_WEEKS,
        "eligible_candidate_count": len(candidates),
        "exhaustive_candidate_origin_fits": exhaustive_fit_count,
        "optimized_candidate_origin_fits": optimized_fit_count,
        "fits_saved": fits_saved,
        "fits_saved_pct": 100 * fits_saved / exhaustive_fit_count,
    }


def main():
    """Load inputs, process each configured product-store pair, and save summary results."""
    combinations = load_configured_product_sample()
    if not combinations:
        raise ValueError("Configure at least one product-store combination.")
    if (
        not EVALUATION_METRIC
        or len(set(EVALUATION_METRIC)) != len(EVALUATION_METRIC)
        or not set(EVALUATION_METRIC).issubset(
            SUPPORTED_EVALUATION_METRICS
        )
    ):
        raise ValueError(
            "EVALUATION_METRIC must contain distinct available metric names: "
            f"{', '.join(SUPPORTED_EVALUATION_METRICS)}."
        )

    effective_test_weeks, _ = resolve_rolling_window(
        TEST_WEEKS,
        HORIZON_WEEKS,
        ROLL_STEP_WEEKS,
        "TEST_WEEKS",
    )
    calendar = load_calendar()
    sales_rows = load_sales_rows(combinations)
    prices = load_prices(combinations)

    results = []
    for item_id, store_id in combinations:
        df_weekly = prepare_weekly_sales(
            sales_rows[(item_id, store_id)],
            prices[(item_id, store_id)],
            calendar,
            item_id,
            store_id,
        )
        df_weekly = add_oos_features(df_weekly)
        if len(df_weekly) <= effective_test_weeks:
            print(
                f"Skipping {item_id} at {store_id}: {len(df_weekly)} usable weeks; "
                f"at least {effective_test_weeks + 1} are required."
            )
            continue
        for metric in EVALUATION_METRIC:
            results.append(
                run_forecasting_workflow(
                    df_weekly,
                    item_id,
                    store_id,
                    evaluation_metric=metric,
                )
            )

    if not results:
        raise ValueError(
            "Analysis cannot be run: no product-store series have enough "
            "training history for the configured rolling window."
        )
    df_results = pd.DataFrame(results)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df_results.to_csv(FORECAST_SUMMARY_PATH, index=False)
    print(df_results.to_string(index=False))
    return df_results
