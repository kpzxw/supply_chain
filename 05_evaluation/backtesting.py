import json
import time
import warnings
from contextlib import ExitStack, contextmanager

import numpy as np
import pandas as pd

from config import (
    DATA_DIR,
    DEFAULT_LEAD_TIME_WEEKS,
    DEFAULT_TARGET_SERVICE_LEVEL,
    EVALUATION_METRIC,
    EVALUATION_STORES,
    EVALUATION_WEEKS,
    EXECUTION_SUMMARY_PATH,
    FAILED_PRODUCTS_PATH,
    FORECASTING_RESULTS_PATH,
    HORIZON_WEEKS,
    INVENTORY_RESULTS_PATH,
    MODEL_WINNER_KEY,
    MODEL_SELECTION_RESULTS_PATH,
    MODEL_SELECTION_WEEKS,
    PRODUCT_SAMPLE_SEED,
    PRODUCTS_PER_STORE,
    REPORT_PATH,
    RESULTS_DIR,
    REVIEW_PERIOD_WEEKS,
    ROLL_STEP_WEEKS,
    SERVICE_LEVEL_TARGETS,
)
from forecasting.metrics import (
    SUPPORTED_EVALUATION_METRICS,
    score_candidates,
)
from forecasting.model_selection import run_forecasting_workflow
from forecasting.models import build_candidates, predict_candidate
from inventory.optimization import (
    estimate_protection_error_sigma,
)
from inventory.policies import load_product_settings, resolve_order_constraints
from inventory.simulation import simulate_inventory
from reporting.report_generator import build_aggregated_html_report
from utils.data_processing import (
    add_oos_features,
    iter_evaluation_row_batches,
    load_calendar,
    load_prices,
    load_product_store_combinations,
    prepare_weekly_sales,
    select_common_product_sample,
    validate_evaluation_prefix,
)
from utils.rolling_windows import resolve_rolling_window


@contextmanager
def _track_time(timings, stage):
    started = time.perf_counter()
    try:
        yield
    finally:
        timings[stage] = timings.get(stage, 0.0) + time.perf_counter() - started


def score_selected_forecast(
    candidate,
    weekly_data,
    evaluation_start,
    include_records=False,
):
    """Measure the selected model on rolling origins in the evaluation window.

    Args:
        candidate: Model configuration selected on the prior window.
        weekly_data: Full weekly evaluation-file series.
        evaluation_start: First weekly row in the evaluation window.

    Returns:
        A dictionary containing bias, MAD, MAPE, and WMAPE.
    """
    records = []
    roll_index = 0
    for origin in range(
        evaluation_start,
        len(weekly_data),
        ROLL_STEP_WEEKS,
    ):
        future = weekly_data.iloc[
            origin : origin + HORIZON_WEEKS
        ].copy()
        if len(future) != HORIZON_WEEKS:
            continue
        train = weekly_data.iloc[:origin].copy()
        predictions = predict_candidate(candidate, train, future)
        if len(predictions) != len(future) or not np.isfinite(predictions).all():
            raise ValueError(
                f"Invalid evaluation forecast from {candidate['candidate_id']}."
            )
        for step, (index, prediction) in enumerate(
            zip(future.index, predictions),
            start=1,
        ):
            records.append(
                {
                    "candidate_id": candidate["candidate_id"],
                    "roll_index": roll_index,
                    "horizon": step,
                    "week": weekly_data.loc[index, "week"].strftime("%Y-%m-%d"),
                    "actual": float(weekly_data.loc[index, "sales"]),
                    "forecast": float(prediction),
                }
            )
        roll_index += 1

    if not records:
        raise ValueError("The evaluation period has no complete forecast horizons.")
    forecast_records = pd.DataFrame(records)
    metrics = score_candidates(forecast_records, "WMAPE").iloc[0]
    score = {
        "evaluation_forecast_AVG_BIAS": float(metrics["AVG_BIAS"]),
        "evaluation_forecast_MAD": float(metrics["MAD"]),
        "evaluation_forecast_MAPE_pct": float(metrics["MAPE_pct"]),
        "evaluation_forecast_WMAPE_pct": float(metrics["WMAPE_pct"]),
    }
    if include_records:
        return score, forecast_records
    return score


def run_product_experiments(
    evaluation_row,
    prices,
    calendar,
    settings,
    item_id,
    store_id,
    forecast_example_callback=None,
    product_overview_callback=None,
    stage_timers=None,
    failure_step_callback=None,
):
    """Select models and score service-level inventory scenarios per product-store."""
    if stage_timers is None:
        stage_timers = {}

    def set_failure_step(step):
        if failure_step_callback is not None:
            failure_step_callback(step)

    daily_columns = [
        column
        for column in evaluation_row.index
        if column.startswith("d_")
    ]
    set_failure_step("Prepare weekly sales and features")
    with _track_time(stage_timers, "data_preparation_seconds"):
        weekly_data = prepare_weekly_sales(
            evaluation_row,
            prices,
            calendar,
            item_id,
            store_id,
        )
        weekly_data = add_oos_features(weekly_data)
    sales = weekly_data["sales"].astype(float)
    average_demand = float(sales.mean())
    demand_std = float(sales.std(ddof=0))
    data_overview = {
        "item_id": item_id,
        "store_id": store_id,
        "daily_observations": len(daily_columns),
        "missing_sales_values": int(evaluation_row[daily_columns].isna().sum()),
        "usable_weeks": len(weekly_data),
        "first_week": weekly_data["week"].iloc[0].strftime("%Y-%m-%d"),
        "last_week": weekly_data["week"].iloc[-1].strftime("%Y-%m-%d"),
        "average_weekly_demand": average_demand,
        "weekly_demand_std": demand_std,
        "demand_cv": (
            demand_std / average_demand if average_demand > 0 else np.nan
        ),
        "zero_demand_week_share": float(sales.eq(0).mean()),
        "missing_prices": int(weekly_data["price"].isna().sum()),
    }
    if product_overview_callback is not None:
        product_overview_callback(data_overview)
    set_failure_step("Validate prices and usable history")
    if weekly_data["price"].isna().any():
        raise ValueError(f"Missing prices found for {item_id} at {store_id}.")
    set_failure_step("Validate configured history and evaluation windows")
    selection_window_weeks, selection_origin_count = resolve_rolling_window(
        MODEL_SELECTION_WEEKS,
        HORIZON_WEEKS,
        ROLL_STEP_WEEKS,
        "MODEL_SELECTION_WEEKS",
    )
    evaluation_window_weeks, evaluation_origin_count = resolve_rolling_window(
        EVALUATION_WEEKS,
        HORIZON_WEEKS,
        ROLL_STEP_WEEKS,
        "EVALUATION_WEEKS",
    )
    minimum_history = selection_window_weeks + evaluation_window_weeks
    if len(weekly_data) <= minimum_history:
        raise ValueError(
            f"Analysis cannot be run for {item_id} at {store_id}: the configured "
            f"windows need {minimum_history} weeks plus training history, but "
            f"only {len(weekly_data)} usable weeks are available."
        )

    evaluation_start = len(weekly_data) - evaluation_window_weeks
    selection_data = weekly_data.iloc[:evaluation_start].copy()
    selection_start_index = len(selection_data) - selection_window_weeks
    if selection_start_index < 1:
        raise ValueError(
            f"Analysis cannot be run for {item_id} at {store_id}: no training "
            "weeks remain before the configured model-selection window."
        )
    data_overview.update(
        {
            "training_weeks": selection_start_index,
            "training_start": weekly_data["week"].iloc[0].strftime("%Y-%m-%d"),
            "training_end": weekly_data["week"].iloc[
                selection_start_index - 1
            ].strftime("%Y-%m-%d"),
            "selection_start": weekly_data["week"].iloc[
                selection_start_index
            ].strftime("%Y-%m-%d"),
            "selection_end": weekly_data["week"].iloc[
                evaluation_start - 1
            ].strftime("%Y-%m-%d"),
            "evaluation_start": weekly_data["week"].iloc[
                evaluation_start
            ].strftime("%Y-%m-%d"),
            "evaluation_end": weekly_data["week"].iloc[-1].strftime("%Y-%m-%d"),
            "selection_window_requested_weeks": MODEL_SELECTION_WEEKS,
            "selection_window_weeks": selection_window_weeks,
            "selection_rolling_origins": selection_origin_count,
            "evaluation_window_requested_weeks": EVALUATION_WEEKS,
            "evaluation_window_weeks": evaluation_window_weeks,
            "evaluation_rolling_origins": evaluation_origin_count,
        }
    )

    lead_time = settings.get("lead_time_weeks", DEFAULT_LEAD_TIME_WEEKS)
    protection_weeks = lead_time + REVIEW_PERIOD_WEEKS
    minimum_order_quantity, order_multiple = resolve_order_constraints(
        settings,
        selection_data["sales"],
    )
    with _track_time(stage_timers, "forecast_selection_seconds"):
        set_failure_step("Build eligible forecasting candidates")
        candidate_grid = {
            candidate["candidate_id"]: candidate
            for candidate in build_candidates(selection_start_index)
        }
    results = []
    primary_forecast_example = None

    for metric in EVALUATION_METRIC:
        set_failure_step(f"Select forecasting model ({metric})")
        with _track_time(stage_timers, "forecast_selection_seconds"):
            selection_result = run_forecasting_workflow(
                selection_data,
                item_id,
                store_id,
                evaluation_metric=metric,
                test_weeks=selection_window_weeks,
            )
        selected_id = selection_result[MODEL_WINNER_KEY]
        if selected_id not in candidate_grid:
            raise ValueError(
                f"Selected model {selected_id!r} is not eligible for "
                f"{item_id} at {store_id}."
            )
        candidate = candidate_grid[selected_id]
        include_forecast_records = (
            metric == EVALUATION_METRIC[0]
            and forecast_example_callback is not None
        )
        with _track_time(stage_timers, "evaluation_seconds"):
            scored_forecast = score_selected_forecast(
                candidate,
                weekly_data,
                evaluation_start,
                include_records=include_forecast_records,
            )
        if include_forecast_records:
            forecast_metrics, forecast_records = scored_forecast
            primary_forecast_example = {
                "item_id": item_id,
                "store_id": store_id,
                "selected_model": candidate["candidate_id"],
                "forecast_error": forecast_metrics[
                    f"evaluation_forecast_{EVALUATION_METRIC[0]}_pct"
                ]
                if EVALUATION_METRIC[0] in {"MAPE", "WMAPE"}
                else forecast_metrics[
                    f"evaluation_forecast_{EVALUATION_METRIC[0]}"
                ],
                "average_weekly_demand": average_demand,
                "records": forecast_records,
            }
        else:
            forecast_metrics = scored_forecast
        set_failure_step(f"Estimate forecast error sigma ({metric})")
        with _track_time(stage_timers, "inventory_simulation_seconds"):
            initial_sigma, historical_errors = estimate_protection_error_sigma(
                candidate,
                selection_data,
                protection_weeks,
                predict_candidate,
                selection_weeks=selection_window_weeks,
            )

        for target in SERVICE_LEVEL_TARGETS:
            set_failure_step(
                f"Simulate inventory ({metric}, {target:.0%} service target)"
            )
            full_simulation_weeks = (
                selection_window_weeks + evaluation_window_weeks
            )
            with _track_time(stage_timers, "evaluation_seconds"):
                evaluation_details, evaluation_summary = simulate_inventory(
                    candidate,
                    weekly_data,
                    selection_start_index,
                    full_simulation_weeks,
                    lead_time,
                    initial_sigma,
                    historical_errors,
                    target,
                    item_id,
                    store_id,
                    predict_candidate,
                    minimum_order_quantity=minimum_order_quantity,
                    order_multiple=order_multiple,
                    scored_window_start=selection_window_weeks,
                )
            scored_details = [
                row for row in evaluation_details if row["is_scored_week"]
            ]
            evaluation_summary["average_inventory_level"] = (
                float(np.mean([row["ending_inventory"] for row in scored_details]))
                if scored_details
                else np.nan
            )
            evaluation_summary["stockout_count"] = sum(
                row["unmet_demand"] > 0 for row in scored_details
            )
            evaluation_summary["evaluation_metric"] = metric
            evaluation_summary["selected_model_parameters_json"] = json.dumps(
                candidate["params"],
                sort_keys=True,
            )
            evaluation_summary["model_selection_metric_value"] = selection_result[
                "optimized_selected_metric_value"
            ]
            evaluation_summary["exhaustive_selected_model"] = selection_result[
                "exhaustive_best_model"
            ]
            evaluation_summary["exhaustive_metric_value"] = selection_result[
                "exhaustive_selected_metric_value"
            ]
            evaluation_summary["model_selection_rolling_origins"] = selection_result[
                "rolling_origins"
            ]
            evaluation_summary["eligible_candidate_count"] = selection_result[
                "eligible_candidate_count"
            ]
            evaluation_summary["protection_period_weeks"] = protection_weeks
            evaluation_summary["initial_protection_error_sigma"] = initial_sigma
            evaluation_summary.update(
                {
                    "average_weekly_demand": average_demand,
                    "weekly_demand_std": demand_std,
                    "demand_cv": data_overview["demand_cv"],
                    "zero_demand_week_share": data_overview[
                        "zero_demand_week_share"
                    ],
                    "usable_weeks": len(weekly_data),
                }
            )
            evaluation_summary.update(forecast_metrics)
            results.append(evaluation_summary)

    if primary_forecast_example is not None:
        set_failure_step("Finalize forecast example")
        forecast_example_callback(primary_forecast_example)
    return results, data_overview


def build_aggregate_results(results):
    """Aggregate product-level evaluation costs and demand-weighted fill rates."""
    frame = pd.DataFrame(results)
    if frame.empty:
        return pd.DataFrame(
            columns=[
                "evaluation_metric",
                "target_service_level",
                "total_cost",
                "holding_cost",
                "stockout_cost",
                "purchase_cost",
                "total_demand",
                "unmet_units",
                "achieved_service_level",
            ]
        )
    grouped = frame.groupby(
        ["evaluation_metric", "target_service_level"],
        as_index=False,
    ).agg(
        total_cost=("total_cost", "sum"),
        holding_cost=("holding_cost", "sum"),
        stockout_cost=("stockout_cost", "sum"),
        purchase_cost=("purchase_cost", "sum"),
        total_demand=("total_demand", "sum"),
        unmet_units=("unmet_units", "sum"),
    )
    grouped["achieved_service_level"] = np.where(
        grouped["total_demand"] == 0,
        1.0,
        1.0 - grouped["unmet_units"] / grouped["total_demand"],
    )
    return grouped


def build_evaluation_highlight(aggregate):
    """Select the configured primary-metric scenario at the default target."""
    target = min(
        SERVICE_LEVEL_TARGETS,
        key=lambda value: abs(value - DEFAULT_TARGET_SERVICE_LEVEL),
    )
    primary = aggregate.loc[
        aggregate["evaluation_metric"].eq(EVALUATION_METRIC[0])
        & np.isclose(aggregate["target_service_level"], target)
    ]
    if primary.empty:
        raise ValueError("No aggregate row exists for the primary target scenario.")
    selected = primary.iloc[0]
    return {
        "evaluation_metric": selected["evaluation_metric"],
        "target_service_level": float(selected["target_service_level"]),
        "achieved_service_level": float(selected["achieved_service_level"]),
        "total_cost": float(selected["total_cost"]),
    }


def _read_csv_if_present(path, columns):
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame(columns=columns)
    available = pd.read_csv(path, nrows=0).columns
    selected = [column for column in columns if column in available]
    return pd.read_csv(path, usecols=selected).reindex(columns=columns)


def run_evaluation():
    """Evaluate every product-store pair in configured stores and export results."""
    run_started = time.perf_counter()
    selection_window_weeks, selection_origin_count = resolve_rolling_window(
        MODEL_SELECTION_WEEKS,
        HORIZON_WEEKS,
        ROLL_STEP_WEEKS,
        "MODEL_SELECTION_WEEKS",
    )
    evaluation_window_weeks, evaluation_origin_count = resolve_rolling_window(
        EVALUATION_WEEKS,
        HORIZON_WEEKS,
        ROLL_STEP_WEEKS,
        "EVALUATION_WEEKS",
    )
    for name, requested, effective, origin_count in (
        (
            "MODEL_SELECTION_WEEKS",
            MODEL_SELECTION_WEEKS,
            selection_window_weeks,
            selection_origin_count,
        ),
        (
            "EVALUATION_WEEKS",
            EVALUATION_WEEKS,
            evaluation_window_weeks,
            evaluation_origin_count,
        ),
    ):
        if requested != effective:
            warnings.warn(
                f"{name}={requested} does not align with the "
                f"{HORIZON_WEEKS}-week horizon and {ROLL_STEP_WEEKS}-week "
                f"step; the latest {effective} weeks will be evaluated "
                f"({origin_count} rolling origins).",
                UserWarning,
                stacklevel=2,
            )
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

    input_started = time.perf_counter()
    if not EVALUATION_STORES:
        raise ValueError("Configure at least one evaluation store.")
    if len(set(EVALUATION_STORES)) != len(EVALUATION_STORES):
        raise ValueError("EVALUATION_STORES contains duplicates.")
    all_combinations = load_product_store_combinations()
    available_stores = {store_id for _, store_id in all_combinations}
    unknown_stores = set(EVALUATION_STORES).difference(available_stores)
    if unknown_stores:
        raise ValueError(
            f"Configured evaluation stores are absent from the sales data: "
            f"{sorted(unknown_stores)}."
        )
    combinations = select_common_product_sample(
        all_combinations,
        EVALUATION_STORES,
        PRODUCTS_PER_STORE,
        PRODUCT_SAMPLE_SEED,
    )
    selected_combinations = set(combinations)
    total_products = len(combinations)
    print(
        f"Found {total_products:,} product-store series from "
        f"{PRODUCTS_PER_STORE} sampled products in "
        f"{', '.join(EVALUATION_STORES)}."
    )
    calendar = load_calendar()
    prices = load_prices(combinations)
    product_settings = load_product_settings()
    stage_totals = {
        "input_loading_seconds": time.perf_counter() - input_started,
        "data_preparation_seconds": 0.0,
        "forecast_selection_seconds": 0.0,
        "inventory_simulation_seconds": 0.0,
        "evaluation_seconds": 0.0,
        "result_export_seconds": 0.0,
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    execution_columns = [
        "item_id",
        "store_id",
        "status",
        "failure_step",
        "error_type",
        "error_message",
        "daily_observations",
        "missing_sales_values",
        "usable_weeks",
        "selection_window_requested_weeks",
        "selection_window_weeks",
        "selection_rolling_origins",
        "evaluation_window_requested_weeks",
        "evaluation_window_weeks",
        "evaluation_rolling_origins",
        "average_weekly_demand",
        "weekly_demand_std",
        "demand_cv",
        "zero_demand_week_share",
        "missing_prices",
        "training_start",
        "training_end",
        "selection_start",
        "selection_end",
        "evaluation_start",
        "evaluation_end",
        "data_preparation_seconds",
        "forecast_selection_seconds",
        "inventory_simulation_seconds",
        "evaluation_seconds",
        "result_export_seconds",
    ]
    model_columns = [
        "item_id",
        "store_id",
        "evaluation_metric",
        "selected_model",
        "selected_model_family",
        "selected_model_parameters_json",
        "model_selection_metric_value",
        "exhaustive_selected_model",
        "exhaustive_metric_value",
        "model_selection_rolling_origins",
        "eligible_candidate_count",
    ]
    forecast_columns = model_columns + [
        "evaluation_forecast_WMAPE_pct",
        "evaluation_forecast_MAPE_pct",
        "evaluation_forecast_MAD",
        "evaluation_forecast_AVG_BIAS",
        "average_weekly_demand",
        "weekly_demand_std",
        "demand_cv",
        "zero_demand_week_share",
        "usable_weeks",
    ]
    forecast_written = False
    inventory_written = False
    model_selection_written = False
    example_forecasts = {}

    def retain_example(example):
        error = example["forecast_error"]
        if not np.isfinite(error):
            return
        rank_value = abs(error) if EVALUATION_METRIC[0] == "AVG_BIAS" else error
        candidate = dict(example, rank_value=rank_value)
        best = example_forecasts.get("best")
        worst = example_forecasts.get("worst")
        if best is None or rank_value < best["rank_value"]:
            example_forecasts["best"] = candidate
        if worst is None or rank_value > worst["rank_value"]:
            example_forecasts["worst"] = candidate

    with ExitStack() as stack:
        forecast_file = stack.enter_context(
            FORECASTING_RESULTS_PATH.open("w", encoding="utf-8", newline="")
        )
        inventory_file = stack.enter_context(
            INVENTORY_RESULTS_PATH.open("w", encoding="utf-8", newline="")
        )
        model_selection_file = stack.enter_context(
            MODEL_SELECTION_RESULTS_PATH.open("w", encoding="utf-8", newline="")
        )
        execution_file = stack.enter_context(
            EXECUTION_SUMMARY_PATH.open("w", encoding="utf-8", newline="")
        )
        failed_file = stack.enter_context(
            FAILED_PRODUCTS_PATH.open("w", encoding="utf-8", newline="")
        )
        pd.DataFrame(columns=execution_columns).to_csv(
            execution_file,
            index=False,
        )
        failure_columns = [
            "item_id",
            "store_id",
            "status",
            "failure_step",
            "error_type",
            "error_message",
        ]
        pd.DataFrame(columns=failure_columns).to_csv(failed_file, index=False)
        execution_file.flush()
        failed_file.flush()

        processed = 0
        success_count = 0
        failed_count = 0
        skipped_count = 0
        forecast_rows_written = 0
        inventory_rows_written = 0
        model_selection_rows_written = 0
        expected_scenarios = (
            len(EVALUATION_METRIC) * len(SERVICE_LEVEL_TARGETS)
        )

        for validation_chunk, evaluation_chunk in iter_evaluation_row_batches():
            for row_index in range(len(evaluation_chunk)):
                validation_row = validation_chunk.iloc[row_index]
                evaluation_row = evaluation_chunk.iloc[row_index]
                item_id = evaluation_row["item_id"]
                store_id = evaluation_row["store_id"]
                combination = (item_id, store_id)
                if combination not in selected_combinations:
                    continue
                processed += 1
                product_results = []
                product_overview = None
                product_context = {
                    "overview": None,
                    "failure_step": "Validate evaluation data prefix",
                }
                product_timers = {
                    "data_preparation_seconds": 0.0,
                    "forecast_selection_seconds": 0.0,
                    "inventory_simulation_seconds": 0.0,
                    "evaluation_seconds": 0.0,
                    "result_export_seconds": 0.0,
                }
                error_type = ""
                error_message = ""
                status = "success"

                def capture_product_overview(overview):
                    product_context["overview"] = overview

                def capture_product_step(step):
                    product_context["failure_step"] = step

                try:
                    with _track_time(
                        product_timers,
                        "data_preparation_seconds",
                    ):
                        validate_evaluation_prefix(
                            validation_row,
                            evaluation_row,
                        )
                    product_context["failure_step"] = (
                        "Run product forecasting and inventory evaluation"
                    )
                    product_results, product_overview = run_product_experiments(
                        evaluation_row,
                        prices.get(
                            combination,
                            pd.DataFrame(
                                columns=["wm_yr_wk", "sell_price"]
                            ),
                        ),
                        calendar,
                        product_settings.get(combination, {}),
                        item_id,
                        store_id,
                        forecast_example_callback=retain_example,
                        product_overview_callback=capture_product_overview,
                        stage_timers=product_timers,
                        failure_step_callback=capture_product_step,
                    )
                    if not product_results:
                        status = "skipped"
                        product_context["failure_step"] = (
                            "Validate usable history and configured windows"
                        )
                        usable_weeks = (
                            product_overview.get("usable_weeks", 0)
                            if product_overview
                            else 0
                        )
                        error_message = (
                            f"Insufficient usable history ({usable_weeks} weeks); "
                            f"the configured workflow requires more than "
                            f"{selection_window_weeks + evaluation_window_weeks} "
                            "weeks."
                        )
                    elif len(product_results) != expected_scenarios:
                        product_context["failure_step"] = (
                            "Validate product result scenarios"
                        )
                        raise ValueError(
                            f"Expected {expected_scenarios} scenarios, got "
                            f"{len(product_results)}."
                        )
                    elif len(
                        pd.DataFrame(product_results)[
                            ["evaluation_metric", "target_service_level"]
                        ].drop_duplicates()
                    ) != expected_scenarios:
                        product_context["failure_step"] = (
                            "Validate unique metric/service scenarios"
                        )
                        raise ValueError(
                            "Product results do not contain the selected metric/"
                            "service-target scenarios exactly once."
                        )
                    elif len(
                        pd.DataFrame(product_results).drop_duplicates(
                            ["item_id", "store_id", "evaluation_metric"]
                        )
                    ) != len(EVALUATION_METRIC):
                        product_context["failure_step"] = (
                            "Validate unique forecast selections"
                        )
                        raise ValueError(
                            "Product results do not contain one selection for each "
                            "configured forecasting metric."
                        )
                    elif set(forecast_columns).difference(product_results[0]):
                        product_context["failure_step"] = (
                            "Validate forecast export columns"
                        )
                        raise ValueError(
                            "Product results are missing forecast export fields: "
                            f"{sorted(set(forecast_columns).difference(product_results[0]))}."
                        )
                except Exception as error:
                    status = "failed"
                    failure_step = product_context["failure_step"]
                    error_type = type(error).__name__
                    error_message = str(error)
                    product_results = []
                    product_overview = product_context["overview"]
                    print(
                        f"Product {processed:,}/{total_products:,} failed "
                        f"({item_id}, {store_id}) at {failure_step}: "
                        f"{error_type}: "
                        f"{error_message[:240]}"
                    )

                for stage in (
                    "data_preparation_seconds",
                    "forecast_selection_seconds",
                    "inventory_simulation_seconds",
                    "evaluation_seconds",
                ):
                    stage_totals[stage] += product_timers[stage]

                export_started = time.perf_counter()
                if status == "success":
                    success_count += 1
                    product_frame = pd.DataFrame(product_results)
                    forecast_frame = product_frame.drop_duplicates(
                        ["item_id", "store_id", "evaluation_metric"]
                    ).loc[:, forecast_columns]
                    forecast_frame.to_csv(
                        forecast_file,
                        index=False,
                        header=not forecast_written,
                    )
                    forecast_written = True
                    forecast_rows_written += len(forecast_frame)
                    product_frame.to_csv(
                        inventory_file,
                        index=False,
                        header=not inventory_written,
                    )
                    inventory_written = True
                    inventory_rows_written += len(product_frame)
                    forecast_frame.loc[:, model_columns].to_csv(
                        model_selection_file,
                        index=False,
                        header=not model_selection_written,
                    )
                    model_selection_written = True
                    model_selection_rows_written += len(forecast_frame)
                elif status == "skipped":
                    skipped_count += 1
                else:
                    failed_count += 1
                    pd.DataFrame(
                        [
                            {
                                "item_id": item_id,
                                "store_id": store_id,
                                "status": status,
                                "failure_step": failure_step,
                                "error_type": error_type,
                                "error_message": error_message,
                            }
                        ],
                        columns=failure_columns,
                    ).to_csv(failed_file, index=False, header=False)
                product_timers["result_export_seconds"] = (
                    time.perf_counter() - export_started
                )
                stage_totals["result_export_seconds"] += (
                    product_timers["result_export_seconds"]
                )

                execution_row = {
                    column: np.nan for column in execution_columns
                }
                execution_row.update(
                    {
                        "item_id": item_id,
                        "store_id": store_id,
                        "status": status,
                        "failure_step": (
                            failure_step if status == "failed" else ""
                        ),
                        "error_type": error_type,
                        "error_message": error_message,
                    }
                )
                execution_row.update(product_timers)
                if product_overview is not None:
                    execution_row.update(product_overview)
                pd.DataFrame([execution_row], columns=execution_columns).to_csv(
                    execution_file,
                    index=False,
                    header=False,
                )

                if processed % 25 == 0 or processed == total_products:
                    print(
                        f"Processing product {processed:,} / "
                        f"{total_products:,} ({status}; "
                        f"{success_count:,} succeeded, {failed_count:,} failed, "
                        f"{skipped_count:,} skipped)"
                    )

    if processed != total_products:
        raise RuntimeError(
            f"Processed {processed} rows, but discovered {total_products} products."
        )
    if success_count == 0:
        raise ValueError(
            "Analysis cannot be run: no product-store series had enough usable "
            "history for the configured selection and evaluation windows."
        )
    expected_forecast_rows = success_count * len(EVALUATION_METRIC)
    expected_inventory_rows = (
        success_count
        * len(EVALUATION_METRIC)
        * len(SERVICE_LEVEL_TARGETS)
    )
    if (
        forecast_rows_written != expected_forecast_rows
        or model_selection_rows_written != expected_forecast_rows
        or inventory_rows_written != expected_inventory_rows
    ):
        raise RuntimeError(
            "Product-level export counts do not match successfully processed "
            "series: "
            f"forecast={forecast_rows_written}/{expected_forecast_rows}, "
            f"model_selection={model_selection_rows_written}/"
            f"{expected_forecast_rows}, "
            f"inventory={inventory_rows_written}/{expected_inventory_rows}."
        )
    for path, written, columns in (
        (
            FORECASTING_RESULTS_PATH,
            forecast_written,
            ["item_id", "store_id", "evaluation_metric"],
        ),
        (
            INVENTORY_RESULTS_PATH,
            inventory_written,
            ["item_id", "store_id", "evaluation_metric", "target_service_level"],
        ),
        (
            MODEL_SELECTION_RESULTS_PATH,
            model_selection_written,
            ["item_id", "store_id", "evaluation_metric"],
        ),
    ):
        if not written:
            pd.DataFrame(columns=columns).to_csv(path, index=False)

    report_data_started = time.perf_counter()
    execution_summary = pd.read_csv(EXECUTION_SUMMARY_PATH)
    if len(execution_summary) != total_products:
        raise RuntimeError(
            f"Execution summary has {len(execution_summary)} rows for "
            f"{total_products} discovered series."
        )
    forecasting_results = _read_csv_if_present(
        FORECASTING_RESULTS_PATH,
        [
            "item_id",
            "store_id",
            "evaluation_metric",
            "selected_model",
            "selected_model_family",
            "selected_model_parameters_json",
            "model_selection_metric_value",
            "exhaustive_selected_model",
            "exhaustive_metric_value",
            "model_selection_rolling_origins",
            "eligible_candidate_count",
            "evaluation_forecast_WMAPE_pct",
            "evaluation_forecast_MAPE_pct",
            "evaluation_forecast_MAD",
            "evaluation_forecast_AVG_BIAS",
            "average_weekly_demand",
            "weekly_demand_std",
            "demand_cv",
            "zero_demand_week_share",
        ],
    )
    model_selection_results = _read_csv_if_present(
        MODEL_SELECTION_RESULTS_PATH,
        [
            "item_id",
            "store_id",
            "evaluation_metric",
            "selected_model",
            "selected_model_family",
            "selected_model_parameters_json",
            "model_selection_metric_value",
            "exhaustive_selected_model",
            "exhaustive_metric_value",
            "model_selection_rolling_origins",
            "eligible_candidate_count",
        ],
    )
    inventory_results = _read_csv_if_present(
        INVENTORY_RESULTS_PATH,
        [
            "item_id",
            "store_id",
            "evaluation_metric",
            "target_service_level",
            "selected_model",
            "selected_model_family",
            "z_value",
            "minimum_order_quantity",
            "order_multiple",
            "achieved_service_level",
            "total_demand",
            "unmet_units",
            "holding_cost",
            "stockout_cost",
            "purchase_cost",
            "total_cost",
            "average_inventory_level",
            "stockout_count",
            "average_weekly_demand",
            "weekly_demand_std",
            "demand_cv",
            "zero_demand_week_share",
            "evaluation_forecast_WMAPE_pct",
            "evaluation_forecast_MAPE_pct",
            "evaluation_forecast_MAD",
            "evaluation_forecast_AVG_BIAS",
        ],
    )
    aggregate = build_aggregate_results(inventory_results.to_dict("records"))
    stage_totals["report_data_seconds"] = (
        time.perf_counter() - report_data_started
    )
    timing_summary = dict(stage_totals)
    timing_summary["report_render_seconds"] = "__REPORT_RENDER_SECONDS__"
    timing_summary["elapsed_seconds"] = "__ELAPSED_SECONDS__"
    report_render_started = time.perf_counter()
    report_html = build_aggregated_html_report(
        forecasting_results,
        inventory_results,
        model_selection_results,
        execution_summary,
        example_forecasts,
        timing_summary,
    )
    report_render_seconds = time.perf_counter() - report_render_started
    elapsed_seconds = time.perf_counter() - run_started
    report_html = report_html.replace(
        "__REPORT_RENDER_SECONDS__",
        f"{report_render_seconds:.2f} s",
    ).replace(
        "__ELAPSED_SECONDS__",
        f"{elapsed_seconds:.2f} s",
    )
    REPORT_PATH.write_text(report_html, encoding="utf-8")

    legacy_output_dir = DATA_DIR / "supply_chain_outputs" / "evaluation_trial"
    legacy_outputs = (
        "evaluation_scenarios.csv",
        "evaluation_aggregate.csv",
        "evaluation_policy_configs.json",
        "evaluation_weekly_details.csv",
        "total_cost_by_service_target.png",
        "target_vs_achieved_service.png",
        "total_cost_by_forecast_metric.png",
        "evaluation_report.html",
    )
    for filename in legacy_outputs:
        legacy_path = legacy_output_dir / filename
        if legacy_path.exists():
            legacy_path.unlink()
    if legacy_output_dir.exists() and not any(legacy_output_dir.iterdir()):
        legacy_output_dir.rmdir()

    print(
        f"Evaluation finished: {success_count:,} succeeded, "
        f"{failed_count:,} failed, {skipped_count:,} skipped."
    )
    print(f"Product-level results and report saved under {RESULTS_DIR}")
    if failed_count or skipped_count:
        raise RuntimeError(
            f"Evaluation is incomplete: {failed_count} failed and "
            f"{skipped_count} skipped product-store series. See "
            f"{REPORT_PATH} for failed steps, plus {FAILED_PRODUCTS_PATH} "
            f"and {EXECUTION_SUMMARY_PATH} for details."
        )
    return inventory_results, aggregate


def main():
    """Run the final backtest and generate its HTML report."""
    return run_evaluation()
