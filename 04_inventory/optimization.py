import json

import numpy as np
import pandas as pd

from config import (
    ANNUAL_HOLDING_COST_RATE,
    DEFAULT_LEAD_TIME_WEEKS,
    DEFAULT_TARGET_SERVICE_LEVEL,
    EVALUATION_METRIC,
    HORIZON_WEEKS,
    INVENTORY_DETAIL_PATH,
    INVENTORY_POLICY_PATH,
    INVENTORY_SUMMARY_PATH,
    MODEL_WINNER_KEY,
    OUTPUT_DIR,
    ROLL_STEP_WEEKS,
    REVIEW_PERIOD_WEEKS,
    SERVICE_LEVEL_METRIC,
    TARGET_SERVICE_LEVEL_METRIC,
    STOCKOUT_PENALTY_MULTIPLIER,
    TEST_WEEKS,
    WEEKLY_HOLDING_COST_RATE,
)
from forecasting.model_selection import run_forecasting_workflow
from forecasting.metrics import SUPPORTED_EVALUATION_METRICS
from forecasting.models import build_candidates, predict_candidate
from inventory.policies import (
    load_product_settings,
    resolve_order_constraints,
    service_level_z,
)
from inventory.simulation import forecast_protection_demand, simulate_inventory
from utils.data_processing import (
    add_oos_features,
    load_calendar,
    load_configured_product_sample,
    load_prices,
    load_sales_rows,
    prepare_weekly_sales,
)
from utils.rolling_windows import rolling_window_plan, resolve_rolling_window


def estimate_protection_error_sigma(
    candidate,
    weekly_data,
    protection_weeks,
    predict_candidate,
    selection_weeks=TEST_WEEKS,
):
    """Estimate protection-period forecast-error standard deviation.

    Uses rolling-origin errors from the latest test window, which is also the
    inventory simulation window.

    Args:
        candidate: Selected model configuration.
        weekly_data: Full weekly history for this product-store pair.
        protection_weeks: Lead time plus review period, in weeks.
        predict_candidate: Forecast callable supplied by the forecasting layer.
        selection_weeks: Number of recent weekly origins used to estimate errors.

    Returns:
        Sample standard deviation of cumulative protection-period forecast errors.
    """
    _, origins = rolling_window_plan(
        len(weekly_data),
        selection_weeks,
        protection_weeks,
        ROLL_STEP_WEEKS,
        "selection_weeks for protection-error estimation",
    )
    if len(origins) < 2:
        raise ValueError(
            "Analysis cannot be run: at least two rolling protection-period "
            "origins are required to estimate inventory safety stock."
        )
    errors = []
    for origin in origins:
        forecast = forecast_protection_demand(
            candidate,
            weekly_data,
            origin,
            origin,
            protection_weeks,
            predict_candidate,
        )
        actual = float(
            weekly_data.iloc[origin : origin + protection_weeks]["sales"].sum()
        )
        errors.append(actual - forecast)

    if len(errors) < 2:
        raise ValueError(
            "At least two rolling protection-period errors are required to estimate sigma."
        )
    sigma = float(np.std(errors, ddof=1))
    if not np.isfinite(sigma):
        raise ValueError("Could not estimate a finite protection-period error sigma.")
    return sigma, errors


def run_product_store(
    sales_row,
    prices,
    calendar,
    item_id,
    store_id,
    product_settings,
    evaluation_metric=EVALUATION_METRIC[0],
):
    """Select a model and simulate its service-level inventory policy."""
    weekly_data = prepare_weekly_sales(
        sales_row,
        prices,
        calendar,
        item_id,
        store_id,
    )
    weekly_data = add_oos_features(weekly_data)
    if weekly_data["price"].isna().any():
        raise ValueError(f"Missing prices found for {item_id} at {store_id}.")
    simulation_weeks, _ = resolve_rolling_window(
        TEST_WEEKS,
        HORIZON_WEEKS,
        ROLL_STEP_WEEKS,
        "TEST_WEEKS",
    )
    if len(weekly_data) <= simulation_weeks:
        print(
            f"Skipping {item_id} at {store_id}: {len(weekly_data)} usable weeks; "
            f"at least {simulation_weeks + 1} are required."
        )
        return None

    simulation_start = len(weekly_data) - simulation_weeks
    selection_result = run_forecasting_workflow(
        weekly_data,
        item_id,
        store_id,
        evaluation_metric=evaluation_metric,
    )
    selected_id = selection_result[MODEL_WINNER_KEY]
    candidates = {
        candidate["candidate_id"]: candidate
        for candidate in build_candidates(simulation_start)
    }
    if selected_id not in candidates:
        raise ValueError(f"Selected model {selected_id!r} is not in the candidate grid.")
    candidate = candidates[selected_id]

    settings = product_settings.get((item_id, store_id), {})
    lead_time = settings.get("lead_time_weeks", DEFAULT_LEAD_TIME_WEEKS)
    if lead_time < 1:
        raise ValueError("Lead time must be at least one week.")
    target_service_level = settings.get(
        "target_service_level",
        DEFAULT_TARGET_SERVICE_LEVEL,
    )
    if not 0 < target_service_level < 1:
        raise ValueError(
            f"Target service level for {item_id} at {store_id} must be in (0, 1)."
        )
    z_value = service_level_z(target_service_level)
    protection_weeks = lead_time + REVIEW_PERIOD_WEEKS
    minimum_order_quantity, order_multiple = resolve_order_constraints(
        settings,
        weekly_data.iloc[:simulation_start]["sales"],
    )
    initial_sigma, historical_errors = estimate_protection_error_sigma(
        candidate,
        weekly_data,
        protection_weeks,
        predict_candidate,
    )

    details, summary = simulate_inventory(
        candidate,
        weekly_data,
        simulation_start,
        simulation_weeks,
        lead_time,
        initial_sigma,
        historical_errors,
        target_service_level,
        item_id,
        store_id,
        predict_candidate,
        minimum_order_quantity=minimum_order_quantity,
        order_multiple=order_multiple,
    )
    summary["evaluation_metric"] = selection_result["evaluation_metric"]
    summary["model_selection_metric"] = selection_result["evaluation_metric"]
    summary["model_selection_period_weeks"] = simulation_weeks
    summary["model_selection_metric_value"] = selection_result[
        "optimized_selected_metric_value"
    ]
    summary["initial_protection_error_sigma"] = initial_sigma
    for detail in details:
        detail["evaluation_metric"] = selection_result["evaluation_metric"]

    policy_config = {
        "item_id": item_id,
        "store_id": store_id,
        "model": {
            "candidate_id": candidate["candidate_id"],
            "family": candidate["model"],
            "parameters": candidate["params"],
            "selection_metric": selection_result["evaluation_metric"],
            "selection_metric_value": selection_result[
                "optimized_selected_metric_value"
            ],
            "selection_window_weeks": simulation_weeks,
            "forecast_horizon_weeks": HORIZON_WEEKS,
            "rolling_step_weeks": ROLL_STEP_WEEKS,
        },
        "inventory_policy": {
            "lead_time_weeks": lead_time,
            "review_period_weeks": REVIEW_PERIOD_WEEKS,
            "protection_period_weeks": protection_weeks,
            "target_service_level": target_service_level,
            "target_service_level_metric": TARGET_SERVICE_LEVEL_METRIC,
            "z_value": z_value,
            "service_level_metric": SERVICE_LEVEL_METRIC,
            "achieved_service_level": summary["achieved_service_level"],
            "minimum_order_quantity": minimum_order_quantity,
            "order_multiple": order_multiple,
            "initial_protection_error_sigma": initial_sigma,
            "simulation_window_weeks": simulation_weeks,
            "stockout_policy": "lost_sales",
            "purchase_cost_basis": "sell_price",
            "stockout_penalty_basis": "sell_price",
            "stockout_penalty_multiplier": STOCKOUT_PENALTY_MULTIPLIER,
            "annual_holding_cost_rate": ANNUAL_HOLDING_COST_RATE,
            "weekly_holding_cost_rate": WEEKLY_HOLDING_COST_RATE,
        },
    }
    return details, [summary], policy_config


def main():
    """Load M5 data, run each inventory backtest, and save both result tables."""
    simulation_weeks, _ = resolve_rolling_window(
        TEST_WEEKS,
        HORIZON_WEEKS,
        ROLL_STEP_WEEKS,
        "TEST_WEEKS",
    )
    if REVIEW_PERIOD_WEEKS < 1:
        raise ValueError("REVIEW_PERIOD_WEEKS must be at least one.")
    if DEFAULT_LEAD_TIME_WEEKS < 1:
        raise ValueError("DEFAULT_LEAD_TIME_WEEKS must be at least one.")
    if not 0 < DEFAULT_TARGET_SERVICE_LEVEL < 1:
        raise ValueError("DEFAULT_TARGET_SERVICE_LEVEL must be in (0, 1).")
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

    calendar = load_calendar()
    sales_rows = load_sales_rows(combinations)
    prices = load_prices(combinations)
    product_settings = load_product_settings()

    all_details = []
    all_summaries = []
    policy_configs = []
    for item_id, store_id in combinations:
        for metric in EVALUATION_METRIC:
            result = run_product_store(
                sales_rows[(item_id, store_id)],
                prices[(item_id, store_id)],
                calendar,
                item_id,
                store_id,
                product_settings,
                evaluation_metric=metric,
            )
            if result is None:
                continue
            details, summaries, policy_config = result
            all_details.extend(details)
            all_summaries.extend(summaries)
            policy_configs.append(policy_config)

    if not all_summaries:
        raise ValueError(
            "Analysis cannot be run: no product-store series have enough "
            f"history for the {simulation_weeks}-week simulation window."
        )

    summary_frame = pd.DataFrame(all_summaries)
    detail_frame = pd.DataFrame(all_details)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    summary_frame.to_csv(INVENTORY_SUMMARY_PATH, index=False)
    detail_frame.to_csv(INVENTORY_DETAIL_PATH, index=False)
    with INVENTORY_POLICY_PATH.open("w", encoding="utf-8") as policy_file:
        json.dump(policy_configs, policy_file, indent=2)
    print(summary_frame.to_string(index=False))
    print(f"Inventory policy results saved to {INVENTORY_SUMMARY_PATH}")
    print(f"Weekly inventory details saved to {INVENTORY_DETAIL_PATH}")
    print(f"Selected model and policy settings saved to {INVENTORY_POLICY_PATH}")
    return summary_frame, detail_frame
