"""Backtest inventory policies on the same latest weeks used for model selection.

Products with no training observation before the test period are excluded.
"""

from math import ceil
from pathlib import Path
import json
import runpy

import numpy as np
import pandas as pd


FORECAST_SCRIPT = Path(__file__).with_name("forecast")
FORECASTER = runpy.run_path(str(FORECAST_SCRIPT))
DATA_DIR = FORECASTER["DATA_DIR"]
OUTPUT_DIR = FORECASTER["OUTPUT_DIR"]
PRODUCT_STORE_COMBINATIONS = FORECASTER["PRODUCT_STORE_COMBINATIONS"]

# Use the same latest test window for model selection and inventory simulation.
SIMULATION_WEEKS = FORECASTER["TEST_WEEKS"]
# Use the winner from the racing search in forecast.py.
MODEL_WINNER_KEY = "optimized_best_model"
# Monthly review cadence, represented in whole weeks.
REVIEW_PERIOD_WEEKS = 4
# Product-store overrides come from lead_times.csv when present.
# Optional settings are lead_time_weeks and target_service_level.
LEAD_TIME_DATA_PATH = DATA_DIR / "lead_times.csv"
DEFAULT_LEAD_TIME_WEEKS = 6
# A product-store target may override this fallback in lead_times.csv.
DEFAULT_TARGET_SERVICE_LEVEL = 0.95
SERVICE_LEVEL_METRIC = "fill_rate"
# Purchase cost is the selling price; stockout penalty is a multiple of that price.
STOCKOUT_PENALTY_MULTIPLIER = 2.0
# Opening inventory starts at the forecast-only protection demand (k=0).
OPENING_STOCK_K = 0.0
# Annual carrying cost as a fraction of current unit price.
ANNUAL_HOLDING_COST_RATE = 0.10
WEEKS_PER_YEAR = 52
WEEKLY_HOLDING_COST_RATE = ANNUAL_HOLDING_COST_RATE / WEEKS_PER_YEAR
# Candidate safety-stock multipliers: start, stop, and step, inclusive.
K_START = 0.0
K_STOP = 4.0
K_STEP = 0.1
# Output files for the k cost curve and week-by-week inventory trajectories.
INVENTORY_SUMMARY_PATH = OUTPUT_DIR / "inventory_k_search_summary.csv"
INVENTORY_DETAIL_PATH = OUTPUT_DIR / "inventory_weekly_detail.csv"
POLICY_CONFIG_PATH = OUTPUT_DIR / "inventory_policy_config.json"


def load_product_settings():
    """Load optional product-store lead times and service-level targets.

    Returns:
        A dictionary keyed by item-store pair, with any supplied settings.
    """
    if not LEAD_TIME_DATA_PATH.exists():
        return {}

    columns = pd.read_csv(LEAD_TIME_DATA_PATH, nrows=0).columns
    available_columns = ["item_id", "store_id"]
    if "lead_time_weeks" in columns:
        available_columns.append("lead_time_weeks")
    if "target_service_level" in columns:
        available_columns.append("target_service_level")
    if len(available_columns) == 2:
        raise ValueError(
            "lead_times.csv must include lead_time_weeks or target_service_level."
        )
    lead_time_rows = pd.read_csv(
        LEAD_TIME_DATA_PATH,
        usecols=available_columns,
    )
    if lead_time_rows.duplicated(["item_id", "store_id"]).any():
        raise ValueError("lead_times.csv contains duplicate product-store rows.")
    if "lead_time_weeks" in lead_time_rows:
        lead_time_rows["lead_time_weeks"] = pd.to_numeric(
            lead_time_rows["lead_time_weeks"],
            errors="raise",
        )
        values = lead_time_rows["lead_time_weeks"].dropna()
        if (values < 1).any() or (values % 1 != 0).any():
            raise ValueError("Lead times must be positive whole numbers of weeks.")
    if "target_service_level" in lead_time_rows:
        service_levels = pd.to_numeric(
            lead_time_rows["target_service_level"],
            errors="raise",
        )
        provided_service_levels = service_levels.dropna()
        if (
            (provided_service_levels <= 0).any()
            or (provided_service_levels > 1).any()
        ):
            raise ValueError(
                "Target service levels must be proportions greater than 0 and at most 1."
            )
        lead_time_rows["target_service_level"] = service_levels

    settings = {}
    for row in lead_time_rows.itertuples(index=False):
        product_settings = {}
        if (
            "lead_time_weeks" in lead_time_rows
            and pd.notna(row.lead_time_weeks)
        ):
            product_settings["lead_time_weeks"] = int(row.lead_time_weeks)
        if (
            "target_service_level" in lead_time_rows
            and pd.notna(row.target_service_level)
        ):
            product_settings["target_service_level"] = float(
                row.target_service_level
            )
        settings[(row.item_id, row.store_id)] = product_settings
    return settings


def make_k_values():
    """Create the configured inclusive grid of safety-stock multipliers."""
    if K_START < 0 or K_STEP <= 0 or K_STOP < K_START:
        raise ValueError(
            "K_START must be nonnegative, K_STEP positive, and K_STOP >= K_START."
        )
    count = int(round((K_STOP - K_START) / K_STEP))
    values = K_START + np.arange(count + 1, dtype=float) * K_STEP
    if not np.isclose(values[-1], K_STOP):
        raise ValueError("K_STOP must be reachable from K_START using K_STEP.")
    return np.round(values, 10)


def forecast_protection_demand(candidate, weekly_data, train_end, start, horizon):
    """Forecast demand for one protection period using the selected candidate.

    Args:
        candidate: Selected model configuration from the forecasting workflow.
        weekly_data: Weekly sales and price history for the product-store pair.
        train_end: Exclusive row index of the history available to the model.
        start: First row index in the forecast period.
        horizon: Number of weeks in the protection period.

    Returns:
        The summed nonnegative demand forecast over the protection period.
    """
    train = weekly_data.iloc[:train_end].copy()
    future_prices = weekly_data.iloc[start : start + horizon]["price"].tolist()
    if not future_prices:
        future_prices = [float(weekly_data["price"].iloc[-1])]
    if len(future_prices) < horizon:
        future_prices.extend([future_prices[-1]] * (horizon - len(future_prices)))
    future = pd.DataFrame({"price": future_prices})
    predictions = FORECASTER["predict_candidate"](candidate, train, future)
    if len(predictions) != horizon or not np.isfinite(predictions).all():
        raise ValueError("Selected model returned an invalid protection-period forecast.")
    return float(np.sum(predictions))


def estimate_protection_error_sigma(candidate, weekly_data, protection_weeks):
    """Estimate protection-period forecast-error standard deviation.

    Uses rolling-origin errors from the latest test window, which is also the
    inventory simulation window.

    Args:
        candidate: Selected model configuration.
        weekly_data: Full weekly history for this product-store pair.
        protection_weeks: Lead time plus review period, in weeks.

    Returns:
        Sample standard deviation of cumulative protection-period forecast errors.
    """
    selection_weeks = FORECASTER["TEST_WEEKS"]
    step = FORECASTER["ROLL_STEP_WEEKS"]
    first_origin = len(weekly_data) - selection_weeks
    errors = []
    for origin in range(first_origin, len(weekly_data) - protection_weeks + 1, step):
        forecast = forecast_protection_demand(
            candidate,
            weekly_data,
            origin,
            origin,
            protection_weeks,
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


def simulate_inventory(
    candidate,
    weekly_data,
    simulation_start,
    simulation_weeks,
    lead_time_weeks,
    initial_sigma,
    historical_errors,
    target_service_level,
    k_value,
    item_id,
    store_id,
    scored_window_start=0,
):
    """Simulate weekly lost-sales inventory with periodic order-up-to reviews.

    Opening stock is shared by every candidate k and uses OPENING_STOCK_K.
    New orders use the requested k and arrive after the lead time.

    Args:
        candidate: Selected model configuration.
        weekly_data: Full prepared weekly history.
        simulation_start: First row reserved for inventory simulation.
        simulation_weeks: Number of simulation weeks.
        lead_time_weeks: Supplier lead time in weeks.
        initial_sigma: Error standard deviation available at simulation start.
        historical_errors: Rolling protection-period errors from model selection.
        target_service_level: Minimum total-demand fill rate to target.
        k_value: Safety-stock multiplier currently being evaluated.
        item_id: Product identifier for output rows.
        store_id: Store identifier for output rows.
        scored_window_start: First week included in returned costs and service.

    Returns:
        Weekly inventory detail records and a summary of costs for this k.
    """
    protection_weeks = lead_time_weeks + REVIEW_PERIOD_WEEKS
    if not 0 <= scored_window_start <= simulation_weeks:
        raise ValueError("scored_window_start must be within the simulation window.")
    simulation_end = simulation_start + simulation_weeks
    sigma_errors = list(historical_errors)
    sigma = initial_sigma
    inventory = ceil(
        max(
            forecast_protection_demand(
                candidate,
                weekly_data,
                simulation_start,
                simulation_start,
                protection_weeks,
            )
            + OPENING_STOCK_K * initial_sigma,
            0.0,
        )
    )
    opening_inventory = inventory
    pipeline = {}
    pending_errors = []
    actual_simulation_sales = weekly_data.iloc[
        simulation_start:simulation_end
    ]["sales"].to_numpy(dtype=float)

    holding_cost_total = 0.0
    stockout_cost_total = 0.0
    purchase_cost_total = 0.0
    detail_rows = []

    for week_index in range(simulation_weeks):
        data_index = simulation_start + week_index
        week_row = weekly_data.iloc[data_index]
        price = float(week_row["price"])
        inventory += pipeline.pop(week_index, 0)

        # Add each completed simulated forecast error before making new decisions.
        remaining_pending = []
        for end_week, start_week, forecast_total in pending_errors:
            if end_week < week_index:
                actual_total = float(
                    actual_simulation_sales[start_week : end_week + 1].sum()
                )
                sigma_errors.append(actual_total - forecast_total)
            else:
                remaining_pending.append((end_week, start_week, forecast_total))
        pending_errors = remaining_pending
        if len(sigma_errors) >= 2:
            sigma = float(np.std(sigma_errors, ddof=1))

        is_review_week = week_index % REVIEW_PERIOD_WEEKS == 0
        forecast_demand = np.nan
        target_stock = np.nan
        order_quantity = 0
        if is_review_week:
            forecast_start = data_index
            forecast_demand = forecast_protection_demand(
                candidate,
                weekly_data,
                data_index,
                forecast_start,
                protection_weeks,
            )
            if week_index + protection_weeks <= simulation_weeks:
                pending_errors.append(
                    (
                        week_index + protection_weeks - 1,
                        week_index,
                        forecast_demand,
                    )
                )
            target_stock = ceil(
                max(forecast_demand + k_value * sigma, 0.0)
            )
            inventory_position = inventory + sum(pipeline.values())
            order_quantity = max(target_stock - inventory_position, 0)
            if order_quantity:
                arrival_week = week_index + lead_time_weeks
                pipeline[arrival_week] = (
                    pipeline.get(arrival_week, 0) + order_quantity
                )

        demand = float(week_row["sales"])
        fulfilled = min(inventory, demand)
        unmet = demand - fulfilled
        inventory -= fulfilled

        holding_cost = WEEKLY_HOLDING_COST_RATE * price * inventory
        penalty_per_unit = STOCKOUT_PENALTY_MULTIPLIER * price
        stockout_cost = penalty_per_unit * unmet
        is_scored_week = week_index >= scored_window_start
        if is_scored_week:
            holding_cost_total += holding_cost
            stockout_cost_total += stockout_cost
        purchase_cost = price * order_quantity
        if is_scored_week:
            purchase_cost_total += purchase_cost

        detail_rows.append(
            {
                "item_id": item_id,
                "store_id": store_id,
                "week": week_row["week"],
                "k": float(k_value),
                "lead_time_weeks": lead_time_weeks,
                "review_period_weeks": REVIEW_PERIOD_WEEKS,
                "protection_period_weeks": protection_weeks,
                "target_service_level": target_service_level,
                "service_level_metric": SERVICE_LEVEL_METRIC,
                "is_scored_week": is_scored_week,
                "opening_inventory": opening_inventory,
                "forecast_protection_demand": forecast_demand,
                "forecast_error_sigma": sigma,
                "target_stock": target_stock,
                "order_quantity": order_quantity,
                "demand": demand,
                "fulfilled_demand": fulfilled,
                "unmet_demand": unmet,
                "ending_inventory": inventory,
                "holding_cost": holding_cost,
                "stockout_cost": stockout_cost,
                "purchase_cost": purchase_cost,
                "pipeline_units": sum(pipeline.values()),
            }
        )

    scored_rows = [row for row in detail_rows if row["is_scored_week"]]
    total_demand = sum(row["demand"] for row in scored_rows)
    unmet_units = sum(row["unmet_demand"] for row in scored_rows)
    achieved_service_level = (
        1.0 if total_demand == 0 else (total_demand - unmet_units) / total_demand
    )
    summary = {
        "item_id": item_id,
        "store_id": store_id,
        "selected_model": candidate["candidate_id"],
        "selected_model_family": candidate["model"],
        "selected_model_parameters_json": json.dumps(
            candidate["params"],
            sort_keys=True,
        ),
        "evaluation_metric": FORECASTER["EVALUATION_METRIC"],
        "lead_time_weeks": lead_time_weeks,
        "review_period_weeks": REVIEW_PERIOD_WEEKS,
        "simulation_weeks": simulation_weeks,
        "scored_simulation_weeks": simulation_weeks - scored_window_start,
        "k": float(k_value),
        "target_service_level": target_service_level,
        "service_level_metric": SERVICE_LEVEL_METRIC,
        "achieved_service_level": achieved_service_level,
        "target_service_level_met": achieved_service_level >= target_service_level,
        "total_demand": total_demand,
        "opening_inventory": opening_inventory,
        "holding_cost": holding_cost_total,
        "stockout_cost": stockout_cost_total,
        "purchase_cost": purchase_cost_total,
        "total_cost": (
            holding_cost_total + stockout_cost_total + purchase_cost_total
        ),
        "unmet_units": unmet_units,
        "ending_inventory": inventory,
        "pipeline_units_at_end": sum(pipeline.values()),
    }
    return detail_rows, summary


def run_product_store(
    sales_row,
    prices,
    calendar,
    item_id,
    store_id,
    product_settings,
):
    """Select a model on the latest test window and find the minimum-cost k."""
    weekly_data = FORECASTER["prepare_weekly_sales"](
        sales_row,
        prices,
        calendar,
        item_id,
        store_id,
    )
    weekly_data = FORECASTER["add_oos_features"](weekly_data)
    if weekly_data["price"].isna().any():
        raise ValueError(f"Missing prices found for {item_id} at {store_id}.")
    if len(weekly_data) <= FORECASTER["TEST_WEEKS"]:
        print(
            f"Skipping {item_id} at {store_id}: {len(weekly_data)} usable weeks; "
            f"at least {FORECASTER['TEST_WEEKS'] + 1} are required."
        )
        return None

    simulation_start = len(weekly_data) - SIMULATION_WEEKS
    selection_result = FORECASTER["run_forecasting_workflow"](
        weekly_data,
        item_id,
        store_id,
    )
    selected_id = selection_result[MODEL_WINNER_KEY]
    candidates = {
        candidate["candidate_id"]: candidate
        for candidate in FORECASTER["build_candidates"](simulation_start)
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
    if not 0 < target_service_level <= 1:
        raise ValueError(
            f"Target service level for {item_id} at {store_id} must be in (0, 1]."
        )
    protection_weeks = lead_time + REVIEW_PERIOD_WEEKS
    initial_sigma, historical_errors = estimate_protection_error_sigma(
        candidate,
        weekly_data,
        protection_weeks,
    )

    summaries = []
    details = []
    for k_value in make_k_values():
        k_details, k_summary = simulate_inventory(
            candidate,
            weekly_data,
            simulation_start,
            SIMULATION_WEEKS,
            lead_time,
            initial_sigma,
            historical_errors,
            target_service_level,
            float(k_value),
            item_id,
            store_id,
        )
        summaries.append(k_summary)
        details.extend(k_details)

    feasible_indices = [
        index
        for index, summary in enumerate(summaries)
        if summary["achieved_service_level"] >= target_service_level
    ]
    target_met = bool(feasible_indices)
    if target_met:
        best_index = min(
            feasible_indices,
            key=lambda index: (
                summaries[index]["total_cost"],
                summaries[index]["k"],
            ),
        )
    else:
        best_index = min(
            range(len(summaries)),
            key=lambda index: (
                -summaries[index]["achieved_service_level"],
                summaries[index]["total_cost"],
                summaries[index]["k"],
            ),
        )
    selection_rule = (
        "minimum_cost_meeting_target"
        if target_met
        else "best_service_available_then_lowest_cost"
    )
    for index, summary in enumerate(summaries):
        summary["is_optimal"] = index == best_index
        summary["selection_status"] = selection_rule
        summary["model_selection_metric"] = selection_result["evaluation_metric"]
        summary["model_selection_period_weeks"] = FORECASTER["TEST_WEEKS"]
        summary["model_selection_metric_value"] = selection_result[
            "optimized_selected_metric_value"
        ]
        summary["initial_protection_error_sigma"] = initial_sigma

    best_policy = summaries[best_index]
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
            "selection_window_weeks": FORECASTER["TEST_WEEKS"],
            "forecast_horizon_weeks": FORECASTER["HORIZON_WEEKS"],
            "rolling_step_weeks": FORECASTER["ROLL_STEP_WEEKS"],
        },
        "inventory_policy": {
            "optimal_k": best_policy["k"],
            "lead_time_weeks": lead_time,
            "review_period_weeks": REVIEW_PERIOD_WEEKS,
            "protection_period_weeks": protection_weeks,
            "target_service_level": target_service_level,
            "service_level_metric": SERVICE_LEVEL_METRIC,
            "achieved_service_level": best_policy["achieved_service_level"],
            "target_service_level_met": target_met,
            "k_selection_rule": selection_rule,
            "initial_protection_error_sigma": initial_sigma,
            "simulation_window_weeks": SIMULATION_WEEKS,
            "stockout_policy": "lost_sales",
            "purchase_cost_basis": "sell_price",
            "stockout_penalty_basis": "sell_price",
            "stockout_penalty_multiplier": STOCKOUT_PENALTY_MULTIPLIER,
            "opening_stock_safety_multiplier": OPENING_STOCK_K,
            "annual_holding_cost_rate": ANNUAL_HOLDING_COST_RATE,
            "weekly_holding_cost_rate": WEEKLY_HOLDING_COST_RATE,
        },
    }
    return details, summaries, policy_config


def main():
    """Load M5 data, run each inventory backtest, and save both result tables."""
    if REVIEW_PERIOD_WEEKS < 1:
        raise ValueError("REVIEW_PERIOD_WEEKS must be at least one.")
    if DEFAULT_LEAD_TIME_WEEKS < 1:
        raise ValueError("DEFAULT_LEAD_TIME_WEEKS must be at least one.")
    if not 0 < DEFAULT_TARGET_SERVICE_LEVEL <= 1:
        raise ValueError("DEFAULT_TARGET_SERVICE_LEVEL must be in (0, 1].")
    if not PRODUCT_STORE_COMBINATIONS:
        raise ValueError("Configure at least one product-store combination.")

    calendar = pd.read_csv(
        DATA_DIR / "calendar.csv",
        usecols=["d", "date", "wm_yr_wk"],
    )
    calendar["date"] = pd.to_datetime(calendar["date"])
    sales_rows = FORECASTER["load_sales_rows"](PRODUCT_STORE_COMBINATIONS)
    prices = FORECASTER["load_prices"](PRODUCT_STORE_COMBINATIONS)
    product_settings = load_product_settings()

    all_details = []
    all_summaries = []
    policy_configs = []
    for item_id, store_id in PRODUCT_STORE_COMBINATIONS:
        result = run_product_store(
            sales_rows[(item_id, store_id)],
            prices[(item_id, store_id)],
            calendar,
            item_id,
            store_id,
            product_settings,
        )
        if result is None:
            continue
        details, summaries, policy_config = result
        all_details.extend(details)
        all_summaries.extend(summaries)
        policy_configs.append(policy_config)

    if not all_summaries:
        raise ValueError(
            f"No product-store series have more than "
            f"{FORECASTER['TEST_WEEKS']} usable weeks."
        )

    summary_frame = pd.DataFrame(all_summaries)
    detail_frame = pd.DataFrame(all_details)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    summary_frame.to_csv(INVENTORY_SUMMARY_PATH, index=False)
    detail_frame.to_csv(INVENTORY_DETAIL_PATH, index=False)
    with POLICY_CONFIG_PATH.open("w", encoding="utf-8") as policy_file:
        json.dump(policy_configs, policy_file, indent=2)
    print(summary_frame.loc[summary_frame["is_optimal"]].to_string(index=False))
    print(f"Cost curves saved to {INVENTORY_SUMMARY_PATH}")
    print(f"Weekly inventory details saved to {INVENTORY_DETAIL_PATH}")
    print(f"Selected model and policy settings saved to {POLICY_CONFIG_PATH}")
    return summary_frame, detail_frame


if __name__ == "__main__":
    main()
