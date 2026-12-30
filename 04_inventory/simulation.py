from math import ceil
import json

import numpy as np
import pandas as pd

from config import (
    ANNUAL_HOLDING_COST_RATE,
    DEFAULT_ORDER_MULTIPLE,
    MOQ_DEMAND_COVERAGE_WEEKS,
    EVALUATION_METRIC,
    REVIEW_PERIOD_WEEKS,
    SERVICE_LEVEL_METRIC,
    STOCKOUT_PENALTY_MULTIPLIER,
    TARGET_SERVICE_LEVEL_METRIC,
    WEEKLY_HOLDING_COST_RATE,
)
from inventory.policies import service_level_z


def forecast_protection_demand(
    candidate,
    weekly_data,
    train_end,
    start,
    horizon,
    predict_candidate,
):
    """Forecast demand for one protection period using the selected candidate.

    Args:
        candidate: Selected model configuration from the forecasting workflow.
        weekly_data: Weekly sales and price history for the product-store pair.
        train_end: Exclusive row index of the history available to the model.
        start: First row index in the forecast period.
        horizon: Number of weeks in the protection period.
        predict_candidate: Forecast callable supplied by the forecasting layer.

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
    predictions = predict_candidate(candidate, train, future)
    if len(predictions) != horizon or not np.isfinite(predictions).all():
        raise ValueError("Selected model returned an invalid protection-period forecast.")
    return float(np.sum(predictions))


def simulate_inventory(
    candidate,
    weekly_data,
    simulation_start,
    simulation_weeks,
    lead_time_weeks,
    initial_sigma,
    historical_errors,
    target_service_level,
    item_id,
    store_id,
    predict_candidate,
    minimum_order_quantity=None,
    order_multiple=DEFAULT_ORDER_MULTIPLE,
    scored_window_start=0,
):
    """Simulate weekly lost-sales inventory with periodic order-up-to reviews.

    Target stock uses the service-level normal quantile and protection-period
    forecast-error sigma. Orders respect the configured MOQ and order multiple.

    Args:
        candidate: Selected model configuration.
        weekly_data: Full prepared weekly history.
        simulation_start: First row reserved for inventory simulation.
        simulation_weeks: Number of simulation weeks.
        lead_time_weeks: Supplier lead time in weeks.
        initial_sigma: Error standard deviation available at simulation start.
        historical_errors: Rolling protection-period errors from model selection.
        target_service_level: Expected service level used to determine z.
        item_id: Product identifier for output rows.
        store_id: Store identifier for output rows.
        predict_candidate: Forecast callable supplied by the forecasting layer.
        minimum_order_quantity: Minimum units in any order; defaults to two
            weeks of historical average demand.
        order_multiple: Units per allowed order increment.
        scored_window_start: First week included in returned costs and service.

    Returns:
        Weekly inventory detail records and a summary of inventory costs.
    """
    protection_weeks = lead_time_weeks + REVIEW_PERIOD_WEEKS
    z_value = service_level_z(target_service_level)
    if minimum_order_quantity is None:
        historical_average = float(weekly_data.iloc[:simulation_start]["sales"].mean())
        if not np.isfinite(historical_average) or historical_average < 0:
            raise ValueError("Historical average weekly demand must be finite and nonnegative.")
        minimum_order_quantity = int(
            np.ceil(MOQ_DEMAND_COVERAGE_WEEKS * historical_average)
        )
    if (
        not np.isfinite(minimum_order_quantity)
        or minimum_order_quantity < 0
        or minimum_order_quantity % 1 != 0
    ):
        raise ValueError("Minimum order quantity must be a nonnegative whole number.")
    if (
        not np.isfinite(order_multiple)
        or order_multiple < 1
        or order_multiple % 1 != 0
    ):
        raise ValueError("Order multiple must be a positive whole number.")
    minimum_order_quantity = int(minimum_order_quantity)
    order_multiple = int(order_multiple)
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
                predict_candidate,
            )
            + z_value * initial_sigma,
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
                predict_candidate,
            )
            if week_index + protection_weeks <= simulation_weeks:
                pending_errors.append(
                    (
                        week_index + protection_weeks - 1,
                        week_index,
                        forecast_demand,
                    )
                )
            target_stock = ceil(max(forecast_demand + z_value * sigma, 0.0))
            inventory_position = inventory + sum(pipeline.values())
            required_quantity = max(target_stock - inventory_position, 0)
            if required_quantity:
                order_quantity = (
                    ceil(max(required_quantity, minimum_order_quantity) / order_multiple)
                    * order_multiple
                )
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
                "lead_time_weeks": lead_time_weeks,
                "review_period_weeks": REVIEW_PERIOD_WEEKS,
                "protection_period_weeks": protection_weeks,
                "target_service_level": target_service_level,
                "target_service_level_metric": TARGET_SERVICE_LEVEL_METRIC,
                "z_value": z_value,
                "minimum_order_quantity": minimum_order_quantity,
                "order_multiple": order_multiple,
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
        "evaluation_metric": EVALUATION_METRIC[0],
        "lead_time_weeks": lead_time_weeks,
        "review_period_weeks": REVIEW_PERIOD_WEEKS,
        "simulation_weeks": simulation_weeks,
        "scored_simulation_weeks": simulation_weeks - scored_window_start,
        "target_service_level": target_service_level,
        "target_service_level_metric": TARGET_SERVICE_LEVEL_METRIC,
        "z_value": z_value,
        "minimum_order_quantity": minimum_order_quantity,
        "order_multiple": order_multiple,
        "service_level_metric": SERVICE_LEVEL_METRIC,
        "achieved_service_level": achieved_service_level,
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
