"""Compare forecasting-metric and service-level policies on M5 evaluation data.

The evaluation CSV contains the validation history plus later days. The script
uses it as a superset, verifies the shared history, selects models and calibrates
k on the preceding 52 weeks, then scores inventory on the latest 52 weeks.
"""

import json
from pathlib import Path
import runpy

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


FORECAST_SCRIPT = Path(__file__).with_name("forecast")
INVENTORY_SCRIPT = Path(__file__).with_name("inventory.py")
FORECASTER = runpy.run_path(str(FORECAST_SCRIPT))
INVENTORY = runpy.run_path(str(INVENTORY_SCRIPT))
DATA_DIR = FORECASTER["DATA_DIR"]
OUTPUT_DIR = FORECASTER["OUTPUT_DIR"] / "evaluation_trial"
PRODUCT_STORE_COMBINATIONS = FORECASTER["PRODUCT_STORE_COMBINATIONS"]

VALIDATION_SALES_PATH = DATA_DIR / "sales_train_validation.csv"
EVALUATION_SALES_PATH = DATA_DIR / "sales_train_evaluation.csv"
MODEL_SELECTION_WEEKS = FORECASTER["TEST_WEEKS"]
EVALUATION_WEEKS = FORECASTER["TEST_WEEKS"]
FORECAST_METRICS = ("WMAPE", "AVG_BIAS", "MAD", "MAPE")
SERVICE_LEVEL_TARGETS = (0.90, 0.95, 0.99)

RESULTS_PATH = OUTPUT_DIR / "evaluation_scenarios.csv"
AGGREGATE_RESULTS_PATH = OUTPUT_DIR / "evaluation_aggregate.csv"
POLICY_CONFIG_PATH = OUTPUT_DIR / "evaluation_policy_configs.json"
WEEKLY_DETAILS_PATH = OUTPUT_DIR / "evaluation_weekly_details.csv"
COST_BY_SERVICE_PLOT = OUTPUT_DIR / "total_cost_by_service_target.png"
SERVICE_LEVEL_PLOT = OUTPUT_DIR / "target_vs_achieved_service.png"
COST_BY_METRIC_PLOT = OUTPUT_DIR / "total_cost_by_forecast_metric.png"


def load_evaluation_rows():
    """Load the evaluation superset and verify its shared validation history.

    Returns:
        Selected evaluation sales rows keyed by item-store combination.
    """
    validation_rows = FORECASTER["load_sales_rows"](
        PRODUCT_STORE_COMBINATIONS,
        VALIDATION_SALES_PATH,
    )
    evaluation_rows = FORECASTER["load_sales_rows"](
        PRODUCT_STORE_COMBINATIONS,
        EVALUATION_SALES_PATH,
    )
    for combination, validation_row in validation_rows.items():
        evaluation_row = evaluation_rows[combination]
        validation_days = [
            column
            for column in validation_row.index
            if column.startswith("d_")
        ]
        missing_days = set(validation_days).difference(evaluation_row.index)
        if missing_days:
            raise ValueError(
                f"Evaluation data is missing validation days for {combination}: "
                f"{sorted(missing_days)[:3]}"
            )
        validation_values = validation_row[validation_days].to_numpy(dtype=float)
        evaluation_values = evaluation_row[validation_days].to_numpy(dtype=float)
        if not np.array_equal(validation_values, evaluation_values):
            raise ValueError(
                f"Validation history differs from the evaluation-file prefix for "
                f"{combination}."
            )
    return evaluation_rows


def choose_calibration_k(summaries, target_service_level):
    """Choose lowest-cost k meeting the target, or best achievable service.

    Args:
        summaries: Inventory cost and fill-rate summaries for each candidate k.
        target_service_level: Minimum fill rate requested for this scenario.

    Returns:
        The selected summary and a status describing whether the target was met.
    """
    feasible = [
        summary
        for summary in summaries
        if summary["achieved_service_level"] >= target_service_level
    ]
    if feasible:
        selected = min(
            feasible,
            key=lambda row: (row["total_cost"], row["k"]),
        )
        return selected, "minimum_cost_meeting_target"

    selected = min(
        summaries,
        key=lambda row: (
            -row["achieved_service_level"],
            row["total_cost"],
            row["k"],
        ),
    )
    return selected, "best_service_available_target_unmet"


def score_selected_forecast(candidate, weekly_data, evaluation_start):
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
        FORECASTER["ROLL_STEP_WEEKS"],
    ):
        future = weekly_data.iloc[
            origin : origin + FORECASTER["HORIZON_WEEKS"]
        ].copy()
        if len(future) != FORECASTER["HORIZON_WEEKS"]:
            continue
        train = weekly_data.iloc[:origin].copy()
        predictions = FORECASTER["predict_candidate"](candidate, train, future)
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
                    "actual": float(weekly_data.loc[index, "sales"]),
                    "forecast": float(prediction),
                }
            )
        roll_index += 1

    if not records:
        raise ValueError("The evaluation period has no complete forecast horizons.")
    metrics = FORECASTER["score_candidates"](
        pd.DataFrame(records),
        "WMAPE",
    ).iloc[0]
    return {
        "evaluation_forecast_AVG_BIAS": float(metrics["AVG_BIAS"]),
        "evaluation_forecast_MAD": float(metrics["MAD"]),
        "evaluation_forecast_MAPE_pct": float(metrics["MAPE_pct"]),
        "evaluation_forecast_WMAPE_pct": float(metrics["WMAPE_pct"]),
    }


def run_product_experiments(evaluation_row, prices, calendar, settings, item_id, store_id):
    """Select models, calibrate k, and score each scenario for one product-store."""
    weekly_data = FORECASTER["prepare_weekly_sales"](
        evaluation_row,
        prices,
        calendar,
        item_id,
        store_id,
    )
    weekly_data = FORECASTER["add_oos_features"](weekly_data)
    if weekly_data["price"].isna().any():
        raise ValueError(f"Missing prices found for {item_id} at {store_id}.")

    minimum_history = MODEL_SELECTION_WEEKS + EVALUATION_WEEKS
    if len(weekly_data) <= minimum_history:
        print(
            f"Skipping {item_id} at {store_id}: {len(weekly_data)} usable weeks; "
            f"more than {minimum_history} are required."
        )
        return [], [], []

    evaluation_start = len(weekly_data) - EVALUATION_WEEKS
    selection_data = weekly_data.iloc[:evaluation_start].copy()
    calibration_start = len(selection_data) - MODEL_SELECTION_WEEKS
    if calibration_start < 1:
        print(f"Skipping {item_id} at {store_id}: no training week before selection.")
        return [], [], []

    lead_time = settings.get("lead_time_weeks", INVENTORY["DEFAULT_LEAD_TIME_WEEKS"])
    protection_weeks = lead_time + INVENTORY["REVIEW_PERIOD_WEEKS"]
    k_values = INVENTORY["make_k_values"]()
    candidate_grid = {
        candidate["candidate_id"]: candidate
        for candidate in FORECASTER["build_candidates"](calibration_start)
    }
    results = []
    details = []
    policy_configs = []

    for metric in FORECAST_METRICS:
        selection_result = FORECASTER["run_forecasting_workflow"](
            selection_data,
            item_id,
            store_id,
            evaluation_metric=metric,
        )
        selected_id = selection_result[INVENTORY["MODEL_WINNER_KEY"]]
        if selected_id not in candidate_grid:
            raise ValueError(
                f"Selected model {selected_id!r} is not eligible for "
                f"{item_id} at {store_id}."
            )
        candidate = candidate_grid[selected_id]
        forecast_metrics = score_selected_forecast(
            candidate,
            weekly_data,
            evaluation_start,
        )
        initial_sigma, historical_errors = INVENTORY[
            "estimate_protection_error_sigma"
        ](
            candidate,
            selection_data,
            protection_weeks,
        )

        for target in SERVICE_LEVEL_TARGETS:
            calibration_summaries = []
            for k_value in k_values:
                _, calibration_summary = INVENTORY["simulate_inventory"](
                    candidate,
                    selection_data,
                    calibration_start,
                    MODEL_SELECTION_WEEKS,
                    lead_time,
                    initial_sigma,
                    historical_errors,
                    target,
                    float(k_value),
                    item_id,
                    store_id,
                )
                calibration_summaries.append(calibration_summary)
            calibration_policy, calibration_status = choose_calibration_k(
                calibration_summaries,
                target,
            )

            full_simulation_weeks = MODEL_SELECTION_WEEKS + EVALUATION_WEEKS
            evaluation_details, evaluation_summary = INVENTORY[
                "simulate_inventory"
            ](
                candidate,
                weekly_data,
                calibration_start,
                full_simulation_weeks,
                lead_time,
                initial_sigma,
                historical_errors,
                target,
                calibration_policy["k"],
                item_id,
                store_id,
                scored_window_start=MODEL_SELECTION_WEEKS,
            )
            evaluation_summary["evaluation_metric"] = metric
            evaluation_summary["selected_model_parameters_json"] = json.dumps(
                candidate["params"],
                sort_keys=True,
            )
            evaluation_summary["model_selection_metric_value"] = selection_result[
                "optimized_selected_metric_value"
            ]
            evaluation_summary["calibration_service_level"] = calibration_policy[
                "achieved_service_level"
            ]
            evaluation_summary["calibration_total_cost"] = calibration_policy[
                "total_cost"
            ]
            evaluation_summary["calibration_selection_status"] = calibration_status
            evaluation_summary["calibration_k"] = calibration_policy["k"]
            evaluation_summary["target_service_level_met"] = (
                evaluation_summary["achieved_service_level"] >= target
            )
            evaluation_summary.update(forecast_metrics)
            results.append(evaluation_summary)

            for week in evaluation_details:
                week["forecast_selection_metric"] = metric
                week["selected_model"] = candidate["candidate_id"]
                week["calibration_k"] = calibration_policy["k"]
                week["phase"] = (
                    "evaluation" if week["is_scored_week"] else "warmup"
                )
            details.extend(evaluation_details)
            policy_configs.append(
                {
                    "item_id": item_id,
                    "store_id": store_id,
                    "forecast_selection_metric": metric,
                    "model": {
                        "candidate_id": candidate["candidate_id"],
                        "family": candidate["model"],
                        "parameters": candidate["params"],
                    },
                    "inventory_policy": {
                        "target_service_level": target,
                        "service_level_metric": "fill_rate",
                        "k": calibration_policy["k"],
                        "lead_time_weeks": lead_time,
                        "review_period_weeks": INVENTORY[
                            "REVIEW_PERIOD_WEEKS"
                        ],
                        "protection_period_weeks": protection_weeks,
                        "initial_sigma": initial_sigma,
                    },
                }
            )

    return results, details, policy_configs


def build_aggregate_results(results):
    """Aggregate product-level evaluation costs and demand-weighted fill rates."""
    frame = pd.DataFrame(results)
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


def save_graphs(aggregate):
    """Save cost and service-level comparisons for all experiment scenarios."""
    metrics = list(FORECAST_METRICS)
    targets = list(SERVICE_LEVEL_TARGETS)

    figure, axis = plt.subplots(figsize=(9, 5))
    for metric in metrics:
        rows = aggregate.loc[aggregate["evaluation_metric"] == metric].sort_values(
            "target_service_level"
        )
        axis.plot(
            rows["target_service_level"],
            rows["total_cost"],
            marker="o",
            label=metric,
        )
    axis.set(
        xlabel="Target fill rate",
        ylabel="Evaluation total cost",
        title="Evaluation cost by target service level and forecast metric",
    )
    axis.grid(True, alpha=0.3)
    axis.legend(title="Model-selection metric")
    figure.tight_layout()
    figure.savefig(COST_BY_SERVICE_PLOT, dpi=160)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(7, 6))
    axis.plot([min(targets), max(targets)], [min(targets), max(targets)],
              linestyle="--", color="black", label="Target")
    for metric in metrics:
        rows = aggregate.loc[aggregate["evaluation_metric"] == metric].sort_values(
            "target_service_level"
        )
        axis.plot(
            rows["target_service_level"],
            rows["achieved_service_level"],
            marker="o",
            label=metric,
        )
    axis.set(
        xlabel="Target fill rate",
        ylabel="Achieved fill rate",
        title="Target versus achieved service level",
        xlim=(min(targets) - 0.01, max(targets) + 0.01),
        ylim=(min(targets) - 0.01, 1.01),
    )
    axis.grid(True, alpha=0.3)
    axis.legend(title="Model-selection metric")
    figure.tight_layout()
    figure.savefig(SERVICE_LEVEL_PLOT, dpi=160)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(10, 5))
    positions = np.arange(len(metrics))
    width = 0.8 / len(targets)
    for target_index, target in enumerate(targets):
        rows = aggregate.loc[aggregate["target_service_level"] == target].set_index(
            "evaluation_metric"
        )
        axis.bar(
            positions + target_index * width,
            [rows.loc[metric, "total_cost"] for metric in metrics],
            width,
            label=f"{target:.0%}",
        )
    axis.set(
        xlabel="Model-selection metric",
        ylabel="Evaluation total cost",
        title="Evaluation cost by forecast metric",
        xticks=positions + width * (len(targets) - 1) / 2,
        xticklabels=metrics,
    )
    axis.grid(True, axis="y", alpha=0.3)
    axis.legend(title="Target fill rate")
    figure.tight_layout()
    figure.savefig(COST_BY_METRIC_PLOT, dpi=160)
    plt.close(figure)


def main():
    """Run the experiment grid and write tables and plots to its output folder."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    calendar = pd.read_csv(
        DATA_DIR / "calendar.csv",
        usecols=["d", "date", "wm_yr_wk"],
    )
    calendar["date"] = pd.to_datetime(calendar["date"])
    evaluation_rows = load_evaluation_rows()
    prices = FORECASTER["load_prices"](PRODUCT_STORE_COMBINATIONS)
    product_settings = INVENTORY["load_product_settings"]()

    results = []
    details = []
    policy_configs = []
    for item_id, store_id in PRODUCT_STORE_COMBINATIONS:
        product_results, product_details, product_configs = run_product_experiments(
            evaluation_rows[(item_id, store_id)],
            prices[(item_id, store_id)],
            calendar,
            product_settings.get((item_id, store_id), {}),
            item_id,
            store_id,
        )
        results.extend(product_results)
        details.extend(product_details)
        policy_configs.extend(product_configs)

    if not results:
        raise ValueError("No product-store combinations have enough data for the trial.")

    summary = pd.DataFrame(results)
    aggregate = build_aggregate_results(results)
    summary.to_csv(RESULTS_PATH, index=False)
    aggregate.to_csv(AGGREGATE_RESULTS_PATH, index=False)
    pd.DataFrame(details).to_csv(WEEKLY_DETAILS_PATH, index=False)
    with POLICY_CONFIG_PATH.open("w", encoding="utf-8") as policy_file:
        json.dump(policy_configs, policy_file, indent=2)
    save_graphs(aggregate)

    print("Product-level evaluation results:")
    print(
        summary[
            [
                "item_id",
                "store_id",
                "evaluation_metric",
                "target_service_level",
                "selected_model",
                "calibration_k",
                "achieved_service_level",
                "total_cost",
                "target_service_level_met",
            ]
        ].to_string(index=False)
    )
    print("\nAggregate results:")
    print(aggregate.to_string(index=False))
    print(f"\nTables, configurations, and plots saved in {OUTPUT_DIR}")
    return summary, aggregate


if __name__ == "__main__":
    main()
