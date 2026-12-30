"""Shared configuration for forecasting, inventory, and evaluation workflows."""

import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = Path(
    os.environ.get(
        "M5_DATA_DIR",
        r"C:\Users\zuzia\Downloads\m5-forecasting-accuracy",
    )
)
OUTPUT_DIR = DATA_DIR / "supply_chain_outputs"
RESULTS_DIR = Path(
    os.environ.get("SUPPLY_CHAIN_RESULTS_DIR", str(PROJECT_ROOT / "07_results"))
)
REPORT_PATH = RESULTS_DIR / "evaluation_report.html"
FORECASTING_RESULTS_PATH = RESULTS_DIR / "forecasting_results.csv"
INVENTORY_RESULTS_PATH = RESULTS_DIR / "inventory_results.csv"
MODEL_SELECTION_RESULTS_PATH = RESULTS_DIR / "model_selection_results.csv"
EXECUTION_SUMMARY_PATH = RESULTS_DIR / "execution_summary.csv"
FAILED_PRODUCTS_PATH = RESULTS_DIR / "failed_products.csv"

EVALUATION_STORES = ("CA_1", "CA_2", "TX_1")
PRODUCTS_PER_STORE = 50
PRODUCT_SAMPLE_SEED = 42

OOS_PROBABILITY_CUTOFF = 0.05
# Requested windows are aligned to complete horizons and roll steps at runtime.
TEST_WEEKS = 24
MODEL_SELECTION_WEEKS = 24
EVALUATION_WEEKS = 52
HORIZON_WEEKS = 8
ROLL_STEP_WEEKS = 4
# Available: "WMAPE", "AVG_BIAS", "MAD", "MAPE".
# Examples: ("MAPE",) or ("WMAPE", "MAPE"). The first chosen metric anchors
# the report's headline summaries.
EVALUATION_METRIC = ("WMAPE", "AVG_BIAS")
MODEL_WINNER_KEY = "optimized_best_model"
SERVICE_LEVEL_TARGETS = (0.90, 0.95, 0.99)
TARGET_SERVICE_LEVEL_METRIC = "cycle_service_level"

MA_WINDOWS = (4, 8, 13, 26)
SEASONAL_PERIODS = 52
ARIMA_P_VALUES = (0, 1, 2)
ARIMA_D_VALUES = (0, 1)
ES_ALPHAS = (0.05, 0.15, 0.25, 0.35, 0.45)
HW_SMOOTHING_VALUES = (0.1, 0.3, 0.45)
CROSTON_ALPHAS = (0.1, 0.3, 0.45)
OLS_MAX_LAGS = 5
RACE_ROLLS_PER_STAGE = 3
RACE_KEEP_FRACTION = 0.5
RACE_MIN_CANDIDATES = 4

REVIEW_PERIOD_WEEKS = 4
DEFAULT_LEAD_TIME_WEEKS = 6
DEFAULT_TARGET_SERVICE_LEVEL = 0.95
SERVICE_LEVEL_METRIC = "fill_rate"
STOCKOUT_PENALTY_MULTIPLIER = 2.0
ANNUAL_HOLDING_COST_RATE = 0.10
WEEKS_PER_YEAR = 52
WEEKLY_HOLDING_COST_RATE = ANNUAL_HOLDING_COST_RATE / WEEKS_PER_YEAR
MOQ_DEMAND_COVERAGE_WEEKS = 2
DEFAULT_ORDER_MULTIPLE = 10

VALIDATION_SALES_PATH = DATA_DIR / "sales_train_validation.csv"
EVALUATION_SALES_PATH = DATA_DIR / "sales_train_evaluation.csv"
CALENDAR_PATH = DATA_DIR / "calendar.csv"
SELL_PRICES_PATH = DATA_DIR / "sell_prices.csv"
LEAD_TIME_DATA_PATH = DATA_DIR / "lead_times.csv"

FORECAST_SUMMARY_PATH = OUTPUT_DIR / "forecast_model_search_summary.csv"
INVENTORY_SUMMARY_PATH = OUTPUT_DIR / "inventory_policy_summary.csv"
INVENTORY_DETAIL_PATH = OUTPUT_DIR / "inventory_weekly_detail.csv"
INVENTORY_POLICY_PATH = OUTPUT_DIR / "inventory_policy_config.json"
