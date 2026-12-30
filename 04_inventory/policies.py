from math import ceil
from statistics import NormalDist

import numpy as np
import pandas as pd

from config import (
    DEFAULT_ORDER_MULTIPLE,
    LEAD_TIME_DATA_PATH,
    MOQ_DEMAND_COVERAGE_WEEKS,
)


def load_product_settings():
    """Load optional product-store inventory settings.

    Returns:
        A dictionary keyed by item-store pair, with any supplied settings.
    """
    if not LEAD_TIME_DATA_PATH.exists():
        return {}

    columns = pd.read_csv(LEAD_TIME_DATA_PATH, nrows=0).columns
    available_columns = ["item_id", "store_id"]
    supported_settings = (
        "lead_time_weeks",
        "target_service_level",
        "minimum_order_quantity",
        "order_multiple",
    )
    available_columns.extend(
        column for column in supported_settings if column in columns
    )
    if len(available_columns) == 2:
        raise ValueError(
            "lead_times.csv must include at least one supported inventory setting."
        )
    lead_time_rows = pd.read_csv(
        LEAD_TIME_DATA_PATH,
        usecols=available_columns,
    )
    if lead_time_rows.duplicated(["item_id", "store_id"]).any():
        raise ValueError("lead_times.csv contains duplicate product-store rows.")
    integer_settings = {
        "lead_time_weeks": (1, "Lead times must be positive whole numbers of weeks."),
        "minimum_order_quantity": (
            0,
            "Minimum order quantities must be nonnegative whole numbers of units.",
        ),
        "order_multiple": (
            1,
            "Order multiples must be positive whole numbers of units.",
        ),
    }
    for column, (minimum, message) in integer_settings.items():
        if column in lead_time_rows:
            values = pd.to_numeric(lead_time_rows[column], errors="raise")
            provided_values = values.dropna()
            if (
                not np.isfinite(provided_values).all()
                or (provided_values < minimum).any()
                or (provided_values % 1 != 0).any()
            ):
                raise ValueError(message)
            lead_time_rows[column] = values
    if "target_service_level" in lead_time_rows:
        service_levels = pd.to_numeric(
            lead_time_rows["target_service_level"],
            errors="raise",
        )
        provided_service_levels = service_levels.dropna()
        if (
            not np.isfinite(provided_service_levels).all()
            or (provided_service_levels <= 0).any()
            or (provided_service_levels >= 1).any()
        ):
            raise ValueError(
                "Target service levels must be proportions greater than 0 and less than 1."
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
        for column in (
            "minimum_order_quantity",
            "order_multiple",
        ):
            if column in lead_time_rows and pd.notna(getattr(row, column)):
                product_settings[column] = int(getattr(row, column))
        settings[(row.item_id, row.store_id)] = product_settings
    return settings


def service_level_z(target_service_level):
    """Return the standard-normal quantile for a requested service level."""
    if not np.isfinite(target_service_level) or not 0 < target_service_level < 1:
        raise ValueError("Target service level must be in (0, 1).")
    return NormalDist().inv_cdf(float(target_service_level))


def resolve_order_constraints(settings, historical_sales):
    """Resolve per-product MOQ and order multiple, deriving a default MOQ."""
    historical_average = float(pd.Series(historical_sales, dtype=float).mean())
    if not np.isfinite(historical_average) or historical_average < 0:
        raise ValueError("Historical average weekly demand must be finite and nonnegative.")

    minimum_order_quantity = settings.get(
        "minimum_order_quantity",
        ceil(MOQ_DEMAND_COVERAGE_WEEKS * historical_average),
    )
    order_multiple = settings.get("order_multiple", DEFAULT_ORDER_MULTIPLE)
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
    return int(minimum_order_quantity), int(order_multiple)
