"""Helpers for aligning requested periods to complete rolling forecasts."""

from numbers import Integral


def resolve_rolling_window(
    requested_weeks,
    horizon_weeks,
    roll_step_weeks,
    window_name,
):
    """Return the largest complete rolling window within a requested period."""
    values = {
        "requested_weeks": requested_weeks,
        "horizon_weeks": horizon_weeks,
        "roll_step_weeks": roll_step_weeks,
    }
    if any(
        isinstance(value, bool) or not isinstance(value, Integral)
        for value in values.values()
    ):
        raise ValueError(
            f"Analysis cannot be run: {window_name} and rolling-window "
            "settings must be whole numbers."
        )
    if requested_weeks < 1 or horizon_weeks < 1 or roll_step_weeks < 1:
        raise ValueError(
            f"Analysis cannot be run: {window_name}, forecast horizon, and "
            "rolling step must all be positive."
        )
    if requested_weeks < horizon_weeks:
        raise ValueError(
            f"Analysis cannot be run: {window_name} is {requested_weeks} weeks, "
            f"shorter than the {horizon_weeks}-week forecast horizon."
        )

    origin_count = (requested_weeks - horizon_weeks) // roll_step_weeks + 1
    effective_weeks = horizon_weeks + (origin_count - 1) * roll_step_weeks
    return effective_weeks, origin_count


def rolling_window_plan(
    data_weeks,
    requested_weeks,
    horizon_weeks,
    roll_step_weeks,
    window_name,
):
    """Plan complete rolling origins ending at the latest available week."""
    effective_weeks, expected_origins = resolve_rolling_window(
        requested_weeks,
        horizon_weeks,
        roll_step_weeks,
        window_name,
    )
    if data_weeks <= effective_weeks:
        raise ValueError(
            f"Analysis cannot be run: {window_name} needs {effective_weeks} "
            f"weeks plus at least one training week; only {data_weeks} weeks "
            "are available."
        )

    first_origin = data_weeks - effective_weeks
    origins = tuple(
        range(first_origin, data_weeks - horizon_weeks + 1, roll_step_weeks)
    )
    if len(origins) != expected_origins:
        raise RuntimeError("Rolling-window alignment produced an invalid plan.")
    return effective_weeks, origins
