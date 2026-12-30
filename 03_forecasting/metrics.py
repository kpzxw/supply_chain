import numpy as np
import pandas as pd

from config import EVALUATION_METRIC, HORIZON_WEEKS

METRIC_COLUMNS = {
    "WMAPE": "WMAPE_pct",
    "AVG_BIAS": "AVG_BIAS",
    "MAD": "MAD",
    "MAPE": "MAPE_pct",
}
SUPPORTED_EVALUATION_METRICS = tuple(METRIC_COLUMNS)


def score_candidates(forecasts, evaluation_metric=EVALUATION_METRIC[0]):
    """Aggregate horizon forecasts and rank candidates using the selected metric.

    Args:
        forecasts: Forecast records for all candidates and rolling origins.
        evaluation_metric: Metric key used to select and sort model candidates.

    Returns:
        Candidate metrics, including all supported measures, sorted best to worst.
    """
    if evaluation_metric not in METRIC_COLUMNS:
        raise ValueError(
            f"Unknown evaluation metric {evaluation_metric!r}. Choose one of "
            f"{', '.join(metric_columns)}."
        )

    rows = []
    # Combine the forecast steps from each horizon before measuring total error.
    for candidate_id, group in forecasts.groupby("candidate_id"):
        horizon_totals = group.groupby("roll_index", as_index=False).agg(
            actual=("actual", "sum"),
            forecast=("forecast", "sum"),
            horizon_weeks=("horizon", "count"),
        )
        if not horizon_totals["horizon_weeks"].eq(HORIZON_WEEKS).all():
            raise ValueError(
                f"{candidate_id} has a forecast window shorter than "
                f"H={HORIZON_WEEKS}."
            )

        signed_errors = horizon_totals["actual"] - horizon_totals["forecast"]
        errors = signed_errors.abs()
        nonzero_actuals = horizon_totals["actual"] != 0
        mape = (
            100
            * (
                errors.loc[nonzero_actuals]
                / horizon_totals.loc[nonzero_actuals, "actual"].abs()
            ).mean()
        )
        actual_total = horizon_totals["actual"].abs().sum()
        wmape = 100 * errors.sum() / actual_total if actual_total else np.nan
        average_bias = signed_errors.mean()
        mad = errors.mean()
        rows.append(
            {
                "candidate_id": candidate_id,
                "horizon_count": len(horizon_totals),
                "AVG_BIAS": average_bias,
                "MAD": mad,
                "MAPE_pct": mape,
                "WMAPE_pct": wmape,
            }
        )

    scores = pd.DataFrame(rows)
    selected_column = METRIC_COLUMNS[evaluation_metric]
    # Bias is signed, so rank by its magnitude rather than preferring a large negative bias.
    scores["_selection_score"] = (
        scores[selected_column].abs()
        if evaluation_metric == "AVG_BIAS"
        else scores[selected_column]
    )
    tie_breakers = ["MAD", "MAPE_pct", "WMAPE_pct"]
    tie_breakers = [column for column in tie_breakers if column != selected_column]
    return scores.sort_values(
        ["_selection_score"] + tie_breakers,
        na_position="last",
    ).drop(columns="_selection_score").reset_index(drop=True)
