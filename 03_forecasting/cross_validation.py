"""Rolling-origin forecast generation for candidate-model evaluation."""

import numpy as np

from config import HORIZON_WEEKS


def evaluate_origins(
    df_weekly,
    origins,
    candidates,
    roll_indices,
    predict_candidate,
    item_id,
    store_id,
):
    """Generate candidate forecasts and actuals for selected rolling origins."""
    records = []
    for roll_index in roll_indices:
        origin = origins[roll_index]
        train = df_weekly.iloc[:origin].copy()
        future = df_weekly.iloc[origin : origin + HORIZON_WEEKS].copy()
        for candidate in candidates:
            predictions = predict_candidate(candidate, train, future)
            if len(predictions) != len(future) or not np.isfinite(predictions).all():
                raise ValueError(
                    f"Invalid forecast from {candidate['candidate_id']} at "
                    f"{future['week'].iloc[0].date()} for {item_id} at {store_id}."
                )
            for step, (row_index, prediction) in enumerate(
                zip(future.index, predictions),
                start=1,
            ):
                records.append(
                    {
                        "candidate_id": candidate["candidate_id"],
                        "model": candidate["model"],
                        "roll_index": roll_index,
                        "forecast_origin": train["week"].iloc[-1],
                        "horizon": step,
                        "week": df_weekly.loc[row_index, "week"],
                        "actual": float(df_weekly.loc[row_index, "sales"]),
                        "forecast": float(prediction),
                    }
                )
    return records
