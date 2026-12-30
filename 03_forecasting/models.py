from itertools import product

import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.holtwinters import ExponentialSmoothing, SimpleExpSmoothing

from config import (
    ARIMA_D_VALUES,
    ARIMA_P_VALUES,
    CROSTON_ALPHAS,
    ES_ALPHAS,
    HW_SMOOTHING_VALUES,
    MA_WINDOWS,
    OLS_MAX_LAGS,
    OOS_PROBABILITY_CUTOFF,
    SEASONAL_PERIODS,
)
from utils.data_processing import estimate_oos_features


def forecast_ols(train, future_prices, lag_count):
    """Fit least-squares regression and recursively forecast future weeks.

    Args:
        train: Historical weekly table with ``sales`` and ``price`` columns.
        future_prices: Known selling prices for the forecast horizon.
        lag_count: Number of prior weekly sales observations used as features.

    Returns:
        A NumPy array containing one nonnegative forecast per future week.
    """
    if train["price"].isna().any() or future_prices.isna().any():
        raise ValueError("OLS requires known prices for training and forecast weeks.")

    # Price and OOS status are exogenous features; sales lags are autoregressive features.
    _, _, train_oos = estimate_oos_features(
        train["sales"],
        OOS_PROBABILITY_CUTOFF,
    )
    training_features = {
        "sales": train["sales"].astype(float),
        "price": train["price"].astype(float),
        "oos_flag": train_oos.astype(float),
    }
    for lag in range(1, lag_count + 1):
        training_features[f"lag_{lag}"] = train["sales"].shift(lag).astype(float)
    training = pd.DataFrame(training_features).dropna()
    feature_columns = ["price", "oos_flag"] + [
        f"lag_{lag}" for lag in range(1, lag_count + 1)
    ]
    # Solve an intercept-inclusive least-squares design matrix.
    design = np.column_stack(
        [
            np.ones(len(training)),
            training[feature_columns].to_numpy(),
        ]
    )
    coefficients, _, _, _ = np.linalg.lstsq(
        design,
        training["sales"].to_numpy(),
        rcond=None,
    )

    predictions = []
    history = train["sales"].astype(float).tolist()
    # Recurse through the horizon, using earlier predictions as future lag inputs.
    for price in future_prices.astype(float):
        features = np.array(
            [1.0, price, 0.0]
            + [history[-lag] for lag in range(1, lag_count + 1)]
        )
        prediction = max(float(features @ coefficients), 0.0)
        predictions.append(prediction)
        history.append(prediction)
    return np.asarray(predictions)


def forecast_hw(train_sales, horizon, alpha, beta, gamma):
    """Fit an additive Holt-Winters model and return a bounded forecast.

    Args:
        train_sales: Historical weekly sales series.
        horizon: Number of future weekly observations to forecast.
        alpha: Level smoothing coefficient.
        beta: Trend smoothing coefficient.
        gamma: Seasonal smoothing coefficient.

    Returns:
        A NumPy array of nonnegative seasonal forecasts.
    """
    if len(train_sales) < SEASONAL_PERIODS:
        raise ValueError(
            f"Seasonal HW needs at least {SEASONAL_PERIODS} training weeks."
        )
    if len(train_sales) < 2 * SEASONAL_PERIODS:
        first_season = train_sales.iloc[:SEASONAL_PERIODS].to_numpy(dtype=float)
        initial_level = float(first_season.mean())
        model = ExponentialSmoothing(
            train_sales,
            trend="add",
            seasonal="add",
            seasonal_periods=SEASONAL_PERIODS,
            initialization_method="known",
            initial_level=initial_level,
            initial_trend=0.0,
            initial_seasonal=(first_season - initial_level).tolist(),
        )
    else:
        model = ExponentialSmoothing(
            train_sales,
            trend="add",
            seasonal="add",
            seasonal_periods=SEASONAL_PERIODS,
            initialization_method="estimated",
        )
    fitted = model.fit(
        smoothing_level=alpha,
        smoothing_trend=beta,
        smoothing_seasonal=gamma,
        optimized=False,
    )
    return np.maximum(fitted.forecast(horizon).to_numpy(dtype=float), 0.0)


def forecast_croston(train_sales, horizon, alpha_demand, alpha_interval):
    """Apply the Croston intermittent-demand forecast.

    Args:
        train_sales: Historical weekly sales series with possible zero-demand periods.
        horizon: Number of future weekly observations to forecast.
        alpha_demand: Smoothing coefficient for positive-demand size.
        alpha_interval: Smoothing coefficient for intervals between positive demands.

    Returns:
        A constant NumPy forecast repeated for every future week.
    """
    values = train_sales.to_numpy(dtype=float)
    demand_times = np.flatnonzero(values > 0)
    if len(demand_times) == 0:
        return np.zeros(horizon)

    # Initialize positive demand size and the first interval between demands.
    first_time = demand_times[0]
    demand_size = values[first_time]
    interval = 1.0
    last_demand_time = first_time
    for demand_time in demand_times[1:]:
        gap = float(demand_time - last_demand_time)
        demand_size += alpha_demand * (values[demand_time] - demand_size)
        interval += alpha_interval * (gap - interval)
        last_demand_time = demand_time

    # Croston assumes the estimated mean demand rate is constant across the horizon.
    return np.full(horizon, max(demand_size / interval, 0.0))


def candidate_minimum_training_weeks(candidate):
    """Return the minimum history length needed by a candidate model.

    Args:
        candidate: Candidate dictionary containing its family and parameters.

    Returns:
        Minimum weekly observations required for a meaningful fit.
    """
    family = candidate["model"]
    params = candidate["params"]
    if family == "Naive":
        return 1
    if family == "Mean":
        return 2
    if family == "MA":
        return params["window"]
    if family == "ARIMA":
        p, d, q = params["order"]
        return max(3, p + d + q + 1)
    if family == "ES":
        return 2
    if family == "HW":
        return SEASONAL_PERIODS
    if family == "Croston":
        return 2
    if family == "OLS":
        return 2 * params["lags"] + 3
    raise ValueError(f"Unknown forecast model: {family}")


def build_candidates(available_training_weeks=1):
    """Construct candidates supported by the available training history.

    Returns:
        Candidate dictionaries whose minimum data requirements are met.
    """
    candidates = []

    def add_candidate(family, **params):
        """Create a readable candidate ID and append a model configuration.

        Args:
            family: Model family name, such as Mean or ARIMA.
            **params: Model-specific named parameters.
        """
        parameter_text = ", ".join(
            f"{name}={value:.2f}" if isinstance(value, float) else f"{name}={value}"
            for name, value in params.items()
        )
        candidate_id = f"{family}({parameter_text})" if params else family
        candidates.append(
            {
                "candidate_id": candidate_id,
                "model": family,
                "params": params,
            }
        )

    # Include the single-observation fallback and each configured model grid.
    add_candidate("Naive")
    add_candidate("Mean")
    for window in MA_WINDOWS:
        add_candidate("MA", window=window)
    for p, d, q in product(ARIMA_P_VALUES, ARIMA_D_VALUES, ARIMA_P_VALUES):
        if (p, d, q) != (0, 0, 0):
            add_candidate("ARIMA", order=(p, d, q))
    for alpha in ES_ALPHAS:
        add_candidate("ES", alpha=alpha)
    for alpha, beta, gamma in product(
        HW_SMOOTHING_VALUES,
        HW_SMOOTHING_VALUES,
        HW_SMOOTHING_VALUES,
    ):
        add_candidate("HW", alpha=alpha, beta=beta, gamma=gamma)
    for alpha_demand, alpha_interval in product(
        CROSTON_ALPHAS,
        CROSTON_ALPHAS,
    ):
        add_candidate(
            "Croston",
            alpha_demand=alpha_demand,
            alpha_interval=alpha_interval,
        )
    for lag_count in range(1, OLS_MAX_LAGS + 1):
        add_candidate("OLS", lags=lag_count)
    return [
        candidate
        for candidate in candidates
        if candidate_minimum_training_weeks(candidate) <= available_training_weeks
    ]


def predict_candidate(candidate, train, future):
    """Dispatch one candidate and generate forecasts for a forecast origin.

    Args:
        candidate: Model dictionary containing ``model`` and ``params``.
        train: Historical rows available before the forecast origin.
        future: Future horizon rows, including known prices and actual sales.

    Returns:
        A NumPy array of nonnegative forecast values for the horizon.
    """
    family = candidate["model"]
    params = candidate["params"]
    train_sales = train["sales"].astype(float)
    horizon = len(future)

    # Dispatch model-specific fitting and prediction logic.
    if family == "Naive":
        predictions = np.full(horizon, train_sales.iloc[-1])
    elif family == "Mean":
        predictions = np.full(horizon, train_sales.mean())
    elif family == "MA":
        predictions = np.full(
            horizon,
            train_sales.tail(params["window"]).mean(),
        )
    elif family == "ARIMA":
        predictions = ARIMA(train_sales, order=params["order"]).fit().forecast(
            steps=horizon
        ).to_numpy(dtype=float)
    elif family == "ES":
        fitted = SimpleExpSmoothing(
            train_sales,
            initialization_method="estimated",
        ).fit(smoothing_level=params["alpha"], optimized=False)
        predictions = fitted.forecast(horizon).to_numpy(dtype=float)
    elif family == "HW":
        predictions = forecast_hw(
            train_sales,
            horizon,
            params["alpha"],
            params["beta"],
            params["gamma"],
        )
    elif family == "Croston":
        predictions = forecast_croston(
            train_sales,
            horizon,
            params["alpha_demand"],
            params["alpha_interval"],
        )
    elif family == "OLS":
        predictions = forecast_ols(train, future["price"], params["lags"])
    else:
        raise ValueError(f"Unknown forecast model: {family}")

    return np.maximum(np.asarray(predictions, dtype=float), 0.0)
