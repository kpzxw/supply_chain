"""Render structured evaluation results as a self-contained HTML report."""

import html
from io import BytesIO

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
from plotly.offline import get_plotlyjs
from plotly.subplots import make_subplots

from config import (
    ANNUAL_HOLDING_COST_RATE,
    ARIMA_D_VALUES,
    ARIMA_P_VALUES,
    CROSTON_ALPHAS,
    DATA_DIR,
    DEFAULT_LEAD_TIME_WEEKS,
    DEFAULT_ORDER_MULTIPLE,
    DEFAULT_TARGET_SERVICE_LEVEL,
    EVALUATION_METRIC,
    EVALUATION_STORES,
    EVALUATION_SALES_PATH,
    EVALUATION_WEEKS,
    ES_ALPHAS,
    HORIZON_WEEKS,
    HW_SMOOTHING_VALUES,
    MA_WINDOWS,
    MODEL_SELECTION_WEEKS,
    MOQ_DEMAND_COVERAGE_WEEKS,
    OOS_PROBABILITY_CUTOFF,
    OLS_MAX_LAGS,
    PRODUCT_SAMPLE_SEED,
    PRODUCTS_PER_STORE,
    RACE_KEEP_FRACTION,
    RACE_MIN_CANDIDATES,
    RACE_ROLLS_PER_STAGE,
    REVIEW_PERIOD_WEEKS,
    ROLL_STEP_WEEKS,
    SEASONAL_PERIODS,
    SERVICE_LEVEL_TARGETS,
    SERVICE_LEVEL_METRIC,
    TARGET_SERVICE_LEVEL_METRIC,
    SELL_PRICES_PATH,
    STOCKOUT_PENALTY_MULTIPLIER,
    LEAD_TIME_DATA_PATH,
    VALIDATION_SALES_PATH,
    WEEKLY_HOLDING_COST_RATE,
)
from forecasting.metrics import SUPPORTED_EVALUATION_METRICS
from utils.rolling_windows import resolve_rolling_window


def build_graphs(aggregate):
    """Build interactive aggregate evaluation charts."""
    metrics = (
        aggregate["evaluation_metric"].dropna().astype(str).unique().tolist()
        if "evaluation_metric" in aggregate
        else []
    )
    targets = list(SERVICE_LEVEL_TARGETS)
    charts = {}

    figure = go.Figure()
    for metric in metrics:
        rows = aggregate.loc[aggregate["evaluation_metric"] == metric].sort_values(
            "target_service_level"
        )
        figure.add_trace(
            go.Scatter(
                x=rows["target_service_level"],
                y=rows["total_cost"],
                mode="lines+markers",
                name=metric,
                hovertemplate=(
                    "Target service: %{x:.2%}<br>"
                    "Total cost: %{y:.12g}<extra>%{fullData.name}</extra>"
                ),
            )
        )
    figure.update_layout(
        title="Evaluation cost by expected cycle-service target and forecast metric",
        xaxis_title="Expected cycle-service level target",
        yaxis_title="Evaluation total cost",
        hovermode="x unified",
    )
    charts["cost_by_service"] = _interactive_chart(figure)

    figure = go.Figure()
    if targets:
        figure.add_trace(
            go.Scatter(
                x=[min(targets), max(targets)],
                y=[min(targets), max(targets)],
                mode="lines",
                line={"dash": "dash", "color": "black"},
                name="Target",
                hovertemplate=(
                    "Target service: %{x:.2%}<br>"
                    "Reference: %{y:.2%}<extra>%{fullData.name}</extra>"
                ),
            )
        )
    for metric in metrics:
        rows = aggregate.loc[aggregate["evaluation_metric"] == metric].sort_values(
            "target_service_level"
        )
        figure.add_trace(
            go.Scatter(
                x=rows["target_service_level"],
                y=rows["achieved_service_level"],
                mode="lines+markers",
                name=metric,
                hovertemplate=(
                    "Target service: %{x:.2%}<br>"
                    "Achieved fill rate: %{y:.2%}<extra>%{fullData.name}</extra>"
                ),
            )
        )
    figure.update_layout(
        title="Expected target versus achieved fill rate",
        xaxis_title="Expected cycle-service level target",
        yaxis_title="Achieved fill rate",
        hovermode="closest",
    )
    if targets:
        figure.update_xaxes(range=[min(targets) - 0.01, max(targets) + 0.01])
        figure.update_yaxes(range=[min(targets) - 0.01, 1.01])
    charts["service_level"] = _interactive_chart(figure)

    figure = go.Figure()
    for target in targets:
        rows = aggregate.loc[
            aggregate["target_service_level"] == target
        ].set_index("evaluation_metric")
        available_metrics = [name for name in metrics if name in rows.index]
        figure.add_trace(
            go.Bar(
                x=available_metrics,
                y=[rows.loc[name, "total_cost"] for name in available_metrics],
                name=f"{target:.0%}",
                hovertemplate=(
                    "Selection metric: %{x}<br>"
                    "Total cost: %{y:.12g}<extra>%{fullData.name}</extra>"
                ),
            )
        )
    figure.update_layout(
        title="Evaluation cost by forecast metric",
        xaxis_title="Model-selection metric",
        yaxis_title="Evaluation total cost",
        barmode="group",
    )
    charts["cost_by_metric"] = _interactive_chart(figure)
    return charts


def build_html_report(summary, aggregate, data_overview, graph_images, highlights):
    """Build the report using result tables and metadata supplied by evaluation."""
    plotly_js = get_plotlyjs()
    selection_window_weeks, selection_origin_count = resolve_rolling_window(
        MODEL_SELECTION_WEEKS,
        HORIZON_WEEKS,
        ROLL_STEP_WEEKS,
        "MODEL_SELECTION_WEEKS",
    )
    evaluation_window_weeks, evaluation_origin_count = resolve_rolling_window(
        EVALUATION_WEEKS,
        HORIZON_WEEKS,
        ROLL_STEP_WEEKS,
        "EVALUATION_WEEKS",
    )
    window_adjustments = []
    for name, requested, effective, origin_count in (
        (
            "MODEL_SELECTION_WEEKS",
            MODEL_SELECTION_WEEKS,
            selection_window_weeks,
            selection_origin_count,
        ),
        (
            "EVALUATION_WEEKS",
            EVALUATION_WEEKS,
            evaluation_window_weeks,
            evaluation_origin_count,
        ),
    ):
        if requested != effective:
            window_adjustments.append(
                f"<li><strong>{name} adjusted:</strong> requested "
                f"{requested} weeks; evaluating the latest {effective} weeks "
                f"over {origin_count} complete rolling origins.</li>"
            )
    window_warning_html = (
        '<div class="status"><strong>Window alignment warning:</strong><ul>'
        + "".join(window_adjustments)
        + "</ul></div>"
        if window_adjustments
        else ""
    )
    selection_columns = [
        "item_id",
        "store_id",
        "evaluation_metric",
        "selected_model",
        "selected_model_parameters_json",
        "model_selection_metric_value",
        "exhaustive_selected_model",
        "exhaustive_metric_value",
        "model_selection_rolling_origins",
        "eligible_candidate_count",
    ]
    forecast_columns = [
        "item_id",
        "store_id",
        "evaluation_metric",
        "evaluation_forecast_WMAPE_pct",
        "evaluation_forecast_MAPE_pct",
        "evaluation_forecast_MAD",
        "evaluation_forecast_AVG_BIAS",
    ]
    inventory_columns = [
        "item_id",
        "store_id",
        "evaluation_metric",
        "target_service_level",
        "lead_time_weeks",
        "review_period_weeks",
        "protection_period_weeks",
        "z_value",
        "minimum_order_quantity",
        "order_multiple",
        "initial_protection_error_sigma",
    ]
    final_columns = [
        "item_id",
        "store_id",
        "evaluation_metric",
        "target_service_level",
        "selected_model",
        "z_value",
        "minimum_order_quantity",
        "order_multiple",
        "achieved_service_level",
        "total_demand",
        "unmet_units",
        "holding_cost",
        "stockout_cost",
        "purchase_cost",
        "total_cost",
    ]

    def table(frame, columns=None):
        if columns is not None:
            frame = frame.loc[:, columns]
        return frame.to_html(
            index=False,
            border=0,
            classes="data-table",
            escape=True,
            float_format=lambda value: f"{value:,.4f}",
        )

    def image(name, alt, caption):
        return (
            f'<figure><div role="img" aria-label="{html.escape(alt, quote=True)}">'
            f"{graph_images[name]}</div>"
            f"<figcaption>{html.escape(caption)}</figcaption></figure>"
        )

    selection = summary[selection_columns].drop_duplicates().sort_values(
        ["item_id", "store_id", "evaluation_metric"]
    )
    forecasts = summary[forecast_columns].drop_duplicates().sort_values(
        ["item_id", "store_id", "evaluation_metric"]
    )
    inventory = summary[inventory_columns].drop_duplicates().sort_values(
        ["item_id", "store_id", "evaluation_metric", "target_service_level"]
    )
    final_results = summary[final_columns].sort_values(
        ["item_id", "store_id", "evaluation_metric", "target_service_level"]
    )

    executive_summary = (
        f"The primary model-selection metric is "
        f"{html.escape(str(highlights['evaluation_metric']))} at a "
        f"{highlights['target_service_level']:.0%} cycle-service expectation. "
        f"The simulated achieved fill rate is "
        f"{highlights['achieved_service_level']:.1%} and total cost is "
        f"{highlights['total_cost']:,.2f}."
    )

    missing_price_count = data_overview["missing_price_matches"]
    data_rows = [
        {
            "item_id": item["item_id"],
            "store_id": item["store_id"],
            "daily_observations": item["daily_observations"],
            "missing_sales_values": item["missing_sales_values"],
            "usable_weeks": item["usable_weeks"],
            "training_weeks": item["training_weeks"],
            "training_period": f"{item['training_start']} to {item['training_end']}",
            "selection_period": (
                f"{item['selection_start']} to {item['selection_end']}"
            ),
            "evaluation_period": (
                f"{item['evaluation_start']} to {item['evaluation_end']}"
            ),
            "missing_price_matches": item["missing_prices"],
        }
        for item in data_overview["series"]
    ]
    model_families = (
        "Naive, Mean, moving average, ARIMA, simple exponential smoothing, "
        "Holt-Winters, Croston, and OLS"
    )
    selection_details = (
        f"Rolling origins use an {HORIZON_WEEKS}-week horizon and a "
        f"{ROLL_STEP_WEEKS}-week step. Racing processes up to "
        f"{RACE_ROLLS_PER_STAGE} origins per stage, retains at least "
        f"{RACE_MIN_CANDIDATES} candidates and otherwise the top "
        f"{RACE_KEEP_FRACTION:.0%} for later stages."
    )

    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Demand Forecasting and Inventory Evaluation</title>
  <script>{plotly_js}</script>
  <style>
    :root {{ color-scheme: light; }}
    body {{ color: #202124; font: 15px/1.55 Arial, sans-serif; margin: 2rem auto; max-width: 1240px; padding: 0 1rem; }}
    h1, h2 {{ color: #17365d; }}
    h2 {{ border-bottom: 1px solid #d5d9de; padding-bottom: .35rem; }}
    section {{ margin: 2.2rem 0; }}
    .toc, .summary {{ background: #f3f6fa; border-radius: 6px; padding: 1rem 1.4rem; }}
    .data-table {{ border-collapse: collapse; font-size: .88rem; width: 100%; }}
    .data-table th, .data-table td {{ border: 1px solid #d5d9de; padding: .45rem .6rem; text-align: left; vertical-align: top; }}
    .data-table th {{ background: #edf2f7; }}
    .table-wrap {{ overflow-x: auto; }}
    figure {{ margin: 1.5rem 0; }}
    figure img {{ height: auto; max-width: 100%; }}
    figcaption {{ color: #555; }}
    code {{ overflow-wrap: anywhere; }}
  </style>
</head>
<body>
  <h1>Demand Forecasting and Inventory Evaluation</h1>
  <p>Self-contained evaluation report; charts are embedded and no external assets are required.</p>

  <nav class="toc" aria-label="Table of contents">
    <strong>Contents</strong>
    <ol>
      <li><a href="#summary">Executive summary</a></li>
      <li><a href="#data">Data overview</a></li>
      <li><a href="#forecast-method">Forecasting methodology</a></li>
      <li><a href="#forecast-results">Forecasting results</a></li>
      <li><a href="#inventory-method">Inventory optimization methodology</a></li>
      <li><a href="#inventory-results">Inventory optimization results</a></li>
      <li><a href="#backtesting">Final backtesting results</a></li>
      <li><a href="#conclusions">Conclusions and limitations</a></li>
    </ol>
  </nav>

  <section id="summary">
    <h2>A. Executive Summary</h2>
    <div class="summary">
      <p>The workflow compares rolling-origin demand forecasts, applies the service-level order-up-to formula, then evaluates the selected policies on later data.</p>
      <p>{executive_summary}</p>
      <p>Results cover {data_overview["product_count"]} configured product-store series and {data_overview["scenario_count"]} product/metric/service-target scenarios.</p>
    </div>
  </section>

  <section id="data">
    <h2>B. Data Overview</h2>
    <ul>
      <li>Historical sales: <code>{html.escape(str(VALIDATION_SALES_PATH))}</code></li>
      <li>Evaluation sales: <code>{html.escape(str(EVALUATION_SALES_PATH))}</code></li>
      <li>Calendar: <code>{html.escape(str(DATA_DIR / "calendar.csv"))}</code></li>
      <li>Selling prices: <code>{html.escape(str(SELL_PRICES_PATH))}</code></li>
      <li>Rows are processed for the configured product-store pairs; weekly aggregation starts at each series' first positive-demand week. The report table counts raw daily observations and missing sales cells.</li>
        <li>Optional per-product lead times: <code>{html.escape(str(LEAD_TIME_DATA_PATH))}</code>.</li>
      <li>The evaluation file's shared validation prefix is checked against the historical sales file before evaluation.</li>
      <li>Missing weekly price matches: {missing_price_count}. Evaluation stops with an error if a processed series has any missing price.</li>
    </ul>
    <p>Per-series periods and observation counts:</p>
    <div class="table-wrap">{table(pd.DataFrame(data_rows))}</div>
  </section>

  <section id="forecast-method">
    <h2>C. Forecasting Methodology</h2>
    <p>Configured candidate families: {model_families}. Naive repeats the latest observed demand; Mean uses the historical mean; MA uses a trailing window; ARIMA models autoregressive, differencing, and moving-average terms; ES is simple exponential smoothing; Holt-Winters uses additive trend and seasonality; Croston estimates intermittent demand size and interval; OLS uses demand lags, price, and an out-of-stock indicator. For the out-of-stock feature, zero-run probability is estimated as <code>p_zero ** run_length</code>; a zero run is flagged when that probability is below {OOS_PROBABILITY_CUTOFF:g}.</p>
    <p>Configured parameter grids include MA windows {MA_WINDOWS}; ARIMA p/q {ARIMA_P_VALUES} and d {ARIMA_D_VALUES}; ES alpha {ES_ALPHAS}; Holt-Winters alpha/beta/gamma {HW_SMOOTHING_VALUES}; Croston alphas {CROSTON_ALPHAS}; and OLS lags 1–{OLS_MAX_LAGS}. Candidates are filtered by minimum training-history requirements, so eligible families can vary by series; the table reports each eligible candidate count. {selection_details} Candidates are ranked by the selected metric, with the exhaustive pass retained as a reference and the racing winner used for downstream inventory simulation.</p>
    <p>The forecast-selection window is {MODEL_SELECTION_WEEKS} requested weeks ({selection_window_weeks} evaluated across {selection_origin_count} rolling origins). The final evaluation window is {EVALUATION_WEEKS} requested weeks ({evaluation_window_weeks} evaluated across {evaluation_origin_count} rolling origins). Selection minimizes the chosen metric; signed average bias is ranked by its absolute value. Ties are broken using the remaining metrics in MAD, MAPE, then WMAPE order.</p>
    {window_warning_html}
    <ul>
      <li>WMAPE: 100 × sum of absolute horizon-total errors / sum of absolute horizon-total actuals.</li>
      <li>MAPE: mean percentage absolute error across nonzero horizon-total actuals.</li>
      <li>MAD: mean absolute horizon-total error.</li>
      <li>Average bias: mean (actual minus forecast) horizon-total error.</li>
    </ul>
    <p>Available selection metrics: {html.escape(", ".join(SUPPORTED_EVALUATION_METRICS))}. Selected metrics: {html.escape(", ".join(EVALUATION_METRIC))}. The first selected metric, {html.escape(EVALUATION_METRIC[0])}, anchors report summaries.</p>
  </section>

  <section id="forecast-results">
    <h2>D. Forecasting Results</h2>
    <p>The model-selection table shows the racing winner and exhaustive-reference winner from the historical selection period. Accuracy below is measured on rolling forecasts in the later evaluation period.</p>
    <h3>Selected models</h3>
    <div class="table-wrap">{table(selection)}</div>
    <h3>Out-of-sample forecast accuracy</h3>
    <div class="table-wrap">{table(forecasts)}</div>
  </section>

  <section id="inventory-method">
    <h2>E. Inventory Policy Methodology</h2>
    <p>Inventory uses periodic order-up-to reviews. For the requested cycle-service expectation, target stock is <code>S = protection_forecast + z * sigma</code>, where <code>z</code> is the standard-normal quantile and <code>sigma</code> is the estimated cumulative protection-period forecast-error standard deviation. Opening stock uses the same formula. Unmet demand is treated as lost sales.</p>
    <p>The error standard deviation is the sample standard deviation (<code>ddof=1</code>) of rolling cumulative actual-minus-forecast protection-period errors. At each review, stock is rounded up to whole units. A positive replenishment order is rounded up to satisfy both the minimum order quantity and order multiple.</p>
    <ul>
      <li>Review period: {REVIEW_PERIOD_WEEKS} weeks; default lead time: {DEFAULT_LEAD_TIME_WEEKS} weeks, with optional per-product settings.</li>
      <li>Targets: {", ".join(f"{target:.0%}" for target in SERVICE_LEVEL_TARGETS)} expected cycle-service levels. The target grid is configured in the evaluation; an optional <code>target_service_level</code> value in the lead-time file is not used to replace it. Simulated achieved fill rate is reported separately.</li>
      <li>Default MOQ: ceiling of {MOQ_DEMAND_COVERAGE_WEEKS} weeks of historical average demand; default order multiple: {DEFAULT_ORDER_MULTIPLE} units. Both can be overridden per product-store in <code>lead_times.csv</code> using <code>minimum_order_quantity</code> and <code>order_multiple</code>.</li>
      <li>Holding cost: weekly rate {WEEKLY_HOLDING_COST_RATE:.6f} × sell price × ending inventory (annual rate {ANNUAL_HOLDING_COST_RATE:.0%}).</li>
      <li>Purchase cost: sell price × order quantity.</li>
      <li>Stockout cost: {STOCKOUT_PENALTY_MULTIPLIER:.1f} × sell price × unmet units.</li>
    </ul>
  </section>

  <section id="inventory-results">
    <h2>F. Inventory Policy Results</h2>
    <p>Inventory targets use the configured normal-quantile formula; final costs and achieved fill rates are evaluated on the later window.</p>
    <div class="table-wrap">{table(inventory)}</div>
  </section>

  <section id="backtesting">
    <h2>G. Final Backtesting Results</h2>
    <p>Inventory cost components and achieved service are reported for the final evaluation window. Aggregate service is demand-weighted.</p>
    <h3>Product-store results</h3>
    <div class="table-wrap">{table(final_results)}</div>
    <h3>Aggregate results</h3>
    <div class="table-wrap">{table(aggregate)}</div>
    {image("cost_by_service", "Evaluation cost by expected cycle-service target and forecast metric", "Evaluation total cost by service target and model-selection metric.")}
    {image("service_level", "Expected cycle-service target versus achieved fill rate", "Aggregate achieved fill rate compared with the modeled cycle-service target.")}
    {image("cost_by_metric", "Evaluation cost by forecast metric", "Evaluation total cost by model-selection metric and service target.")}
  </section>

  <section id="conclusions">
    <h2>H. Conclusions and Limitations</h2>
    <p>{executive_summary}</p>
    <p>This report only describes the configured product-store series and available historical/evaluation files. No external benchmark is configured, so benchmark comparisons are unavailable. Results should not be generalized to unprocessed products or stores.</p>
  </section>
</body>
</html>
"""


def _finite_values(frame, column):
    if column not in frame:
        return np.array([], dtype=float)
    values = pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=float)
    return values[np.isfinite(values)]


def _figure_png(draw, figsize=(7, 4)):
    figure = plt.figure(figsize=figsize)
    draw(figure)
    figure.tight_layout()
    image = BytesIO()
    figure.savefig(image, format="png", dpi=135, bbox_inches="tight")
    plt.close(figure)
    return image.getvalue()


def _interactive_chart(figure):
    figure.update_layout(
        template="plotly_white",
        autosize=True,
        margin={"l": 65, "r": 30, "t": 65, "b": 65},
        hoverlabel={"namelength": -1},
    )
    return pio.to_html(
        figure,
        full_html=False,
        include_plotlyjs=False,
        config={"responsive": True, "displaylogo": False},
    )


def _histogram(values, title, xlabel):
    def draw(figure):
        axis = figure.subplots()
        if len(values):
            axis.hist(values, bins="auto", color="#3b6ea8", edgecolor="white")
        else:
            axis.text(0.5, 0.5, "No valid data", ha="center", va="center")
        axis.set(title=title, xlabel=xlabel, ylabel="Number of products")
        axis.grid(True, axis="y", alpha=0.25)

    return _figure_png(draw)


def _interactive_histogram(values, title, xlabel):
    figure = go.Figure()
    if len(values):
        figure.add_trace(
            go.Histogram(
                x=values,
                marker={"color": "#3b6ea8", "line": {"color": "white", "width": 1}},
                hovertemplate=(
                    f"{xlabel}: %{{x:.12g}}<br>"
                    "Products in bin: %{y}<extra></extra>"
                ),
            )
        )
    else:
        figure.add_annotation(
            text="No valid data",
            x=0.5,
            y=0.5,
            xref="paper",
            yref="paper",
            showarrow=False,
        )
    figure.update_layout(
        title=title,
        xaxis_title=xlabel,
        yaxis_title="Number of products",
        bargap=0.08,
    )
    return _interactive_chart(figure)


_SELECTION_SCORE_COLUMNS = {
    "WMAPE": ("evaluation_forecast_WMAPE_pct", "WMAPE (%)", False),
    "MAPE": ("evaluation_forecast_MAPE_pct", "MAPE (%)", False),
    "MAD": ("evaluation_forecast_MAD", "MAD (units per horizon)", False),
    "AVG_BIAS": (
        "evaluation_forecast_AVG_BIAS",
        "Absolute AVG_BIAS (units per horizon)",
        True,
    ),
}


def _forecast_selection_summary(forecasting_results):
    """Summarize each selection criterion using its own held-out test score."""
    rows = []
    for selection_metric in EVALUATION_METRIC:
        selected = forecasting_results.loc[
            forecasting_results.get(
                "evaluation_metric",
                pd.Series(dtype=str),
            ).eq(selection_metric)
        ]
        column, score_definition, absolute_score = _SELECTION_SCORE_COLUMNS[
            selection_metric
        ]
        scores = _finite_values(selected, column)
        if absolute_score:
            scores = np.abs(scores)
        row = {
            "Model-selection metric": selection_metric,
            "Test score definition": score_definition,
            "Product-store series": len(scores),
            "Mean test score": float(np.mean(scores)) if len(scores) else np.nan,
            "Median test score": float(np.median(scores)) if len(scores) else np.nan,
        }
        rows.append(row)
    return pd.DataFrame(rows)


def _aggregate_inventory_scenarios(inventory_results):
    """Aggregate inventory costs and demand-weighted fill rate by scenario."""
    group_columns = ["evaluation_metric", "target_service_level"]
    if inventory_results.empty or not set(group_columns).issubset(
        inventory_results.columns
    ):
        return pd.DataFrame(
            columns=group_columns
            + [
                "product_store_series",
                "total_cost",
                "holding_cost",
                "stockout_cost",
                "purchase_cost",
                "total_demand",
                "unmet_units",
                "achieved_service_level",
            ]
        )

    frame = inventory_results.copy()
    numeric_columns = (
        "total_cost",
        "holding_cost",
        "stockout_cost",
        "purchase_cost",
        "total_demand",
        "unmet_units",
    )
    for column in numeric_columns:
        frame[column] = pd.to_numeric(
            frame.get(column, pd.Series(np.nan, index=frame.index)),
            errors="coerce",
        )
    aggregations = {
        column: (column, "sum")
        for column in numeric_columns
    }
    aggregations["product_store_series"] = (
        "item_id" if "item_id" in frame else "total_cost",
        "count",
    )
    summary = frame.groupby(group_columns, as_index=False).agg(**aggregations)
    summary["achieved_service_level"] = np.where(
        summary["total_demand"].eq(0),
        1.0,
        1.0 - summary["unmet_units"] / summary["total_demand"],
    )
    return summary


def _forecast_origin_totals(records):
    """Return actual and forecast totals per rolling-origin horizon."""
    if "roll_index" in records:
        numeric_records = records.copy()
        numeric_records["roll_index"] = pd.to_numeric(
            numeric_records["roll_index"],
            errors="coerce",
        )
        for column in ("actual", "forecast"):
            numeric_records[column] = pd.to_numeric(
                numeric_records[column],
                errors="coerce",
            )
        valid = (
            numeric_records["roll_index"].notna()
            & numeric_records["actual"].notna()
            & numeric_records["forecast"].notna()
        )
        return (
            numeric_records.loc[valid]
            .groupby("roll_index", as_index=False)
            .agg(actual=("actual", "sum"), forecast=("forecast", "sum"))
            .sort_values("roll_index")
        )

    totals = []
    for origin, row in enumerate(records.itertuples(index=False)):
        actual = np.asarray(row.actual, dtype=float).reshape(-1)
        forecast = np.asarray(row.forecast, dtype=float).reshape(-1)
        if actual.size != forecast.size:
            raise ValueError(
                "Forecast example actual and forecast values have different lengths."
            )
        valid = np.isfinite(actual) & np.isfinite(forecast)
        if valid.any():
            totals.append(
                {
                    "roll_index": origin,
                    "actual": float(actual[valid].sum()),
                    "forecast": float(forecast[valid].sum()),
                }
            )
    return pd.DataFrame(totals, columns=["roll_index", "actual", "forecast"])


def build_report_charts(
    forecasting_results,
    inventory_results,
    execution_summary,
    examples,
    metric,
    error_column,
    target_service_level,
):
    """Create evaluation comparisons, summaries, and selected forecast examples."""
    images = {}
    average_demand = _finite_values(execution_summary, "average_weekly_demand")
    demand_std = _finite_values(execution_summary, "weekly_demand_std")
    error_axis_label = (
        f"{metric} (%)"
        if metric in {"MAPE", "WMAPE"}
        else (
            "Absolute average bias (units per forecast horizon)"
            if metric == "AVG_BIAS"
            else "MAD (units per forecast horizon)"
        )
    )
    metric_results = forecasting_results.loc[
        forecasting_results.get(
            "evaluation_metric",
            pd.Series(dtype=str),
        ).eq(metric)
    ].copy()
    errors = _finite_values(metric_results, error_column)

    images["average_demand"] = _histogram(
        average_demand,
        "Average weekly demand across product-store series",
        "Average units per week",
    )
    images["demand_variability"] = _histogram(
        demand_std,
        "Weekly demand variability across product-store series",
        "Weekly demand standard deviation (units)",
    )
    images["forecast_error"] = _histogram(
        errors,
        f"Out-of-sample {metric} distribution",
        error_axis_label,
    )

    def model_count_chart(figure):
        axis = figure.subplots()
        if "selected_model_family" not in metric_results or metric_results.empty:
            axis.text(0.5, 0.5, "No valid data", ha="center", va="center")
        else:
            counts = metric_results.groupby(
                "selected_model_family"
            )[["item_id", "store_id"]].size().sort_values(ascending=False)
            axis.bar(counts.index.astype(str), counts.values, color="#3b6ea8")
            axis.tick_params(axis="x", rotation=25)
        axis.set(
            title=f"Selected forecasting models ({metric} selection)",
            xlabel="Selected model family",
            ylabel="Number of products",
        )
        axis.grid(True, axis="y", alpha=0.25)

    images["model_counts"] = _figure_png(model_count_chart)

    def model_error_boxplot(figure):
        axis = figure.subplots()
        box_data = []
        labels = []
        if (
            "selected_model_family" in metric_results
            and error_column in metric_results
        ):
            for family, group in metric_results.groupby("selected_model_family"):
                values = _finite_values(group, error_column)
                if len(values):
                    labels.append(str(family))
                    box_data.append(values)
        if box_data:
            axis.boxplot(box_data, tick_labels=labels, showfliers=False)
            axis.tick_params(axis="x", rotation=25)
        else:
            axis.text(0.5, 0.5, "No valid data", ha="center", va="center")
        axis.set(
            title=f"Out-of-sample {metric} by selected model",
            xlabel="Selected model family",
            ylabel=error_axis_label,
        )
        axis.grid(True, axis="y", alpha=0.25)

    images["forecast_error_by_model"] = _figure_png(model_error_boxplot)

    inventory_scenario = inventory_results.loc[
        inventory_results.get(
            "evaluation_metric",
            pd.Series(dtype=str),
        ).eq(metric)
        & np.isclose(
            pd.to_numeric(
                inventory_results.get(
                    "target_service_level",
                    pd.Series(dtype=float),
                ),
                errors="coerce",
            ),
            target_service_level,
        )
    ].copy()
    inventory_summary = _aggregate_inventory_scenarios(inventory_results)

    def cost_composition(figure):
        axis = figure.subplots()
        labels = []
        values = []
        for column, label in (
            ("holding_cost", "Holding"),
            ("stockout_cost", "Stockout / lost sales"),
            ("purchase_cost", "Purchases"),
        ):
            if column in inventory_scenario:
                total = pd.to_numeric(
                    inventory_scenario[column],
                    errors="coerce",
                ).sum(min_count=1)
                if pd.notna(total):
                    labels.append(label)
                    values.append(float(total))
        if values:
            axis.bar(labels, values, color=["#3b6ea8", "#cf6b62", "#7d9d76"][:len(values)])
        else:
            axis.text(0.5, 0.5, "No valid data", ha="center", va="center")
        axis.set(
            title="Final evaluation cost composition",
            ylabel="Cost (dataset price units)",
        )
        axis.grid(True, axis="y", alpha=0.25)

    images["cost_composition"] = _figure_png(cost_composition)
    images["service_level"] = _histogram(
        _finite_values(inventory_scenario, "achieved_service_level"),
        "Achieved fill rate across products",
        "Achieved fill rate (proportion)",
    )

    def target_vs_achieved_by_metric(figure):
        axis = figure.subplots()
        targets = sorted(
            _finite_values(inventory_summary, "target_service_level").tolist()
        )
        if not targets:
            axis.text(0.5, 0.5, "No valid data", ha="center", va="center")
        else:
            axis.plot(
                targets,
                targets,
                linestyle="--",
                color="#555555",
                label="Target reference",
            )
            for selection_metric in EVALUATION_METRIC:
                rows = inventory_summary.loc[
                    inventory_summary["evaluation_metric"].eq(selection_metric)
                ].sort_values("target_service_level")
                if not rows.empty:
                    axis.plot(
                        rows["target_service_level"],
                        rows["achieved_service_level"],
                        marker="o",
                        label=selection_metric,
                    )
            axis.set_xlim(min(targets) - 0.01, max(targets) + 0.01)
            axis.set_ylim(min(targets) - 0.01, 1.01)
            axis.legend(title="Model-selection metric")
        axis.set(
            title="Target cycle service versus achieved fill rate",
            xlabel="Target cycle-service expectation",
            ylabel="Demand-weighted achieved fill rate",
        )
        axis.grid(True, alpha=0.25)

    images["target_vs_achieved_by_metric"] = _figure_png(
        target_vs_achieved_by_metric
    )

    def service_by_metric(figure):
        axis = figure.subplots()
        rows = inventory_summary.loc[
            np.isclose(
                inventory_summary["target_service_level"],
                target_service_level,
            )
        ].set_index("evaluation_metric")
        metrics = [
            name for name in EVALUATION_METRIC if name in rows.index
        ]
        if metrics:
            values = [rows.loc[name, "achieved_service_level"] for name in metrics]
            positions = np.arange(len(metrics))
            axis.bar(positions, values, color="#3b6ea8")
            axis.axhline(
                target_service_level,
                linestyle="--",
                color="#cf6b62",
                label="Target",
            )
            axis.set_xticks(positions, labels=metrics)
            axis.set_ylim(0, 1.02)
            axis.legend()
        else:
            axis.text(0.5, 0.5, "No valid data", ha="center", va="center")
        axis.set(
            title=f"Achieved fill rate by selection metric ({target_service_level:.0%} target)",
            xlabel="Model-selection metric",
            ylabel="Demand-weighted achieved fill rate",
        )
        axis.grid(True, axis="y", alpha=0.25)

    images["service_by_metric"] = _figure_png(service_by_metric)

    def cost_by_service_metric(figure):
        axis = figure.subplots()
        has_data = False
        for selection_metric in EVALUATION_METRIC:
            rows = inventory_summary.loc[
                inventory_summary["evaluation_metric"].eq(selection_metric)
            ].sort_values("target_service_level")
            if not rows.empty:
                axis.plot(
                    rows["target_service_level"],
                    rows["total_cost"],
                    marker="o",
                    label=selection_metric,
                )
                has_data = True
        if has_data:
            axis.legend(title="Model-selection metric")
        else:
            axis.text(0.5, 0.5, "No valid data", ha="center", va="center")
        axis.set(
            title="Total inventory cost by service target",
            xlabel="Target cycle-service expectation",
            ylabel="Evaluation total cost",
        )
        axis.grid(True, alpha=0.25)

    images["cost_by_service_metric"] = _figure_png(cost_by_service_metric)

    def cost_by_metric(figure):
        axis = figure.subplots()
        rows = inventory_summary.loc[
            np.isclose(
                inventory_summary["target_service_level"],
                target_service_level,
            )
        ].set_index("evaluation_metric")
        metrics = [
            name for name in EVALUATION_METRIC if name in rows.index
        ]
        cost_columns = (
            ("holding_cost", "Holding", "#3b6ea8"),
            ("stockout_cost", "Stockout / lost sales", "#cf6b62"),
            ("purchase_cost", "Purchases", "#7d9d76"),
        )
        if metrics:
            positions = np.arange(len(metrics))
            bottom = np.zeros(len(metrics))
            for column, label, color in cost_columns:
                values = np.asarray(
                    [rows.loc[name, column] for name in metrics],
                    dtype=float,
                )
                axis.bar(
                    positions,
                    values,
                    bottom=bottom,
                    label=label,
                    color=color,
                )
                bottom += values
            axis.set_xticks(positions, labels=metrics)
            axis.legend()
        else:
            axis.text(0.5, 0.5, "No valid data", ha="center", va="center")
        axis.set(
            title=f"Cost by selection metric ({target_service_level:.0%} target)",
            xlabel="Model-selection metric",
            ylabel="Evaluation total cost",
        )
        axis.grid(True, axis="y", alpha=0.25)

    images["cost_by_metric"] = _figure_png(cost_by_metric)

    for label in ("best", "worst"):
        example = examples.get(label)

        def forecast_origin_plot(figure, example=example, label=label):
            actual_axis, difference_axis = figure.subplots(2, 1, sharex=True)
            if example is None or example["records"].empty:
                actual_axis.text(
                    0.5,
                    0.5,
                    "No valid example",
                    ha="center",
                    va="center",
                )
                actual_axis.set_title(f"{label.title()} forecast example")
                difference_axis.set_xlabel("Rolling forecast origin")
                return
            origins = _forecast_origin_totals(example["records"])
            if origins.empty:
                actual_axis.text(
                    0.5,
                    0.5,
                    "No valid forecast totals",
                    ha="center",
                    va="center",
                )
                difference_axis.set_xlabel("Rolling forecast origin")
                return

            positions = np.arange(len(origins))
            actual = origins["actual"].to_numpy(dtype=float)
            forecast = origins["forecast"].to_numpy(dtype=float)
            differences = actual - forecast
            actual_axis.plot(
                positions,
                actual,
                marker="o",
                label="Actual horizon total",
                color="#3b6ea8",
            )
            actual_axis.plot(
                positions,
                forecast,
                marker="o",
                label="Forecast horizon total",
                color="#cf6b62",
            )
            nonzero_actual = np.abs(actual) > 0
            mape = (
                float(
                    np.mean(
                        np.abs(differences[nonzero_actual])
                        / np.abs(actual[nonzero_actual])
                    )
                    * 100
                )
                if nonzero_actual.any()
                else np.nan
            )
            mape_text = f"{mape:.1f}%" if np.isfinite(mape) else "Not available"
            actual_axis.text(
                0.98,
                0.96,
                (
                    f"MAPE: {mape_text}\n"
                    f"Actual total: {actual.sum():,.1f}\n"
                    f"Forecast total: {forecast.sum():,.1f}\n"
                    f"Actual - forecast: {differences.sum():+,.1f} units"
                ),
                transform=actual_axis.transAxes,
                ha="right",
                va="top",
                bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.85},
            )
            difference_axis.bar(
                positions,
                differences,
                color=[
                    "#7d9d76" if difference >= 0 else "#cf6b62"
                    for difference in differences
                ],
            )
            difference_axis.axhline(0, color="#555555", linewidth=1)
            difference_axis.set_xticks(
                positions,
                labels=origins["roll_index"].astype(int).astype(str),
            )
            actual_axis.set(
                title=(
                    f"{label.title()} forecast for {example['item_id']} / "
                    f"{example['store_id']} ({example['selected_model']})"
                ),
                ylabel=f"Demand total ({HORIZON_WEEKS}-week horizon)",
            )
            actual_axis.legend()
            actual_axis.grid(True, alpha=0.25)
            difference_axis.set(
                xlabel="Rolling forecast origin",
                ylabel="Actual − forecast",
            )
            difference_axis.grid(True, axis="y", alpha=0.25)

        images[f"forecast_example_{label}"] = _figure_png(
            forecast_origin_plot,
            figsize=(9, 6),
        )
    return images


def build_interactive_report_charts(
    forecasting_results,
    inventory_results,
    execution_summary,
    examples,
    metric,
    error_column,
    target_service_level,
):
    """Create interactive report charts with exact values in hover labels."""
    charts = {}
    average_demand = _finite_values(execution_summary, "average_weekly_demand")
    demand_std = _finite_values(execution_summary, "weekly_demand_std")
    metric_results = forecasting_results.loc[
        forecasting_results.get(
            "evaluation_metric",
            pd.Series(dtype=str),
        ).eq(metric)
    ].copy()
    errors = _finite_values(metric_results, error_column)

    charts["average_demand"] = _interactive_histogram(
        average_demand,
        "Average weekly demand across product-store series",
        "Average units per week",
    )
    charts["demand_variability"] = _interactive_histogram(
        demand_std,
        "Weekly demand variability across product-store series",
        "Weekly demand standard deviation (units)",
    )
    charts["forecast_error"] = _interactive_histogram(
        errors,
        f"Out-of-sample {metric} distribution",
        (
            f"{metric} (%)"
            if metric in {"MAPE", "WMAPE"}
            else (
                "Absolute average bias (units per forecast horizon)"
                if metric == "AVG_BIAS"
                else "MAD (units per horizon)"
            )
        ),
    )

    model_counts = go.Figure()
    if "selected_model_family" in metric_results and not metric_results.empty:
        counts = metric_results.groupby(
            "selected_model_family"
        )[["item_id", "store_id"]].size().sort_values(ascending=False)
        model_counts.add_trace(
            go.Bar(
                x=counts.index.astype(str),
                y=counts.values,
                marker_color="#3b6ea8",
                hovertemplate=(
                    "Model family: %{x}<br>"
                    "Product count: %{y}<extra></extra>"
                ),
            )
        )
    else:
        model_counts.add_annotation(
            text="No valid data",
            x=0.5,
            y=0.5,
            xref="paper",
            yref="paper",
            showarrow=False,
        )
    model_counts.update_layout(
        title=f"Selected forecasting models ({metric} selection)",
        xaxis_title="Selected model family",
        yaxis_title="Number of products",
    )
    model_counts.update_xaxes(tickangle=25)
    charts["model_counts"] = _interactive_chart(model_counts)

    model_error = go.Figure()
    if (
        "selected_model_family" in metric_results
        and error_column in metric_results
    ):
        for family, group in metric_results.groupby("selected_model_family"):
            values = _finite_values(group, error_column)
            if len(values):
                model_error.add_trace(
                    go.Box(
                        y=values,
                        name=str(family),
                        boxpoints="all",
                        jitter=0.35,
                        pointpos=0,
                        hovertemplate=(
                            "Model family: %{fullData.name}<br>"
                            "Forecast error: %{y:.12g}<extra></extra>"
                        ),
                    )
                )
    if not model_error.data:
        model_error.add_annotation(
            text="No valid data",
            x=0.5,
            y=0.5,
            xref="paper",
            yref="paper",
            showarrow=False,
        )
    model_error.update_layout(
        title=f"Out-of-sample {metric} by selected model",
        xaxis_title="Selected model family",
        yaxis_title=(
            f"{metric} (%)"
            if metric in {"MAPE", "WMAPE"}
            else f"{metric} (units per horizon)"
        ),
    )
    model_error.update_xaxes(tickangle=25)
    charts["forecast_error_by_model"] = _interactive_chart(model_error)

    inventory_scenario = inventory_results.loc[
        inventory_results.get(
            "evaluation_metric",
            pd.Series(dtype=str),
        ).eq(metric)
        & np.isclose(
            pd.to_numeric(
                inventory_results.get(
                    "target_service_level",
                    pd.Series(dtype=float),
                ),
                errors="coerce",
            ),
            target_service_level,
        )
    ].copy()
    inventory_summary = _aggregate_inventory_scenarios(inventory_results)

    cost_composition = go.Figure()
    cost_labels = []
    cost_values = []
    for column, label in (
        ("holding_cost", "Holding"),
        ("stockout_cost", "Stockout / lost sales"),
        ("purchase_cost", "Purchases"),
    ):
        if column in inventory_scenario:
            total = pd.to_numeric(
                inventory_scenario[column],
                errors="coerce",
            ).sum(min_count=1)
            if pd.notna(total):
                cost_labels.append(label)
                cost_values.append(float(total))
    if cost_values:
        cost_composition.add_trace(
            go.Bar(
                x=cost_labels,
                y=cost_values,
                marker_color=["#3b6ea8", "#cf6b62", "#7d9d76"][:len(cost_values)],
                hovertemplate=(
                    "Cost component: %{x}<br>"
                    "Cost: %{y:.12g}<extra></extra>"
                ),
            )
        )
    else:
        cost_composition.add_annotation(
            text="No valid data",
            x=0.5,
            y=0.5,
            xref="paper",
            yref="paper",
            showarrow=False,
        )
    cost_composition.update_layout(
        title="Final evaluation cost composition",
        yaxis_title="Cost (dataset price units)",
    )
    charts["cost_composition"] = _interactive_chart(cost_composition)

    charts["service_level"] = _interactive_histogram(
        _finite_values(inventory_scenario, "achieved_service_level"),
        "Achieved fill rate across products",
        "Achieved fill rate (proportion)",
    )

    target_chart = go.Figure()
    targets = sorted(
        _finite_values(inventory_summary, "target_service_level").tolist()
    )
    if targets:
        target_chart.add_trace(
            go.Scatter(
                x=[min(targets), max(targets)],
                y=[min(targets), max(targets)],
                mode="lines",
                line={"dash": "dash", "color": "#555555"},
                name="Target reference",
                hovertemplate=(
                    "Target: %{x:.4%}<br>"
                    "Reference fill rate: %{y:.4%}<extra></extra>"
                ),
            )
        )
        for selection_metric in EVALUATION_METRIC:
            rows = inventory_summary.loc[
                inventory_summary["evaluation_metric"].eq(selection_metric)
            ].sort_values("target_service_level")
            if not rows.empty:
                target_chart.add_trace(
                    go.Scatter(
                        x=rows["target_service_level"],
                        y=rows["achieved_service_level"],
                        mode="lines+markers",
                        name=selection_metric,
                        hovertemplate=(
                            "Target: %{x:.4%}<br>"
                            "Achieved fill rate: %{y:.4%}"
                            "<extra>%{fullData.name}</extra>"
                        ),
                    )
                )
        target_chart.update_xaxes(
            range=[min(targets) - 0.01, max(targets) + 0.01]
        )
        target_chart.update_yaxes(range=[min(targets) - 0.01, 1.01])
    else:
        target_chart.add_annotation(
            text="No valid data",
            x=0.5,
            y=0.5,
            xref="paper",
            yref="paper",
            showarrow=False,
        )
    target_chart.update_layout(
        title="Target cycle service versus achieved fill rate",
        xaxis_title="Target cycle-service expectation",
        yaxis_title="Demand-weighted achieved fill rate",
        hovermode="closest",
    )
    charts["target_vs_achieved_by_metric"] = _interactive_chart(target_chart)

    service_rows = inventory_summary.loc[
        np.isclose(
            inventory_summary["target_service_level"],
            target_service_level,
        )
    ].set_index("evaluation_metric")
    selected_metrics = [
        name for name in EVALUATION_METRIC if name in service_rows.index
    ]
    service_chart = go.Figure()
    if selected_metrics:
        service_chart.add_trace(
            go.Bar(
                x=selected_metrics,
                y=[
                    service_rows.loc[name, "achieved_service_level"]
                    for name in selected_metrics
                ],
                marker_color="#3b6ea8",
                hovertemplate=(
                    "Selection metric: %{x}<br>"
                    "Achieved fill rate: %{y:.4%}<extra></extra>"
                ),
            )
        )
        service_chart.add_hline(
            y=target_service_level,
            line_dash="dash",
            line_color="#cf6b62",
            annotation_text="Target",
        )
        service_chart.update_yaxes(range=[0, 1.02])
    else:
        service_chart.add_annotation(
            text="No valid data",
            x=0.5,
            y=0.5,
            xref="paper",
            yref="paper",
            showarrow=False,
        )
    service_chart.update_layout(
        title=f"Achieved fill rate by selection metric ({target_service_level:.0%} target)",
        xaxis_title="Model-selection metric",
        yaxis_title="Demand-weighted achieved fill rate",
    )
    charts["service_by_metric"] = _interactive_chart(service_chart)

    cost_service_chart = go.Figure()
    has_cost_data = False
    for selection_metric in EVALUATION_METRIC:
        rows = inventory_summary.loc[
            inventory_summary["evaluation_metric"].eq(selection_metric)
        ].sort_values("target_service_level")
        if not rows.empty:
            cost_service_chart.add_trace(
                go.Scatter(
                    x=rows["target_service_level"],
                    y=rows["total_cost"],
                    mode="lines+markers",
                    name=selection_metric,
                    hovertemplate=(
                        "Target service: %{x:.2%}<br>"
                        "Total cost: %{y:.12g}"
                        "<extra>%{fullData.name}</extra>"
                    ),
                )
            )
            has_cost_data = True
    if not has_cost_data:
        cost_service_chart.add_annotation(
            text="No valid data",
            x=0.5,
            y=0.5,
            xref="paper",
            yref="paper",
            showarrow=False,
        )
    cost_service_chart.update_layout(
        title="Total inventory cost by service target",
        xaxis_title="Target cycle-service expectation",
        yaxis_title="Evaluation total cost",
        hovermode="x unified",
    )
    charts["cost_by_service_metric"] = _interactive_chart(cost_service_chart)

    cost_rows = inventory_summary.loc[
        np.isclose(
            inventory_summary["target_service_level"],
            target_service_level,
        )
    ].set_index("evaluation_metric")
    cost_metrics = [name for name in EVALUATION_METRIC if name in cost_rows.index]
    cost_chart = go.Figure()
    for column, label, color in (
        ("holding_cost", "Holding", "#3b6ea8"),
        ("stockout_cost", "Stockout / lost sales", "#cf6b62"),
        ("purchase_cost", "Purchases", "#7d9d76"),
    ):
        cost_chart.add_trace(
            go.Bar(
                x=cost_metrics,
                y=[cost_rows.loc[name, column] for name in cost_metrics],
                name=label,
                marker_color=color,
                hovertemplate=(
                    "Selection metric: %{x}<br>"
                    f"{label}: %{{y:.12g}}<extra></extra>"
                ),
            )
        )
    if not cost_metrics:
        cost_chart.add_annotation(
            text="No valid data",
            x=0.5,
            y=0.5,
            xref="paper",
            yref="paper",
            showarrow=False,
        )
    cost_chart.update_layout(
        title=f"Cost by selection metric ({target_service_level:.0%} target)",
        xaxis_title="Model-selection metric",
        yaxis_title="Evaluation total cost",
        barmode="stack",
    )
    charts["cost_by_metric"] = _interactive_chart(cost_chart)

    for label in ("best", "worst"):
        example = examples.get(label)
        figure = make_subplots(rows=2, cols=1, shared_xaxes=True)
        if example is None or example["records"].empty:
            figure.add_annotation(
                text="No valid example",
                x=0.5,
                y=0.75,
                xref="paper",
                yref="paper",
                showarrow=False,
            )
            figure.update_layout(title=f"{label.title()} forecast example")
            charts[f"forecast_example_{label}"] = _interactive_chart(figure)
            continue

        origins = _forecast_origin_totals(example["records"])
        if origins.empty:
            figure.add_annotation(
                text="No valid forecast totals",
                x=0.5,
                y=0.75,
                xref="paper",
                yref="paper",
                showarrow=False,
            )
            figure.update_layout(title=f"{label.title()} forecast example")
            charts[f"forecast_example_{label}"] = _interactive_chart(figure)
            continue

        actual = origins["actual"].to_numpy(dtype=float)
        forecast = origins["forecast"].to_numpy(dtype=float)
        differences = actual - forecast
        nonzero_actual = np.abs(actual) > 0
        mape = (
            float(
                np.mean(
                    np.abs(differences[nonzero_actual])
                    / np.abs(actual[nonzero_actual])
                )
                * 100
            )
            if nonzero_actual.any()
            else np.nan
        )
        mape_text = f"{mape:.1f}%" if np.isfinite(mape) else "Not available"
        figure.add_trace(
            go.Scatter(
                x=origins["roll_index"],
                y=actual,
                mode="lines+markers",
                name="Actual horizon total",
                line={"color": "#3b6ea8"},
                hovertemplate=(
                    "Rolling origin: %{x}<br>"
                    "Actual horizon total: %{y:.12g}<extra></extra>"
                ),
            ),
            row=1,
            col=1,
        )
        figure.add_trace(
            go.Scatter(
                x=origins["roll_index"],
                y=forecast,
                mode="lines+markers",
                name="Forecast horizon total",
                line={"color": "#cf6b62"},
                hovertemplate=(
                    "Rolling origin: %{x}<br>"
                    "Forecast horizon total: %{y:.12g}<extra></extra>"
                ),
            ),
            row=1,
            col=1,
        )
        figure.add_trace(
            go.Bar(
                x=origins["roll_index"],
                y=differences,
                name="Actual − forecast",
                marker_color=[
                    "#7d9d76" if difference >= 0 else "#cf6b62"
                    for difference in differences
                ],
                hovertemplate=(
                    "Rolling origin: %{x}<br>"
                    "Actual − forecast: %{y:+.12g} units<extra></extra>"
                ),
            ),
            row=2,
            col=1,
        )
        figure.add_hline(y=0, line_color="#555555", row=2, col=1)
        figure.update_xaxes(title_text="Rolling forecast origin", row=2, col=1)
        figure.update_yaxes(
            title_text=f"Demand total ({HORIZON_WEEKS}-week horizon)",
            row=1,
            col=1,
        )
        figure.update_yaxes(title_text="Actual − forecast", row=2, col=1)
        figure.update_layout(
            title=(
                f"{label.title()} forecast for {example['item_id']} / "
                f"{example['store_id']} ({example['selected_model']})"
            ),
            annotations=[
                {
                    "text": (
                        f"MAPE: {mape_text}<br>"
                        f"Actual total: {actual.sum():,.1f}<br>"
                        f"Forecast total: {forecast.sum():,.1f}<br>"
                        f"Actual − forecast: {differences.sum():+,.1f} units"
                    ),
                    "xref": "paper",
                    "yref": "paper",
                    "x": 0.99,
                    "y": 0.99,
                    "xanchor": "right",
                    "yanchor": "top",
                    "showarrow": False,
                    "align": "left",
                    "bgcolor": "rgba(255,255,255,0.85)",
                }
            ],
            height=650,
            hovermode="closest",
        )
        charts[f"forecast_example_{label}"] = _interactive_chart(figure)
    return charts


def _format_report_value(value, digits=2):
    if value is None or pd.isna(value):
        return "Not available"
    return f"{float(value):,.{digits}f}"


def _format_duration(seconds):
    if seconds is None or pd.isna(seconds):
        return "Not available"
    if isinstance(seconds, str):
        return seconds
    total_seconds = max(float(seconds), 0.0)
    if total_seconds < 60:
        return f"{total_seconds:.2f} s"
    whole_seconds = int(round(total_seconds))
    hours, remainder = divmod(whole_seconds, 3600)
    minutes, remainder = divmod(remainder, 60)
    if hours:
        return f"{hours} h {minutes:02} min {remainder:02} s"
    return f"{minutes} min {remainder:02} s"


def _period_text(frame, start_column, end_column):
    if start_column not in frame or end_column not in frame:
        return "Not available"
    starts = frame[start_column].dropna().astype(str)
    ends = frame[end_column].dropna().astype(str)
    if starts.empty or ends.empty:
        return "Not available"
    return f"{starts.min()} to {ends.max()}"


def _report_table(frame, columns, labels=None):
    if frame.empty:
        return "<p>No valid results are available.</p>"
    table_frame = frame.loc[:, [column for column in columns if column in frame]]
    if labels:
        table_frame = table_frame.rename(columns=labels)
    return table_frame.to_html(
        index=False,
        border=0,
        classes="data-table",
        escape=True,
        float_format=lambda value: f"{value:,.3f}",
    )


def build_aggregated_html_report(
    forecasting_results,
    inventory_results,
    model_selection_results,
    execution_summary,
    examples,
    timings=None,
):
    """Build a concise report from complete product-level CSV results."""
    selection_window_weeks, selection_origin_count = resolve_rolling_window(
        MODEL_SELECTION_WEEKS,
        HORIZON_WEEKS,
        ROLL_STEP_WEEKS,
        "MODEL_SELECTION_WEEKS",
    )
    evaluation_window_weeks, evaluation_origin_count = resolve_rolling_window(
        EVALUATION_WEEKS,
        HORIZON_WEEKS,
        ROLL_STEP_WEEKS,
        "EVALUATION_WEEKS",
    )
    window_adjustments = []
    for name, requested, effective, origin_count in (
        (
            "MODEL_SELECTION_WEEKS",
            MODEL_SELECTION_WEEKS,
            selection_window_weeks,
            selection_origin_count,
        ),
        (
            "EVALUATION_WEEKS",
            EVALUATION_WEEKS,
            evaluation_window_weeks,
            evaluation_origin_count,
        ),
    ):
        if requested != effective:
            window_adjustments.append(
                f"<li><strong>{name} adjusted:</strong> requested "
                f"{requested} weeks; evaluating the latest {effective} weeks "
                f"over {origin_count} complete rolling origins.</li>"
            )
    window_warning_html = (
        '<div class="status"><strong>Window alignment warning:</strong><ul>'
        + "".join(window_adjustments)
        + "</ul></div>"
        if window_adjustments
        else ""
    )
    metric_columns = {
        "AVG_BIAS": "evaluation_forecast_AVG_BIAS",
        "MAD": "evaluation_forecast_MAD",
        "MAPE": "evaluation_forecast_MAPE_pct",
        "WMAPE": "evaluation_forecast_WMAPE_pct",
    }
    if EVALUATION_METRIC[0] not in metric_columns:
        raise ValueError(f"Unsupported report metric: {EVALUATION_METRIC[0]}.")
    error_column = metric_columns[EVALUATION_METRIC[0]]
    target_service_level = min(
        SERVICE_LEVEL_TARGETS,
        key=lambda target: abs(target - DEFAULT_TARGET_SERVICE_LEVEL),
    )
    status_counts = (
        execution_summary["status"].value_counts()
        if "status" in execution_summary
        else pd.Series(dtype=int)
    )
    product_count = len(execution_summary)
    successful_count = int(status_counts.get("success", 0))
    failed_count = int(status_counts.get("failed", 0))
    skipped_count = int(status_counts.get("skipped", 0))
    unique_product_count = (
        execution_summary["item_id"].nunique()
        if "item_id" in execution_summary
        else 0
    )
    failure_details = execution_summary.loc[
        execution_summary.get(
            "status",
            pd.Series(dtype=str),
        ).eq("failed")
    ].copy()
    failure_columns = [
        "item_id",
        "store_id",
        "failure_step",
        "error_type",
        "error_message",
    ]
    for column in failure_columns:
        if column not in failure_details:
            failure_details[column] = "Not recorded"
    failure_details_html = (
        "<h3>Failed attempts and failing steps</h3>"
        + _report_table(
            failure_details,
            failure_columns,
            {
                "item_id": "Product",
                "store_id": "Store",
                "failure_step": "Step that failed",
                "error_type": "Error type",
                "error_message": "Error details",
            },
        )
        if not failure_details.empty
        else ""
    )

    primary_forecasts = forecasting_results.loc[
        forecasting_results.get(
            "evaluation_metric",
            pd.Series(dtype=str),
        ).eq(EVALUATION_METRIC[0])
    ].copy()
    primary_forecasts[error_column] = pd.to_numeric(
        primary_forecasts.get(error_column, pd.Series(dtype=float)),
        errors="coerce",
    )
    error_values = _finite_values(primary_forecasts, error_column)
    ranking_frame = primary_forecasts.loc[
        np.isfinite(primary_forecasts[error_column])
    ].copy()
    if EVALUATION_METRIC[0] == "AVG_BIAS":
        ranking_frame["_ranking_error"] = ranking_frame[error_column].abs()
        error_label = "absolute average bias"
    else:
        ranking_frame["_ranking_error"] = ranking_frame[error_column]
        error_label = EVALUATION_METRIC[0]
    best_products = ranking_frame.sort_values(
        "_ranking_error",
        ascending=True,
    ).head(5)
    worst_products = ranking_frame.sort_values(
        "_ranking_error",
        ascending=False,
    ).head(5)
    undefined_count = len(primary_forecasts) - len(ranking_frame)
    missing_or_invalid_count = failed_count + skipped_count + undefined_count

    metric_selection = model_selection_results.loc[
        model_selection_results.get(
            "evaluation_metric",
            pd.Series(dtype=str),
        ).eq(EVALUATION_METRIC[0])
    ].copy()
    if not metric_selection.empty:
        model_counts = metric_selection.groupby(
            "selected_model_family",
            as_index=False,
        ).agg(product_count=("item_id", "count"))
        model_counts = model_counts.sort_values(
            "product_count",
            ascending=False,
        )
    else:
        model_counts = pd.DataFrame(
            columns=["selected_model_family", "product_count"]
        )
    store_model_counts = (
        metric_selection.groupby(
            ["store_id", "selected_model_family"],
            as_index=False,
        )
        .size()
        .rename(columns={"size": "product_count"})
        .sort_values(["store_id", "product_count"], ascending=[True, False])
        if not metric_selection.empty
        else pd.DataFrame(
            columns=["store_id", "selected_model_family", "product_count"]
        )
    )

    inventory_scenario = inventory_results.loc[
        inventory_results.get(
            "evaluation_metric",
            pd.Series(dtype=str),
        ).eq(EVALUATION_METRIC[0])
        & np.isclose(
            pd.to_numeric(
                inventory_results.get(
                    "target_service_level",
                    pd.Series(dtype=float),
                ),
                errors="coerce",
            ),
            target_service_level,
        )
    ].copy()
    total_demand = pd.to_numeric(
        inventory_scenario.get("total_demand", pd.Series(dtype=float)),
        errors="coerce",
    ).sum(min_count=1)
    unmet_units = pd.to_numeric(
        inventory_scenario.get("unmet_units", pd.Series(dtype=float)),
        errors="coerce",
    ).sum(min_count=1)
    achieved_service = (
        np.nan
        if inventory_scenario.empty or pd.isna(total_demand)
        else (
            1.0
            if total_demand == 0
            else 1.0 - float(unmet_units) / float(total_demand)
        )
    )
    service_text = (
        f"{achieved_service:.2%}"
        if np.isfinite(achieved_service)
        else "Not available"
    )
    total_cost = pd.to_numeric(
        inventory_scenario.get("total_cost", pd.Series(dtype=float)),
        errors="coerce",
    ).sum(min_count=1)
    store_ids = (
        sorted(execution_summary["store_id"].dropna().astype(str).unique())
        if "store_id" in execution_summary
        else []
    )

    def store_summary(store_id=None):
        store_execution = execution_summary
        store_forecasts = primary_forecasts
        store_inventory = inventory_scenario
        label = "Overall"
        if store_id is not None:
            label = str(store_id)
            store_execution = execution_summary.loc[
                execution_summary["store_id"].astype(str).eq(label)
            ]
            if "store_id" in primary_forecasts:
                store_forecasts = primary_forecasts.loc[
                    primary_forecasts["store_id"].astype(str).eq(label)
                ]
            else:
                store_forecasts = primary_forecasts.iloc[0:0]
            if "store_id" in inventory_scenario:
                store_inventory = inventory_scenario.loc[
                    inventory_scenario["store_id"].astype(str).eq(label)
                ]
            else:
                store_inventory = inventory_scenario.iloc[0:0]

        valid_errors = _finite_values(store_forecasts, error_column)
        store_demand = pd.to_numeric(
            store_inventory.get("total_demand", pd.Series(dtype=float)),
            errors="coerce",
        ).sum(min_count=1)
        store_unmet = pd.to_numeric(
            store_inventory.get("unmet_units", pd.Series(dtype=float)),
            errors="coerce",
        ).sum(min_count=1)
        fill_rate = (
            np.nan
            if store_inventory.empty or pd.isna(store_demand)
            else (
                1.0
                if store_demand == 0
                else 1.0 - float(store_unmet) / float(store_demand)
            )
        )
        row = {
            "Store": label,
            "Unique product IDs": (
                store_execution["item_id"].nunique()
                if "item_id" in store_execution
                else 0
            ),
            "Product-store series": len(store_execution),
            "Succeeded": (
                int(store_execution["status"].eq("success").sum())
                if "status" in store_execution
                else 0
            ),
            "Failed": (
                int(store_execution["status"].eq("failed").sum())
                if "status" in store_execution
                else 0
            ),
            "Skipped": (
                int(store_execution["status"].eq("skipped").sum())
                if "status" in store_execution
                else 0
            ),
            "Valid forecast metrics": len(valid_errors),
            "Mean forecast error": (
                float(np.mean(valid_errors)) if len(valid_errors) else np.nan
            ),
            "Median forecast error": (
                float(np.median(valid_errors)) if len(valid_errors) else np.nan
            ),
            "Total holding cost": pd.to_numeric(
                store_inventory.get("holding_cost", pd.Series(dtype=float)),
                errors="coerce",
            ).sum(min_count=1),
            "Total stockout cost": pd.to_numeric(
                store_inventory.get("stockout_cost", pd.Series(dtype=float)),
                errors="coerce",
            ).sum(min_count=1),
            "Total purchase cost": pd.to_numeric(
                store_inventory.get("purchase_cost", pd.Series(dtype=float)),
                errors="coerce",
            ).sum(min_count=1),
            "Total inventory cost": pd.to_numeric(
                store_inventory.get("total_cost", pd.Series(dtype=float)),
                errors="coerce",
            ).sum(min_count=1),
            "Achieved fill rate": fill_rate,
            "Mean inventory level": pd.to_numeric(
                store_inventory.get(
                    "average_inventory_level",
                    pd.Series(dtype=float),
                ),
                errors="coerce",
            ).mean(),
            "Stockout weeks": pd.to_numeric(
                store_inventory.get("stockout_count", pd.Series(dtype=float)),
                errors="coerce",
            ).sum(min_count=1),
            "Undefined forecast metrics": len(store_forecasts) - len(valid_errors),
        }
        row["Missing or invalid results"] = (
            row["Failed"]
            + row["Skipped"]
            + row["Undefined forecast metrics"]
        )
        return row

    store_summaries = pd.DataFrame(
        [store_summary()] + [store_summary(store_id) for store_id in store_ids]
    )
    timing_columns = [
        ("data_preparation_seconds", "Data preparation"),
        ("forecast_selection_seconds", "Forecast model selection"),
        ("inventory_simulation_seconds", "Inventory policy simulation"),
        ("evaluation_seconds", "Final out-of-sample evaluation"),
        ("result_export_seconds", "Product-level CSV exports"),
    ]
    store_timing_rows = []
    for store_id in ["Overall series sum"] + store_ids:
        store_execution = execution_summary
        if store_id != "Overall series sum" and "store_id" in execution_summary:
            store_execution = execution_summary.loc[
                execution_summary["store_id"].astype(str).eq(store_id)
            ]
        timing_row = {
            "Store": store_id,
            "Product-store series": len(store_execution),
        }
        for column, label in timing_columns:
            duration = (
                pd.to_numeric(store_execution[column], errors="coerce").sum(
                    min_count=1
                )
                if column in store_execution
                else np.nan
            )
            timing_row[label] = _format_duration(duration)
        store_timing_rows.append(timing_row)
    store_timing_summary = pd.DataFrame(store_timing_rows)

    profile_average = pd.to_numeric(
        execution_summary.get(
            "average_weekly_demand",
            pd.Series(np.nan, index=execution_summary.index, dtype=float),
        ),
        errors="coerce",
    )
    data_profiles = execution_summary.loc[profile_average.notna()]
    observation_count = pd.to_numeric(
        execution_summary.get(
            "daily_observations",
            pd.Series(dtype=float),
        ),
        errors="coerce",
    ).sum(min_count=1)
    model_family_summary = primary_forecasts.loc[
        np.isfinite(primary_forecasts[error_column])
    ].groupby("selected_model_family", as_index=False).agg(
        product_count=("item_id", "count"),
        mean_error=(error_column, "mean"),
        median_error=(error_column, "median"),
    ) if not primary_forecasts.empty else pd.DataFrame(
        columns=[
            "selected_model_family",
            "product_count",
            "mean_error",
            "median_error",
        ]
    )
    if not metric_selection.empty and "model_selection_metric_value" in metric_selection:
        validation_scores = pd.to_numeric(
            metric_selection["model_selection_metric_value"],
            errors="coerce",
        )
        metric_selection = metric_selection.copy()
        metric_selection["_validation_score"] = (
            validation_scores.abs()
            if EVALUATION_METRIC[0] == "AVG_BIAS"
            else validation_scores
        )
        validation_by_family = metric_selection.groupby(
            "selected_model_family",
            as_index=False,
        ).agg(
            mean_validation_score=("_validation_score", "mean"),
            median_validation_score=("_validation_score", "median"),
        )
        model_family_summary = model_family_summary.merge(
            validation_by_family,
            on="selected_model_family",
            how="outer",
        )
    else:
        model_family_summary["mean_validation_score"] = np.nan
        model_family_summary["median_validation_score"] = np.nan

    forecast_selection_summary = _forecast_selection_summary(
        forecasting_results
    )
    inventory_metric_summary = _aggregate_inventory_scenarios(inventory_results)
    inventory_comparison_columns = [
        "evaluation_metric",
        "target_service_level",
        "product_store_series",
        "achieved_service_level",
        "total_cost",
        "holding_cost",
        "stockout_cost",
        "purchase_cost",
    ]
    inventory_comparison_labels = {
        "evaluation_metric": "Model-selection metric",
        "target_service_level": "Target cycle-service expectation",
        "product_store_series": "Product-store series",
        "achieved_service_level": "Demand-weighted achieved fill rate",
        "total_cost": "Total inventory cost",
        "holding_cost": "Holding cost",
        "stockout_cost": "Stockout / lost-sales cost",
        "purchase_cost": "Purchase cost",
    }
    charts = build_interactive_report_charts(
        forecasting_results,
        inventory_results,
        execution_summary,
        examples,
        EVALUATION_METRIC[0],
        error_column,
        target_service_level,
    )
    plotly_js = get_plotlyjs()

    def image(name, alt, caption):
        return (
            f'<figure><div role="img" aria-label="{html.escape(alt, quote=True)}">'
            f"{charts[name]}</div>"
            f"<figcaption>{html.escape(caption)}</figcaption></figure>"
        )

    def card(label, value):
        return (
            '<div class="card"><span class="card-label">'
            f"{html.escape(label)}</span><strong>{html.escape(str(value))}"
            "</strong></div>"
        )

    cards = [
        ("Unique product IDs", f"{unique_product_count:,}"),
        ("Product-store series", f"{product_count:,}"),
        ("Stores included", ", ".join(store_ids) if store_ids else "None"),
        ("Successfully processed series", f"{successful_count:,}"),
        ("Failed series", f"{failed_count:,}"),
        ("Skipped series (insufficient history)", f"{skipped_count:,}"),
        (
            "Model-selection period",
            _period_text(execution_summary, "selection_start", "selection_end"),
        ),
        (
            "Final test period",
            _period_text(execution_summary, "evaluation_start", "evaluation_end"),
        ),
        ("Forecast horizon", f"{HORIZON_WEEKS} weeks"),
        ("Forecast update frequency", f"Every {ROLL_STEP_WEEKS} weeks"),
        (
            "Inventory policy",
            f"Order-up-to; review every {REVIEW_PERIOD_WEEKS} weeks",
        ),
        ("Main forecast metric", EVALUATION_METRIC[0]),
        ("Total inventory cost", _format_report_value(total_cost)),
        ("Overall achieved fill rate", service_text),
    ]
    if error_values.size:
        error_mean = float(np.mean(error_values))
        error_median = float(np.median(error_values))
        error_range = (
            f"{np.min(error_values):,.3f} to {np.max(error_values):,.3f}"
        )
    else:
        error_mean = error_median = np.nan
        error_range = "Not available"

    if EVALUATION_METRIC[0] in {"MAPE", "WMAPE"}:
        error_unit = "%"
        error_caveat = (
            "The selected metric is percentage-based and is used consistently for "
            "ranking. WMAPE and MAPE are calculated from rolling forecast horizons."
        )
    else:
        error_unit = "demand units per forecast horizon"
        error_caveat = (
            f"Rankings use {error_label}. This scale-dependent metric can be affected "
            "by differences in product demand volume."
        )
    if EVALUATION_METRIC[0] == "AVG_BIAS":
        error_caveat += " Best/worst ranking uses absolute bias."

    if failed_count or skipped_count:
        report_status = (
            f"INCOMPLETE: {failed_count:,} failed and {skipped_count:,} skipped; "
            f"{undefined_count:,} primary forecast metrics are undefined."
        )
    elif undefined_count:
        report_status = (
            f"Completed with {undefined_count:,} undefined primary forecast metrics."
        )
    else:
        report_status = (
            f"All {product_count:,} sampled product-store series completed all "
            "configured scenarios."
        )
    product_accuracy_columns = [
        "item_id",
        "store_id",
        "selected_model_family",
        error_column,
        "average_weekly_demand",
    ]
    product_labels = {
        error_column: f"Test {error_label} ({error_unit})",
        "item_id": "Product ID",
        "store_id": "Store ID",
        "selected_model_family": "Selected model",
        "average_weekly_demand": "Average weekly demand",
    }
    validation_columns = [
        "selected_model_family",
        "product_count",
        "mean_validation_score",
        "median_validation_score",
        "mean_error",
        "median_error",
    ]
    validation_labels = {
        "selected_model_family": "Selected model",
        "product_count": "Products",
        "mean_validation_score": "Mean selection-window score",
        "median_validation_score": "Median selection-window score",
        "mean_error": f"Mean test {error_label}",
        "median_error": f"Median test {error_label}",
    }
    cost_summary = pd.DataFrame(
        [
            {
                "holding_cost": pd.to_numeric(
                    inventory_scenario.get(
                        "holding_cost",
                        pd.Series(dtype=float),
                    ),
                    errors="coerce",
                ).sum(min_count=1),
                "stockout_cost": pd.to_numeric(
                    inventory_scenario.get(
                        "stockout_cost",
                        pd.Series(dtype=float),
                    ),
                    errors="coerce",
                ).sum(min_count=1),
                "purchase_cost": pd.to_numeric(
                    inventory_scenario.get(
                        "purchase_cost",
                        pd.Series(dtype=float),
                    ),
                    errors="coerce",
                ).sum(min_count=1),
            }
        ]
    )
    inventory_metrics = [
        {
            "Metric": "Total holding cost",
            "Value": _format_report_value(cost_summary.iloc[0]["holding_cost"]),
        },
        {
            "Metric": "Total stockout / lost-sales cost",
            "Value": _format_report_value(cost_summary.iloc[0]["stockout_cost"]),
        },
        {
            "Metric": "Total purchase cost",
            "Value": _format_report_value(cost_summary.iloc[0]["purchase_cost"]),
        },
        {
            "Metric": "Overall achieved fill rate",
            "Value": service_text,
        },
    ]
    if "average_inventory_level" in inventory_scenario:
        average_inventory = pd.to_numeric(
            inventory_scenario["average_inventory_level"],
            errors="coerce",
        ).mean()
        if pd.notna(average_inventory):
            inventory_metrics.append(
                {
                    "Metric": "Mean per-product average inventory",
                    "Value": _format_report_value(average_inventory),
                }
            )
    if "stockout_count" in inventory_scenario:
        stockout_count = pd.to_numeric(
            inventory_scenario["stockout_count"],
            errors="coerce",
        ).sum(min_count=1)
        if pd.notna(stockout_count):
            inventory_metrics.append(
                {
                    "Metric": "Total stockout weeks",
                    "Value": f"{int(stockout_count):,}",
                }
            )
    for column, label, formatter in (
        ("minimum_order_quantity", "Median product MOQ (units)", lambda value: f"{value:,.1f}"),
        ("order_multiple", "Median order multiple (units)", lambda value: f"{value:,.1f}"),
    ):
        if column in inventory_scenario:
            order_values = _finite_values(inventory_scenario, column)
            if len(order_values):
                inventory_metrics.append(
                    {
                        "Metric": label,
                        "Value": formatter(float(np.median(order_values))),
                    }
                )
    store_inventory_columns = [
        "Store",
        "Product-store series",
        "Total holding cost",
        "Total stockout cost",
        "Total purchase cost",
        "Total inventory cost",
        "Achieved fill rate",
        "Mean inventory level",
        "Stockout weeks",
    ]
    store_inventory_labels = {
        "Total stockout cost": "Total stockout / lost-sales cost",
        "Achieved fill rate": "Demand-weighted fill rate",
    }
    store_final_columns = [
        "Store",
        "Unique product IDs",
        "Product-store series",
        "Succeeded",
        "Failed",
        "Skipped",
        "Valid forecast metrics",
        "Mean forecast error",
        "Median forecast error",
        "Total inventory cost",
        "Achieved fill rate",
        "Missing or invalid results",
    ]
    store_final_labels = {
        "Mean forecast error": f"Mean test {error_label}",
        "Median forecast error": f"Median test {error_label}",
        "Achieved fill rate": "Demand-weighted fill rate",
    }
    timing_values = timings or {}
    timing_rows = [
        {
            "Pipeline step": label,
            "Elapsed time": _format_duration(timing_values.get(key)),
        }
        for key, label in (
            ("input_loading_seconds", "Selected-store data discovery and loading"),
            ("data_preparation_seconds", "Per-series data preparation"),
            ("forecast_selection_seconds", "Forecast model selection"),
            (
                "inventory_simulation_seconds",
                "Inventory policy simulation",
            ),
            ("evaluation_seconds", "Final out-of-sample evaluation"),
            ("result_export_seconds", "Product-level CSV exports"),
            ("report_data_seconds", "Report data aggregation"),
            ("report_render_seconds", "Chart and HTML rendering"),
            ("elapsed_seconds", "Total elapsed time"),
        )
    ]

    conclusions = []
    if error_values.size:
        conclusions.append(
            f"For the primary metric, mean per-series test error was "
            f"{error_mean:,.3f} and the median was {error_median:,.3f} "
            f"({error_range})."
        )
    if not model_counts.empty:
        most_common = model_counts.iloc[0]
        conclusions.append(
            f"The most frequently selected family was "
            f"{most_common['selected_model_family']} "
            f"({int(most_common['product_count']):,} series)."
        )
    if not inventory_scenario.empty:
        conclusions.append(
            f"At the {target_service_level:.0%} expected cycle-service target, aggregate achieved "
            f"fill rate was {service_text} and total cost was "
            f"{_format_report_value(total_cost)}."
        )
    conclusions.append(
        f"{failed_count:,} series failed and {skipped_count:,} were skipped for "
        "insufficient history; no external benchmark is configured."
    )

    selection_detail = (
        f"The code evaluates Naive, Mean, moving average, ARIMA, simple exponential "
        f"smoothing, Holt-Winters, Croston, and OLS candidates, filtering candidates "
        f"by available training history. Rolling origins use a {HORIZON_WEEKS}-week "
        f"horizon and advance by {ROLL_STEP_WEEKS} weeks. Candidate racing evaluates "
        f"{RACE_ROLLS_PER_STAGE} origins per stage and retains at least "
        f"{RACE_MIN_CANDIDATES} candidates or the top {RACE_KEEP_FRACTION:.0%}; "
        f"the racing winner is used downstream and the exhaustive winner is retained "
        f"as a reference. Selection minimizes the configured metric; signed bias is "
        f"ranked by absolute value, with MAD, MAPE, and WMAPE tie-breakers."
    )
    parameter_detail = (
        f"Configured grids: moving-average windows {MA_WINDOWS}; ARIMA p/q "
        f"{ARIMA_P_VALUES} and d {ARIMA_D_VALUES}; ES alpha {ES_ALPHAS}; "
        f"Holt-Winters alpha/beta/gamma {HW_SMOOTHING_VALUES}; Croston alphas "
        f"{CROSTON_ALPHAS}; OLS lags 1 through {OLS_MAX_LAGS}. Seasonal period is "
        f"{SEASONAL_PERIODS} weeks."
    )
    inventory_method = (
        f"The simulator uses periodic order-up-to replenishment with lost sales. "
        f"At each {REVIEW_PERIOD_WEEKS}-week review, it forecasts demand over lead "
        f"time plus review period, adds z times the rolling protection-period "
        f"forecast-error standard deviation, and orders the positive difference "
        f"between target stock and inventory position. The z-value is the "
        f"standard-normal quantile for the requested cycle-service expectation. "
        f"Lead time defaults to {DEFAULT_LEAD_TIME_WEEKS} weeks and can be "
        f"overridden per product. MOQ defaults to the ceiling of "
        f"{MOQ_DEMAND_COVERAGE_WEEKS} weeks of historical average demand; order "
        f"multiple defaults to {DEFAULT_ORDER_MULTIPLE} units. Both may be "
        f"overridden in the product settings file. Simulated achieved service is "
        f"reported as {SERVICE_LEVEL_METRIC}. Holding cost uses the weekly rate "
        f"{WEEKLY_HOLDING_COST_RATE:.6f} (annual rate "
        f"{ANNUAL_HOLDING_COST_RATE:.1%}) times price and ending inventory; purchase "
        f"cost is price times ordered units; stockout penalty is "
        f"{STOCKOUT_PENALTY_MULTIPLIER:g} times price times unmet units. The "
        f"protection-period error standard deviation is updated as simulated errors "
        f"become available."
    )

    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Demand Forecasting and Inventory Evaluation</title>
  <script>{plotly_js}</script>
  <style>
    body {{ color: #202a35; font: 15px/1.55 Arial, sans-serif; margin: 2rem auto; max-width: 1180px; padding: 0 1rem; }}
    h1, h2 {{ color: #17365d; }}
    h2 {{ border-bottom: 1px solid #d5dce5; padding-bottom: .35rem; margin-top: 2.4rem; }}
    a {{ color: #245c91; }}
    .toc, .status {{ background: #f2f5f8; border-radius: 8px; padding: 1rem 1.25rem; }}
    .status {{ border-left: 4px solid #4976a5; }}
    .cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: .75rem; margin: 1rem 0; }}
    .card {{ background: #f2f5f8; border: 1px solid #e1e6eb; border-radius: 8px; padding: .8rem 1rem; }}
    .card-label {{ color: #56616d; display: block; font-size: .83rem; margin-bottom: .25rem; }}
    .card strong {{ display: block; font-size: 1.1rem; overflow-wrap: anywhere; }}
    .data-table {{ border-collapse: collapse; font-size: .9rem; width: 100%; }}
    .data-table th, .data-table td {{ border: 1px solid #d9e0e7; padding: .45rem .6rem; text-align: left; }}
    .data-table th {{ background: #edf2f7; }}
    .table-wrap {{ overflow-x: auto; margin: .8rem 0 1.4rem; }}
    .charts {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(340px, 1fr)); gap: 1rem; }}
    figure {{ margin: .8rem 0; }}
    figure img {{ height: auto; max-width: 100%; }}
    figcaption {{ color: #56616d; font-size: .9rem; }}
    code {{ overflow-wrap: anywhere; }}
    @media print {{ body {{ max-width: none; }} .toc {{ display: none; }} }}
  </style>
</head>
<body>
  <h1>Demand Forecasting and Inventory Evaluation</h1>
  <p>Aggregated results from the complete configured evaluation. Product-level details are in the CSV exports; this report shows only summaries and selected examples.</p>
  <div class="status"><strong>Run status:</strong> {html.escape(report_status)}</div>
  <nav class="toc" aria-label="Table of contents">
    <strong>Contents</strong>
    <ol>
      <li><a href="#summary">Executive summary</a></li>
      <li><a href="#data">Data overview</a></li>
      <li><a href="#forecast-method">Forecasting methodology</a></li>
      <li><a href="#forecast-results">Forecasting results</a></li>
      <li><a href="#inventory-method">Inventory methodology</a></li>
      <li><a href="#inventory-results">Inventory results</a></li>
      <li><a href="#final-evaluation">Final evaluation</a></li>
      <li><a href="#conclusions">Conclusions</a></li>
    </ol>
  </nav>

  <section id="summary">
    <h2>1. Executive Summary</h2>
    <div class="cards">{''.join(card(label, value) for label, value in cards)}</div>
    <p>Inventory totals use the {html.escape(EVALUATION_METRIC[0])} scenario at a {target_service_level:.0%} expected cycle-service target. Reported achieved service is demand-weighted fill rate.</p>
    <h3>Execution time by pipeline step</h3>
    <div class="table-wrap">{_report_table(pd.DataFrame(timing_rows), ["Pipeline step", "Elapsed time"])}</div>
    <p>Stage times are summed measured operation durations. Total elapsed time ends after report rendering and just before the final HTML file write; it also includes orchestration and other uninstrumented overhead.</p>
    <h3>Measured processing time by store</h3>
    <div class="table-wrap">{_report_table(store_timing_summary, list(store_timing_summary.columns))}</div>
  </section>

  <section id="data">
    <h2>2. Data Overview</h2>
    <ul>
      <li>Unique product IDs: {unique_product_count:,}. Product-store series discovered: {product_count:,}; successful: {successful_count:,}; failed: {failed_count:,}; skipped for insufficient history: {skipped_count:,}.</li>
      <li>Sample: {unique_product_count:,} product IDs common to the selected stores ({html.escape(", ".join(EVALUATION_STORES))}), up to the configured maximum of {PRODUCTS_PER_STORE} per store; chosen deterministically with seed {PRODUCT_SAMPLE_SEED}. The same IDs are evaluated in each store.</li>
      <li>Raw daily product observations represented by the input rows: {_format_report_value(observation_count, 0)}.</li>
      <li>Forecast-selection window: {MODEL_SELECTION_WEEKS} requested, {selection_window_weeks} evaluated weeks across {selection_origin_count} rolling origins; final evaluation window: {EVALUATION_WEEKS} requested, {evaluation_window_weeks} evaluated weeks across {evaluation_origin_count} rolling origins. Dates shown above span the valid series.</li>
      <li>Historical demand profile is calculated from post-first-sale weekly demand. Average weekly demand and standard deviation are summarized across {len(data_profiles):,} series with valid profiles.</li>
      <li>Intermittent-demand classification is not implemented as a product label; the report does not infer one. The zero-demand-week share is available in the execution CSV.</li>
    </ul>
    <div class="charts">
      {image("average_demand", "Average weekly demand distribution", "Histogram of average weekly demand across product-store series.")}
      {image("demand_variability", "Weekly demand variability distribution", "Histogram of each series' weekly demand standard deviation.")}
    </div>
  </section>

  <section id="forecast-method">
    <h2>3. Forecasting Methodology</h2>
    <p>{html.escape(selection_detail)}</p>
    <p>{html.escape(parameter_detail)}</p>
    <p>Available selection metrics: {html.escape(", ".join(SUPPORTED_EVALUATION_METRICS))}. Selected metrics: {html.escape(", ".join(EVALUATION_METRIC))}. WMAPE is the sum of absolute rolling-horizon-total errors divided by the sum of absolute actual horizon totals; MAPE averages percentage errors over nonzero actual horizon totals; MAD is mean absolute horizon-total error; average bias is mean actual-minus-forecast horizon-total error. All four measures are available in the product-level forecasting results CSV; the summary table below reports the held-out score corresponding to each selection criterion.</p>
    {window_warning_html}
    <p>Selection uses the latest {selection_window_weeks} weeks before the final {evaluation_window_weeks}-week test period. A candidate is selected separately for each product-store series and selected metric. Inventory policy simulation uses the model selected for the corresponding metric. Forecasts are updated every {ROLL_STEP_WEEKS} weeks for a horizon of {HORIZON_WEEKS} weeks.</p>
  </section>

  <section id="forecast-results">
    <h2>4. Forecasting Results</h2>
    <p>Reported errors are measured on the later rolling-origin evaluation window, not the model-selection window. Across {len(error_values):,} series with a defined {html.escape(EVALUATION_METRIC[0])} result, mean error was {_format_report_value(error_mean)} and median error was {_format_report_value(error_median)}. {html.escape(error_caveat)} Undefined metrics excluded from best/worst ranking: {undefined_count:,}.</p>
    <div class="charts">
      {image("forecast_error", "Forecast error distribution", f"Histogram of out-of-sample {EVALUATION_METRIC[0]} across products.")}
      {image("model_counts", "Selected model family counts", f"Number of product-store series assigned to each model family for {EVALUATION_METRIC[0]} selection.")}
      {image("forecast_error_by_model", "Forecast error grouped by selected model", f"Distribution of out-of-sample {EVALUATION_METRIC[0]} by selected family.")}
    </div>
    <h3>Test score by selection criterion</h3>
    <p>Each row reports the held-out score corresponding to that model-selection criterion. The score definition includes its units, so numeric values across different criteria are not directly comparable. Average bias is shown as absolute error, matching the selection rule.</p>
    <div class="table-wrap">{_report_table(forecast_selection_summary, list(forecast_selection_summary.columns))}</div>
    <h3>Selected model comparison</h3>
    <p>Model families are compared using the selected candidates' comparable selection-window scores and later out-of-sample errors. The current pipeline does not export validation scores for every losing candidate, so no uncomputed per-candidate comparison is shown. Average-bias selection scores are shown as absolute values because that is how candidates are ranked.</p>
    <div class="table-wrap">{_report_table(model_family_summary, validation_columns, validation_labels)}</div>
    <h3>Selected model families by store</h3>
    <div class="table-wrap">{_report_table(store_model_counts, ["store_id", "selected_model_family", "product_count"], {"store_id": "Store", "selected_model_family": "Model family", "product_count": "Products"})}</div>
    <h3>Best five forecasts</h3>
    <div class="table-wrap">{_report_table(best_products, product_accuracy_columns, product_labels)}</div>
    <h3>Worst five forecasts</h3>
    <div class="table-wrap">{_report_table(worst_products, product_accuracy_columns, product_labels)}</div>
    <h3>Representative forecast-versus-actual examples</h3>
    <p>For the best and worst product series under the primary selection metric, the top panel compares actual and forecast totals for each rolling-origin {HORIZON_WEEKS}-week horizon; the lower panel shows actual minus forecast (positive means underforecasting). The annotation reports MAPE across nonzero horizon totals and the aggregate actual-minus-forecast difference. Rolling horizons overlap, so the aggregate counts repeated weeks.</p>
    <div class="charts">
      {image("forecast_example_best", "Actual and forecast horizon totals for the best example", "MAPE and aggregate actual-minus-forecast difference are annotated; positive differences indicate underforecasting.")}
      {image("forecast_example_worst", "Actual and forecast horizon totals for the worst example", "MAPE and aggregate actual-minus-forecast difference are annotated; positive differences indicate underforecasting.")}
    </div>
  </section>

  <section id="inventory-method">
    <h2>5. Inventory Methodology</h2>
    <p>{html.escape(inventory_method)}</p>
    <p>The requested target is modeled as {html.escape(TARGET_SERVICE_LEVEL_METRIC)} through the normal quantile; simulated {html.escape(SERVICE_LEVEL_METRIC)} is fulfilled demand divided by total demand. Cost components use the simulator's price-based formulas: holding cost on ending inventory, purchase cost on ordered units, and a stockout penalty on unmet lost sales.</p>
  </section>

  <section id="inventory-results">
    <h2>6. Inventory Results</h2>
    <p>Results below are for the {html.escape(EVALUATION_METRIC[0])} selection scenario at a {target_service_level:.0%} expected cycle-service target, scored on the final evaluation period.</p>
    <div class="table-wrap">{_report_table(pd.DataFrame(inventory_metrics), ["Metric", "Value"])}</div>
    <h3>Service and cost across metrics and targets</h3>
    <p>Achieved fill rate is demand-weighted. It is shown separately from the cycle-service expectation used in the inventory formula.</p>
    <div class="charts">
      {image("target_vs_achieved_by_metric", "Expected cycle-service targets compared with achieved fill rate by forecasting metric", "Each line is a model-selection metric; the dashed line marks equality between target and achieved values.")}
      {image("service_by_metric", "Achieved fill rate by forecasting metric", f"Demand-weighted achieved fill rate at the {target_service_level:.0%} target.")}
      {image("cost_by_service_metric", "Inventory cost by service level and forecasting metric", "Total evaluation inventory cost across target levels for each model-selection metric.")}
      {image("cost_by_metric", "Inventory cost by forecasting metric", f"Stacked holding, stockout, and purchase costs at the {target_service_level:.0%} target.")}
    </div>
    <div class="table-wrap">{_report_table(inventory_metric_summary, inventory_comparison_columns, inventory_comparison_labels)}</div>
    <h3>Inventory results by store</h3>
    <div class="table-wrap">{_report_table(store_summaries, store_inventory_columns, store_inventory_labels)}</div>
    <div class="charts">
      {image("cost_composition", "Inventory cost composition", "Aggregated holding, stockout/lost-sales, and purchase costs.")}
      {image("service_level", "Achieved service level distribution", "Distribution of per-product achieved fill rates.")}
    </div>
  </section>

  <section id="final-evaluation">
    <h2>7. Final Evaluation</h2>
    <p>These are results from the later {EVALUATION_WEEKS}-week evaluation window in the evaluation sales file. They are separate from the rolling-origin scores used to choose models; the inventory formula uses the selected model forecasts and historical protection-period errors. No external benchmark is configured.</p>
    <ul>
      <li>Successfully evaluated product-store series: {successful_count:,} of {product_count:,}.</li>
      <li>Mean / median per-series {html.escape(EVALUATION_METRIC[0])}: {_format_report_value(error_mean)} / {_format_report_value(error_median)}.</li>
      <li>Products with missing or invalid primary results: {missing_or_invalid_count:,} (failed: {failed_count:,}; skipped: {skipped_count:,}; undefined metric: {undefined_count:,}).</li>
      <li>Aggregated total inventory cost: {_format_report_value(total_cost)}.</li>
      <li>Demand-weighted achieved fill rate: {html.escape(service_text)} at a {target_service_level:.0%} expected cycle-service target.</li>
      <li>Failed series: {failed_count:,}; skipped series: {skipped_count:,}. Details are in <code>failed_products.csv</code> and <code>execution_summary.csv</code>.</li>
    </ul>
    {failure_details_html}
    <h3>Overall and per-store comparison</h3>
    <p>The Overall row is aggregated across all configured stores; each store row is calculated independently using the same product-level results and expected cycle-service target.</p>
    <div class="table-wrap">{_report_table(store_summaries, store_final_columns, store_final_labels)}</div>
    <p>Complete product-level exports: <a href="forecasting_results.csv">forecasting_results.csv</a>,
      <a href="inventory_results.csv">inventory_results.csv</a>,
      <a href="model_selection_results.csv">model_selection_results.csv</a>,
      <a href="execution_summary.csv">execution_summary.csv</a>, and
      <a href="failed_products.csv">failed_products.csv</a>.</p>
  </section>

  <section id="conclusions">
    <h2>8. Conclusions</h2>
    <ul>{''.join(f'<li>{html.escape(text)}</li>' for text in conclusions)}</ul>
    <p>Results summarize the deterministic {PRODUCTS_PER_STORE}-product sample across the configured stores, not the full M5 product universe. Products with failed processing or insufficient history are counted separately and are not represented as successful evaluations.</p>
  </section>
</body>
</html>
"""
