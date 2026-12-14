'''
Web UI: NYC green taxi demand.   streamlit run src/ui/app.py   (from tp/)

Read only: it shows what etl_orchestration.py, training.py, forecasting.py and drift.py stored in
the database (data/local.db, or PostgreSQL on Azure) and the MLflow store. It never calls an API, never trains,
never forecasts.
Environment variables: TP_DB (database path), DATABASE_URL (Azure), MLFLOW_TRACKING_URI, MLFLOW_UI_URL.
On Azure (DATABASE_URL set), the commands shown are the deployment's (./run.ps1), and the MLflow links are
hidden: the MLflow server is internal, unless MLFLOW_UI_URL gives a reachable address.
'''
import os
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]                   # tp/src: streamlit only puts src/ui on sys.path
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import pandas as pd                                         # noqa: E402
import plotly.express as px                                 # noqa: E402
import plotly.graph_objects as go                           # noqa: E402
import streamlit as st                                      # noqa: E402

from init_db import DEFAULT_DB                              # noqa: E402
from ui import data                                         # noqa: E402

DB = Path(os.getenv("TP_DB", DEFAULT_DB))
TTL = 300                                                   # cached reads expire after 5 minutes (or "Refresh")
DEPLOYED = bool(os.getenv("DATABASE_URL"))                  # Azure deployment (PostgreSQL); local runs use SQLite
SHOW_MLFLOW_LINKS = not DEPLOYED or bool(os.getenv("MLFLOW_UI_URL"))   # on Azure, MLflow isn't reachable from a browser

# how to run each step: (locally, on the Azure deployment from a clone of the repository)
RUN = {
    "etl": ("python src/etl_orchestration.py", "./run.ps1 -Job etl"),
    "train": ("python src/training.py", "./run.ps1 -Job train"),
    "forecast": ("python src/forecasting.py --horizon 0 --no-fetch-future", "./run.ps1 -Job forecast"),
    "drift": ("python src/drift.py", "./run.ps1 -Job drift"),
}


def run_cmd(step: str) -> str:
    return RUN[step][DEPLOYED]
COLORS = {"realized": "#1f77b4", "forecast": "#ff7f0e", "band": "rgba(255,127,14,0.15)"}

METRIC_HELP = {
    "r2": "Share of the demand variance explained by the model (1 = perfect, 0 = no better than the mean).",
    "mae": "Mean absolute error, in trips per hour.",
    "mae_pct": "MAE divided by the mean demand: comparable when demand changes.",
    "rmse": "Root mean squared error, in trips per hour: penalizes large errors more than MAE.",
    "rmse_pct": "RMSE divided by the mean demand.",
    "residual_mean": "Mean of (realized - predicted): > 0 means the model under-forecasts on average.",
    "residual_std": "Spread of the errors (used for the uncertainty band of the forecast).",
    "ljung_box_p_lag24": "Ljung-Box p-value at 24 h: small (< 0.05) means the errors still contain a daily pattern.",
    "train_r2": "r2 on the training set, the data the model learned from. Much higher than the test r2: overfitting.",
    "train_mae": "MAE on the training set.",
    "train_rmse": "RMSE on the training set.",
    "train_mae_pct": "MAE % on the training set.",
    "r2_gap": "Train r2 - test r2: about 0.02 or less is healthy; large means the model memorized the training period.",
    "mae_ratio": "Test MAE / train MAE: near 1 to 1.3 the model generalizes; 2 or more it overfits.",
    "best_n_trees": "Number of trees where the test RMSE is lowest (learning curve). Far below n_estimators: extra trees add nothing or overfit.",
    "best_test_rmse": "Lowest test RMSE along the learning curve.",
    "final_test_rmse": "Test RMSE with all the trees. Above best_test_rmse: the last trees overfit.",
}
OVERFIT_HINT = "Not logged for this version (trained before the overfitting check): the next training logs it."


st.set_page_config(page_title="NYC green taxi demand", page_icon="🚕", layout="wide")


# CACHED READS -----------------------------------------------------------------
@st.cache_data(ttl=TTL, show_spinner="Reading the database and MLflow...")
def load_status() -> dict:
    return data.status(DB)


@st.cache_data(ttl=TTL)
def load_curated(source: str) -> pd.DataFrame:
    return data.curated(source, DB)


@st.cache_data(ttl=TTL)
def load_etl_reports() -> pd.DataFrame:
    return data.etl_reports(DB)


@st.cache_data(ttl=TTL)
def load_quarantined() -> pd.DataFrame:
    return data.quarantined(DB)


@st.cache_data(ttl=TTL)
def load_models() -> pd.DataFrame:
    return data.models()


@st.cache_data(ttl=TTL)
def load_model_detail(run_id: str) -> dict:
    return data.model_detail(run_id)


@st.cache_data(ttl=TTL)
def load_forecast_runs() -> pd.DataFrame:
    return data.forecast_runs()


@st.cache_data(ttl=TTL)
def load_forecast(run_id: str) -> pd.DataFrame:
    return data.forecast(run_id)


@st.cache_data(ttl=TTL)
def load_drift_runs() -> pd.DataFrame:
    return data.drift_runs()


# HELPERS ----------------------------------------------------------------------
def fmt_time(t, fmt: str = "%Y-%m-%d %H:%M") -> str:
    return pd.Timestamp(t).strftime(fmt) if t is not None and pd.notna(t) else "-"


def vline(fig: go.Figure, x, text: str) -> None:
    '''Vertical marker with a label (add_vline's annotation fails on datetime axes in some plotly versions).'''
    fig.add_shape(type="line", x0=x, x1=x, y0=0, y1=1, yref="paper", line=dict(color="grey", dash="dot"))
    fig.add_annotation(x=x, y=1, yref="paper", text=text, showarrow=False, yanchor="bottom", font=dict(color="grey"))


def sidebar() -> None:
    with st.sidebar:
        st.header("🚕 Taxi demand")
        if st.button("🔄 Refresh data", width="stretch"):
            st.cache_data.clear()
            st.rerun()
        st.caption(f"Data is read once and kept {TTL // 60} min. Refresh after a new ETL, training or forecast run.")
        st.divider()
        if SHOW_MLFLOW_LINKS:
            st.link_button("Open the MLflow UI", data.MLFLOW_UI, width="stretch")
            if not DEPLOYED:
                st.caption("The MLflow UI must be running: `mlflow ui --backend-store-uri sqlite:///data/mlflow.db --port 5000`")
        else:
            st.caption("Azure deployment: the MLflow server is internal (no login), so its UI isn't reachable from here. "
                       "Runs, models and figures are shown in these tabs.")


# TAB 1: HOME ------------------------------------------------------------------
def tab_home(status: dict) -> None:
    st.title("Forecasting hourly NYC green taxi demand")
    st.markdown(
        "This project forecasts the **number of green taxi trips per hour** in New York City, "
        "from the trip history, the weather and the holidays. It is a complete MLOps chain: "
        "data pipelines, training with experiment tracking, a model registry, forecasting and monitoring."
    )

    st.subheader("Status")
    sources = status["sources"].set_index("source")
    champion, last_fc = status["champion"], status["last_forecast"]
    cols = st.columns(5)
    for col, name in zip(cols[:3], ["taxi", "weather", "holiday"]):
        s = sources.loc[name]
        col.metric(f"{name.capitalize()}: last data", fmt_time(s["last"], "%Y-%m-%d"),
                   help=f"Last ETL run: {fmt_time(s['last_etl'])} ({s['last_status']})")
        col.caption(f"{s['age_days']:.0f} days old · {s['rows']:,} rows" if pd.notna(s["age_days"]) else "no data")
    cols[3].metric("Champion model", f"v{champion['version']}" if champion is not None else "none",
                   help="The registered version used by forecasting (alias @champion).")
    if champion is not None:
        cols[3].caption(f"r2 {champion['r2']:.3f} · MAE {champion['mae']:.1f} trips/h")
    cols[4].metric("Last forecast", fmt_time(last_fc["start"], "%Y-%m-%d") if last_fc is not None else "none",
                   help=f"Run at {fmt_time(last_fc['start'])}" if last_fc is not None else None)
    if last_fc is not None:
        cols[4].caption(f"model v{last_fc['model_version']} · until {fmt_time(last_fc['end'])}")

    st.subheader("Pipeline")
    with st.container(border=True):                         # frame + inner padding around the diagram
        st.graphviz_chart('''
            digraph {
                rankdir=LR; bgcolor="transparent"; pad="0.4"; nodesep="0.35"; ranksep="0.55";
                node [shape=box, style="rounded,filled", fillcolor="#eef3fb", fontcolor="#1f2328",
                      fontname="Helvetica", fontsize=11, margin="0.20,0.10"];
                edge [color="#9aa0a6", arrowsize=0.7];
                tlc [label="NYC TLC\\n(trips, monthly)"]; meteo [label="Open-Meteo\\n(weather)"]; hol [label="holidays\\n(package)"];
                etl [label="ETL\\nextract, validate,\\nfill gaps, quarantine"]; db [label="DB_LABEL\\n(curated tables)", shape=cylinder];
                train [label="Training\\nXGBoost"]; reg [label="MLflow registry\\n@champion", shape=cylinder];
                fc [label="Forecasting\\n(recursive)"]; drift [label="Monitoring\\n(drift, real error)"]; ui [label="This UI", fillcolor="#fde9d9"];
                tlc -> etl; meteo -> etl; hol -> etl; etl -> db; db -> train -> reg -> fc; db -> fc; db -> drift; fc -> drift;
                fc -> ui; reg -> ui; db -> ui; drift -> ui;
            }'''.replace("DB_LABEL", "PostgreSQL" if DEPLOYED else "local.db"), width="stretch")
    st.subheader("Data and model")
    st.markdown(
        "- **Taxi:** NYC TLC trip records, aggregated per hour. Published monthly, about **2 months late**.\n"
        "- **Weather:** Open-Meteo, daily: temperature, precipitation, snow, wind, fog/thunder flags.\n"
        "- **Holidays:** US federal holidays + New Year's Eve, one-hot encoded.\n"
        "- **Model:** XGBoost on 18 lag features (previous hours, same hour 1-7 days before, 7/14-day "
        "rolling stats, EWM) + calendar + weather + holidays.\n"
        "- **Recursive forecast:** each predicted hour becomes the lag of the following ones.\n"
        "- **Promotion:** a new model becomes `@champion` if its r2 ≥ 0.85 and beats the current champion "
        "on the same test set."
    )

    st.subheader("How to update what you see here")
    if DEPLOYED:
        st.markdown("On Azure, scheduled jobs do it: ETL, forecast and drift every day (11:00, 11:30 and 12:00 UTC), "
                    "training every month (the 20th). To run one now, from a clone of the repository:")
        st.code(
            "./run.ps1 -Job etl         # 1. new data (taxi, weather, holidays)\n"
            "./run.ps1 -Job train       # 2. train, register, promote\n"
            "./run.ps1 -Job forecast    # 3. forecast up to now, no weather API call\n"
            "./run.ps1 -Job drift       # 4. drift report\n"
            "# add -Wait to follow the job; then press 'Refresh data' in the sidebar",
            language="powershell",
        )
    else:
        st.code(
            "python src/etl_orchestration.py                      # 1. new data (taxi, weather, holidays)\n"
            "python src/training.py                               # 2. train, register, promote\n"
            "python src/forecasting.py --horizon 0 --no-fetch-future   # 3. forecast up to now, no weather API call\n"
            "python src/drift.py                                  # 4. optional: drift report\n"
            "# then press 'Refresh data' in the sidebar",
            language="bash",
        )


# TAB 2: DATA ------------------------------------------------------------------
def tab_data(status: dict) -> None:
    sources = status["sources"]
    st.subheader("Sources")
    st.dataframe(
        sources, hide_index=True, width="stretch",
        column_config={
            "first": st.column_config.DatetimeColumn("First", format="YYYY-MM-DD"),
            "last": st.column_config.DatetimeColumn("Last", format="YYYY-MM-DD HH:mm"),
            "rows": st.column_config.NumberColumn("Rows", format="%d"),
            "age_days": st.column_config.NumberColumn("Age (days)", format="%.1f", help="Days between the last row and now"),
            "last_etl": st.column_config.DatetimeColumn("Last ETL run", format="YYYY-MM-DD HH:mm"),
            "last_status": "Status",
            "filled_ratio": st.column_config.NumberColumn("Filled", format="percent",
                                                          help="Share of rows created by the ETL to fill gaps (last run)"),
            "quarantined": st.column_config.NumberColumn("Quarantined", help="Invalid rows set aside (last run)"),
        })

    taxi = load_curated("taxi")
    weather = load_curated("weather")
    holidays = load_curated("holiday")
    first, last = taxi["time"].min().date(), taxi["time"].max().date()

    st.subheader("Taxi demand")
    period = st.date_input("Period", value=(max(first, last - pd.Timedelta(days=90)), last),
                           min_value=first, max_value=max(last, weather["date"].max().date()), key="data_period")
    if not isinstance(period, tuple) or len(period) != 2:
        st.info("Pick an end date.")
        return
    start, end = pd.Timestamp(period[0]), pd.Timestamp(period[1]) + pd.Timedelta(hours=23)
    sel = taxi[(taxi["time"] >= start) & (taxi["time"] <= end)]
    hourly = (end - start) <= pd.Timedelta(days=21)
    series = sel if hourly else data.taxi_daily(sel)
    fig = px.line(series, x="time", y="Y", labels={"Y": "trips per hour" if hourly else "trips per day", "time": ""})
    fig.update_traces(line_color=COLORS["realized"])
    fig.update_layout(height=320, margin=dict(t=10, b=10))
    st.plotly_chart(fig, width="stretch")
    st.caption(("Hourly" if hourly else "Daily totals (pick 3 weeks or less for hourly values)") + ". Times are New York time.")

    left, right = st.columns(2)
    with left:
        st.markdown("**Mean demand by hour and day of week** (selected period)")
        heat = data.taxi_heatmap(sel) if len(sel) else data.taxi_heatmap(taxi)
        fig = px.imshow(heat, aspect="auto", color_continuous_scale="Blues", labels=dict(color="trips/h"))
        fig.update_layout(height=420, margin=dict(t=10, b=10))
        st.plotly_chart(fig, width="stretch")
    with right:
        st.markdown("**Monthly totals and year-over-year change**")
        monthly = data.taxi_monthly(taxi)
        pct = [c for c in monthly.columns if isinstance(c, str)]
        # formatted as text: st.dataframe shows missing numbers as "None" whatever the Styler says
        shown = pd.DataFrame({str(c): [("" if pd.isna(v) else f"{v:+.1f} %" if c in pct else f"{v:,.0f}")
                                       for v in monthly[c]] for c in monthly.columns}, index=monthly.index)
        colors = pd.DataFrame({str(c): [("" if c not in pct or pd.isna(v) else
                                         "color: #ff6b6b" if v < 0 else "color: #51cf66") for v in monthly[c]]
                               for c in monthly.columns}, index=monthly.index)
        st.dataframe(shown.style.apply(lambda _: colors, axis=None), width="stretch", height=460)

    st.subheader("Weather")
    w = weather[(weather["date"] >= start.normalize()) & (weather["date"] <= end)]
    left, right = st.columns(2)
    with left:
        fig = px.line(w, x="date", y=["tmax", "tmin"], labels={"value": "°C", "date": "", "variable": ""})
        fig.update_layout(height=280, margin=dict(t=10, b=10))
        st.plotly_chart(fig, width="stretch")
    with right:
        fig = px.bar(w, x="date", y=["prcp", "snow"], labels={"value": "mm / cm", "date": "", "variable": ""})
        fig.update_layout(height=280, margin=dict(t=10, b=10))
        st.plotly_chart(fig, width="stretch")
    flags = ["fog", "heavy_fog", "thunder", "icy_rain", "haze"]
    flagged = w[w[flags].any(axis=1)]
    st.caption(f"Days with a weather flag in the period: {len(flagged)} "
               f"({', '.join(f'{f} {int(w[f].sum())}' for f in flags if w[f].sum())})" if len(flagged) else
               "No weather flag (fog, thunder...) in the period.")

    st.subheader("Holidays in the period")
    h = holidays[(holidays["date"] >= start.normalize()) & (holidays["date"] <= end) & (holidays["holiday"] != "")]
    if h.empty:
        st.caption("None.")
    else:
        st.dataframe(h.assign(holiday=h["holiday"].str.replace("_", " ").str.capitalize()), hide_index=True,
                     column_config={"date": st.column_config.DateColumn("Date")})

    st.subheader("ETL history")
    reports = load_etl_reports()
    if reports.empty:
        st.info(f"No ETL report yet: run `{run_cmd('etl')}`.")
    else:
        shown = reports[["start_time", "pipeline_name", "status", "duration_s", "n_fetched", "n_raw", "n_curated",
                         "n_quarantined", "interval", "error"]]
        st.dataframe(shown.style.apply(lambda r: ["background-color: rgba(255, 75, 75, 0.25)" if r["status"] == "failed" else ""] * len(r), axis=1),
                     hide_index=True, width="stretch",
                     column_config={"start_time": st.column_config.DatetimeColumn("Start", format="YYYY-MM-DD HH:mm"),
                                    "duration_s": st.column_config.NumberColumn("Duration (s)", format="%.1f")})

    q = load_quarantined()
    st.subheader(f"Quarantine ({len(q)} rows)")
    if q.empty:
        st.caption("No invalid row has been set aside.")
    else:
        st.dataframe(q, hide_index=True, width="stretch")


# TAB 3: MODELS ----------------------------------------------------------------
def tab_models() -> None:
    models = load_models()
    if models.empty:
        st.info(f"No registered model yet: run `{run_cmd('train')}`.")
        return

    st.subheader("Registered versions")
    st.caption("Champion first, then challenger, the others, rejected last. "
               "Two models: **full** (lags, calendar, weather, holidays) and **calendar** (lags and calendar only, "
               "a reduced baseline showing what weather and holidays add). "
               "r2 values of two versions are only comparable when they share the same test period (split).")
    st.dataframe(
        models[["version", "alias", "validation", "features", "created", "r2", "train_r2", "mae", "mae_ratio",
                "mae_pct", "rmse", "split", "n_features", "decision", "url"]],
        hide_index=True, width="stretch",
        column_config={
            "version": st.column_config.NumberColumn("Version", format="v%d"),
            "features": st.column_config.TextColumn(
                "Features", help="full: lags, calendar, weather, holidays. calendar: lags and calendar only."),
            "created": st.column_config.DatetimeColumn("Created", format="YYYY-MM-DD HH:mm"),
            "r2": st.column_config.NumberColumn("r2", format="%.3f", help=METRIC_HELP["r2"]),
            "train_r2": st.column_config.NumberColumn("Train r2", format="%.3f", help=METRIC_HELP["train_r2"]),
            "mae": st.column_config.NumberColumn("MAE", format="%.2f", help=METRIC_HELP["mae"]),
            "mae_ratio": st.column_config.NumberColumn("MAE ratio", format="%.2f", help=METRIC_HELP["mae_ratio"]),
            "mae_pct": st.column_config.NumberColumn("MAE %", format="percent", help=METRIC_HELP["mae_pct"]),
            "rmse": st.column_config.NumberColumn("RMSE", format="%.2f", help=METRIC_HELP["rmse"]),
            "split": "Test from",
            "decision": "Registry decision",
            "url": st.column_config.LinkColumn("MLflow", display_text="open run"),
        })

    labels = {f"v{r.version} {r.features}" + (f" ({r.alias})" if r.alias else "")
              + (" (rejected)" if r.validation == "rejected" else ""): r
              for r in models.itertuples()}
    choice = st.selectbox("Details of", list(labels))
    row = labels[choice]
    detail = load_model_detail(row.run_id)

    cols = st.columns(4)
    for col, m in zip(cols, ["r2", "mae", "rmse", "ljung_box_p_lag24"]):
        value = detail["metrics"].get(m)
        col.metric(m, f"{value:.3g}" if value is not None else "-", help=METRIC_HELP[m])

    st.markdown("**Overfitting check** (the model on its training data vs the test set)")
    cols = st.columns(4)
    for col, m in zip(cols, ["train_r2", "r2_gap", "mae_ratio", "best_n_trees"]):
        value = detail["metrics"].get(m)
        text = "-" if value is None else f"{value:.0f}" if m == "best_n_trees" else f"{value:.3g}"
        col.metric(m, text, help=METRIC_HELP[m])
    if detail["learning_curve"]:
        with st.expander("Learning curve (error after each tree, train vs test)"):
            st.image(detail["learning_curve"], width="stretch")
    elif "train_r2" not in detail["metrics"]:
        st.caption(OVERFIT_HINT)

    left, right = st.columns([2, 3])
    with left:
        st.markdown("**Top 20 features**")
        imp = detail["importance"]
        if imp.empty:
            st.caption("No feature importance logged for this run.")
        else:
            fig = px.bar(imp.iloc[::-1], x="importance", y="feature", orientation="h")
            fig.update_layout(height=520, margin=dict(t=10, b=10), yaxis_title="")
            st.plotly_chart(fig, width="stretch")
    with right:
        st.markdown("**Test set: last 2 weeks (realized vs 1-step prediction)**")
        if detail["figure"]:
            st.image(detail["figure"], width="stretch")
        else:
            st.caption("No figure logged for this run.")
        with st.expander("All metrics, with explanations"):
            st.dataframe(pd.DataFrame([{"metric": k, "value": v, "meaning": METRIC_HELP.get(k, "")}
                                       for k, v in sorted(detail["metrics"].items())]),
                         hide_index=True, width="stretch")
        with st.expander("Parameters"):
            st.json(detail["params"])
        if SHOW_MLFLOW_LINKS:
            st.link_button("Open this run in MLflow", detail["url"])


# TAB 4: FORECAST --------------------------------------------------------------
def tab_forecast(status: dict) -> None:
    runs = load_forecast_runs()
    if runs.empty:
        st.info(f"No forecast yet: run `{run_cmd('forecast')}`.")
        return

    labels = {f"{fmt_time(r.start)} · model v{r.model_version} · until {fmt_time(r.end)}": r for r in runs.itertuples()}
    left, mid, right = st.columns([3, 1, 1])
    run = labels[left.selectbox("Forecast run", list(labels), help="Most recent first")]
    history_days = mid.number_input("Days of history", 1, 28, 7)
    band = right.toggle("Uncertainty band", value=True,
                        help="± 1.96 × the residual std of the model on its test set (1-step error: a lower bound, "
                             "the recursive error grows with the horizon).")

    forecasted = load_forecast(run.run_id)
    taxi = load_curated("taxi")
    first, last = data.horizon_bounds(forecasted)
    now = run.now if pd.notna(run.now) else last
    default = min(max(now, first), last)
    until = st.slider("Show the forecast until", min_value=first.to_pydatetime(), max_value=last.to_pydatetime(),
                      value=default.to_pydatetime(), step=pd.Timedelta(hours=1).to_pytimedelta(),
                      format="YYYY-MM-DD HH:mm")
    view = data.forecast_view(taxi, forecasted, pd.Timestamp(until), history_days)

    fig = go.Figure()
    fc = view[view["Y_pred"].notna()]
    if band and len(fc):
        models = load_models()
        std = models.loc[models["version"].astype(str) == str(run.model_version), "residual_std"]
        if len(std) and pd.notna(std.iloc[0]):
            width = 1.96 * float(std.iloc[0])
            fig.add_trace(go.Scatter(x=pd.concat([fc["time"], fc["time"][::-1]]),
                                     y=pd.concat([fc["Y_pred"] + width, (fc["Y_pred"] - width).clip(lower=0)[::-1]]),
                                     fill="toself", fillcolor=COLORS["band"], line=dict(width=0),
                                     name="95% band (1-step)", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=view["time"], y=view["Y"], name="realized", line=dict(color=COLORS["realized"])))
    fig.add_trace(go.Scatter(x=fc["time"], y=fc["Y_pred"], name="forecast",
                             line=dict(color=COLORS["forecast"], dash="dash")))
    vline(fig, taxi["time"].max(), "last realized")
    if first <= now <= pd.Timestamp(until):
        vline(fig, now, "now")
    fig.update_layout(height=460, margin=dict(t=30, b=10), yaxis_title="trips per hour", hovermode="x unified",
                      legend=dict(orientation="h", y=-0.12))
    st.plotly_chart(fig, width="stretch")

    cols = st.columns(4)
    cols[0].metric("Hours forecast (shown)", f"{len(fc):,}")
    cols[1].metric("Mean forecast", f"{fc['Y_pred'].mean():.1f} trips/h" if len(fc) else "-")
    cols[2].metric("Model", f"v{run.model_version}", help=run.model)
    realized = fc["Y"].notna().sum()
    if realized:
        err = (fc["Y_pred"] - fc["Y"]).abs().mean()
        cols[3].metric("Real error (MAE)", f"{err:.1f} trips/h", help=f"On {realized} hours already realized")
    else:
        cols[3].metric("Real error (MAE)", "not yet", help="Computed once TLC publishes the forecast months")

    gap = (now - taxi["time"].max()).days
    st.info(
        f"Taxi data ends on **{fmt_time(taxi['time'].max())}**: TLC publishes each month about 2 months late. "
        f"The forecast therefore starts there and covers **{gap} days of already-past hours** before reaching now. "
        "Those hours are compared with reality once TLC publishes them (real error above, monitoring tab)."
    )
    st.download_button("Download the shown forecast (CSV)", fc[["time", "Y_pred"]].to_csv(index=False),
                       file_name=f"forecast_{run.run_id[:8]}.csv", mime="text/csv")


# TAB 5: MONITORING ------------------------------------------------------------
def tab_monitoring() -> None:
    drift = load_drift_runs()
    st.subheader("Drift")
    if drift.empty:
        st.info(f"No drift report yet: run `{run_cmd('drift')}`"
                + (" (optional: `--forecast-run <id>` to score a past forecast)." if not DEPLOYED else "."))
    else:
        latest = drift.iloc[-1]
        cols = st.columns(2)
        for col, name in zip(cols, ["target", "weather"]):
            detected = latest.get(f"{name}_drift_detected")
            col.metric(f"{name.capitalize()} drift", "DRIFT" if detected == 1 else "ok",
                       help=f"Share of drifted columns: {latest.get(f'{name}_drift_share', float('nan')):.2f}")
        shares = [c for c in ["target_drift_share", "weather_drift_share"] if c in drift]
        if len(drift) > 1 and shares:
            fig = px.line(drift, x="start_time", y=shares, markers=True, labels={"value": "share", "start_time": ""})
            fig.update_layout(height=280, margin=dict(t=10, b=10))
            st.plotly_chart(fig, width="stretch")
        scores = {c.removeprefix("target_score_").removeprefix("weather_score_"): latest[c]
                  for c in drift.columns if "_score_" in c and pd.notna(latest[c])}
        st.markdown("**Latest scores** (demand: normed Wasserstein, drift if ≥ 0.2; weather: K-S p-value, drift if < 0.05)")
        st.dataframe(pd.DataFrame([scores]), hide_index=True)
        if latest.get("target_drift_detected") == 1:
            st.warning(f"Demand has drifted compared with last year: consider retraining (`{run_cmd('train')}`).")

    st.subheader("Real error of past forecasts")
    runs = load_forecast_runs()
    scored = runs[runs["realized_mae"].notna()] if "realized_mae" in runs else runs.iloc[0:0]
    if scored.empty:
        st.caption("No forecast scored yet. Once TLC publishes the forecast months: "
                   "`python src/drift.py --forecast-run <run id>`"
                   + (" (local runs only: not automated on Azure yet)." if DEPLOYED else "."))
    else:
        st.dataframe(scored[["start", "model_version", "last_realized", "end", "realized_mae"]], hide_index=True)


# PAGE -------------------------------------------------------------------------
def main() -> None:
    sidebar()
    try:
        status = load_status()
    except Exception as e:                                  # missing database, broken store...
        st.error(f"Could not read the project data: {e}")
        if DEPLOYED:
            st.info("Azure: the first load may not be done yet (`./run.ps1 -Wait`), or the `postgres` container restarted "
                    "and lost its data (not persisted): run `./run.ps1` again. Check the MLflow app is running too.")
        else:
            st.info("Check that the database exists (run the ETL first, or check TP_DB) and that the MLflow store is reachable.")
        st.stop()

    for warning in status["warnings"]:
        st.warning(warning, icon="⚠️")

    home, data_tab, models, forecast, monitoring = st.tabs(["🏠 Home", "📊 Data", "🧠 Models", "📈 Forecast", "🩺 Monitoring"])
    with home:
        tab_home(status)
    with data_tab:
        tab_data(status)
    with models:
        tab_models()
    with forecast:
        tab_forecast(status)
    with monitoring:
        tab_monitoring()


main()
