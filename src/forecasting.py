# src/forecasting.py
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from prophet import Prophet
import matplotlib.pyplot as plt

import os
os.environ["PROPHET_BACKEND"] = "PYSTAN"



def correct_latent_demand(df_hourly: pd.DataFrame) -> pd.DataFrame:
    """
    Step 1️⃣: Correct censored sales using LightGBM regression model
    (predict 'true' demand when stock_status = 1)
    """

    df = df_hourly.copy()
    df["sale"] = df["sale"].astype(float)
    df["dt"] = pd.to_datetime(df["dt"])

    # Feature engineering
    df["weekday"] = df["dt"].dt.weekday
    df["is_weekend"] = df["weekday"].isin([5, 6]).astype(int)
    df = df.sort_values(["product_id", "store_id", "dt", "hour"])

    # Lag features
    df["sale_shift1"] = df.groupby(["product_id", "store_id"])["sale"].shift(1).fillna(0)
    df["sale_roll24"] = (
        df.groupby(["product_id", "store_id"])["sale"]
        .rolling(window=24, min_periods=1)
        .mean()
        .reset_index(level=[0, 1], drop=True)
    ).fillna(0)

    features = [
        "hour",
        "weekday",
        "is_weekend",
        "discount",
        "holiday_flag",
        "avg_temperature",
        "sale_shift1",
        "sale_roll24",
    ]
    for col in features:
        df[col] = df[col].fillna(0)

    # Train only on in-stock hours
    train_df = df[df["stock_status"] == 0].copy()
    X = train_df[features]
    y = train_df["sale"].values
    X_tr, X_val, y_tr, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

    # LightGBM setup
    lgb_train = lgb.Dataset(X_tr, y_tr)
    lgb_val = lgb.Dataset(X_val, y_val, reference=lgb_train)
    params = {
        "objective": "regression",
        "metric": "rmse",
        "learning_rate": 0.05,
        "num_leaves": 31,
        "verbose": -1,
    }

    model = lgb.train(
        params,
        lgb_train,
        valid_sets=[lgb_train, lgb_val],
        num_boost_round=1000,
        callbacks=[lgb.early_stopping(stopping_rounds=50)],
    )

    y_pred = model.predict(X_val, num_iteration=model.best_iteration)
    print(f"✅ Latent Demand Correction: Val RMSE = {np.sqrt(mean_squared_error(y_val, y_pred)):.4f}")

    # Predict censored rows
    censored = df[df["stock_status"] == 1].copy()
    censored["pred_sale"] = model.predict(censored[features], num_iteration=model.best_iteration)
    censored["pred_sale"] = censored["pred_sale"].clip(lower=0)

    # Merge corrected sales
    df = df.merge(
        censored[["product_id", "store_id", "dt", "hour", "pred_sale"]],
        on=["product_id", "store_id", "dt", "hour"],
        how="left",
    )
    df["imputed_sale"] = np.where(df["stock_status"] == 0, df["sale"], df["pred_sale"].fillna(0))
    return df


def forecast_with_prophet(df_hourly: pd.DataFrame, product_id: int, horizon_days: int = 14) -> pd.DataFrame:
    """
    Step 2️⃣: Forecast daily demand for a given product using Prophet,
    leveraging imputed sales as corrected demand.
    """

    df_hourly["dt"] = pd.to_datetime(df_hourly["dt"])
    df_hourly["datetime"] = df_hourly["dt"] + pd.to_timedelta(df_hourly["hour"], unit="h")

    df_p = df_hourly[df_hourly["product_id"] == product_id].copy()
    sale_col = "imputed_sale" if "imputed_sale" in df_p.columns else "sale"
    df_p[sale_col] = df_p[sale_col].astype(float)
    df_p["date"] = df_p["datetime"].dt.date

    # Aggregate to daily
    agg = {
        sale_col: "sum",
        "discount": "mean",
        "holiday_flag": "max",
        "precpt": "mean",
        "avg_temperature": "mean",
        "avg_humidity": "mean",
        "avg_wind_level": "mean",
    }
    df_daily = df_p.groupby("date", as_index=False).agg(agg)
    df_daily = df_daily.rename(columns={"date": "ds", sale_col: "y"})
    df_daily["ds"] = pd.to_datetime(df_daily["ds"])
    df_daily = df_daily.sort_values("ds")

    # Fill missing days
    full_dates = pd.date_range(df_daily["ds"].min(), df_daily["ds"].max(), freq="D")
    df_daily = df_daily.set_index("ds").reindex(full_dates).rename_axis("ds").reset_index()
    cols = ["y", "discount", "holiday_flag", "precpt", "avg_temperature", "avg_humidity", "avg_wind_level"]
    df_daily[cols] = df_daily[cols].fillna(method="ffill")
    df_daily["y"] = df_daily["y"].clip(lower=0)

    # Prophet setup
    m = Prophet(daily_seasonality=True, weekly_seasonality=True, yearly_seasonality=False, changepoint_prior_scale=0.1)
    for reg in ["holiday_flag", "discount", "avg_temperature", "avg_humidity", "avg_wind_level", "precpt"]:
        if reg in df_daily.columns:
            m.add_regressor(reg)

    regressors = ["holiday_flag", "discount", "avg_temperature", "avg_humidity", "avg_wind_level", "precpt"]
    reg_subset = [c for c in regressors if c in df_daily.columns]
    m.fit(df_daily[["ds", "y"] + reg_subset])

    # Forecast
    future = m.make_future_dataframe(periods=horizon_days, freq="D")
    last_vals = df_daily.iloc[-1]
    for reg in reg_subset:
        future[reg] = last_vals[reg]

    forecast = m.predict(future)
    forecast_period = forecast[["ds", "yhat"]].tail(horizon_days).rename(columns={"ds": "date", "yhat": "forecast_demand"})
    forecast_period["forecast_demand"] = forecast_period["forecast_demand"].clip(lower=0)

    import matplotlib
    matplotlib.use("Agg")  # disables GUI blocking mode
    m.plot(forecast)
    plt.title(f"Prophet Forecast — Product {product_id}")
    plt.savefig(f"output/forecast_product_{product_id}.png")
    plt.close()

    return forecast_period


def run_forecasting_pipeline(df_hourly: pd.DataFrame = None, product_id: int = 267, horizon_days: int = 14):
    """
    Runs the complete forecasting pipeline:
    1. Correct censored demand using LightGBM
    2. Forecast using Prophet
    """

    from src.data_loader import load_and_expand_data

    print("🚀 Starting Forecasting Pipeline...")

    # ✅ Auto-load data if not provided
    if df_hourly is None:
        df_hourly = load_and_expand_data(sample_size=5000)

    df_corrected = correct_latent_demand(df_hourly)
    forecast_period = forecast_with_prophet(df_corrected, product_id, horizon_days)

    print("✅ Forecasting Complete.")
    return forecast_period, df_hourly


if __name__ == "__main__":
    from src.data_loader import load_and_expand_data
    df_hourly = load_and_expand_data(sample_size=5000)
    forecast_period, df_hourly  = run_forecasting_pipeline(df_hourly, product_id=267)
    print(forecast_period.head())