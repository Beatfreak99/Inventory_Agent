# src/data_loader.py
import pandas as pd
import numpy as np
import ast
from datasets import load_dataset

def safe_eval(x):
    """Safely convert stringified lists to actual Python lists."""
    if isinstance(x, str):
        try:
            return ast.literal_eval(x)
        except Exception:
            return []
    return x


def load_and_expand_data(sample_size: int = 10000) -> pd.DataFrame:
    """
    Loads the FreshRetailNet-50K dataset from Hugging Face,
    samples data, expands hourly arrays into 24 rows per day,
    and returns a clean hourly-level DataFrame.

    Parameters:
    ----------
    sample_size : int
        Number of rows to load for training/analysis.

    Returns:
    -------
    pd.DataFrame
        Hourly-expanded dataset ready for modeling.
    """

    print("📦 Loading dataset from Hugging Face...")
    dataset = load_dataset("Dingdong-Inc/FreshRetailNet-50K")

    # Load and sample
    df_train_full = dataset["train"].to_pandas()
    df_train = df_train_full.tail(sample_size).copy()
    df_train.reset_index(drop=True, inplace=True)
    df_train.index = df_train.index + 1

    # Keep relevant columns
    df_hourly_base = df_train[
        [
            "city_id", "store_id", "product_id", "dt",
            "sale_amount", "hours_sale", "stock_hour6_22_cnt", "hours_stock_status",
            "discount", "holiday_flag", "activity_flag",
            "precpt", "avg_temperature", "avg_humidity", "avg_wind_level"
        ]
    ].copy()

    # Parse list-like strings
    df_hourly_base["hours_sale"] = df_hourly_base["hours_sale"].apply(safe_eval)
    df_hourly_base["hours_stock_status"] = df_hourly_base["hours_stock_status"].apply(safe_eval)

    print("🕓 Expanding hourly data into 24-hour records...")
    rows = []
    for _, row in df_hourly_base.iterrows():
        for hour in range(24):
            rows.append({
                "city_id": row["city_id"],
                "store_id": row["store_id"],
                "product_id": row["product_id"],
                "dt": row["dt"],
                "hour": hour,
                "sale": float(row["hours_sale"][hour]),
                "stock_status": int(row["hours_stock_status"][hour]),
                "stock_hour6_22_cnt": row["stock_hour6_22_cnt"],
                "discount": row["discount"],
                "holiday_flag": row["holiday_flag"],
                "activity_flag": row["activity_flag"],
                "precpt": row["precpt"],
                "avg_temperature": row["avg_temperature"],
                "avg_humidity": row["avg_humidity"],
                "avg_wind_level": row["avg_wind_level"]
            })

    df_hourly = pd.DataFrame(rows)

    print("✅ Expansion complete!")
    print(f"Original daily rows: {len(df_hourly_base)} → Expanded hourly rows: {len(df_hourly)}")

    return df_hourly


if __name__ == "__main__":
    # For testing this file directly
    df = load_and_expand_data(10000)
    print(df.head())