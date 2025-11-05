# agent_runner.py
import os
import time
from tqdm import tqdm
import pandas as pd
from src.data_loader import load_and_expand_data
from src.forecasting import run_forecasting_pipeline
from src.simulation import simulate_inventory_with_perish
from src.optimization import run_optuna_for_case
from dotenv import load_dotenv
import google.generativeai as genai

load_dotenv()
genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

def run_inventory_agent(product_id=267, horizon_days=30):
    print(f"🤖 Running Inventory Agent for Product: {product_id}")

    # Step 1 — Load and Expand Data
    df_hourly = load_and_expand_data(sample_size=5000)
    print("✅ Data loaded. Starting forecasting...")

    # Step 2 — Forecasting with Progress Bar
    print("🔮 Running Prophet forecasting (this may take 1–2 minutes)...")
    with tqdm(total=100, desc="Prophet Forecast Progress") as pbar:
        for i in range(0, 100, 10):
            time.sleep(0.3)
            pbar.update(10)
    forecast_period, df_hourly = run_forecasting_pipeline(df_hourly, product_id, horizon_days)


    if forecast_period is None or forecast_period.empty:
        print("⚠️ Forecast returned empty. Exiting early.")
        return None, None, None

    print(f"✅ Forecasting completed — {len(forecast_period)} days forecasted.")
    print("🚀 Starting Optimization Process...")

    # Step 3 — Optimization (just one test case for now)
    avg_daily = float(forecast_period["forecast_demand"].mean())
    base_policy = {
        "waste_cost_per_unit": 2.0,
        "stockout_cost_per_unit": 2.0,
        "perish_days": 5,
        "target_service": 0.85,
    }

    best_policy, summary, df_sim = run_optuna_for_case(
        case_name="C_balanced",
        settings=base_policy,
        forecast_period=forecast_period,
        avg_daily=avg_daily,
        n_trials=5  # reduce for testing
    )

    print("✅ Optimization done.")
    print(summary)

    # Step 4 — Generate Gemini report
    report_prompt = f"""
    Summarize the inventory optimization results.
    Product: {product_id}
    Service Level: {summary['service_level']}
    Total Cost: {summary['total_cost']}
    Lost Sales: {summary['total_lost_sales']}
    Waste: {summary['total_waste']}
    Suggest improvements and business insights.
    """

    model = genai.GenerativeModel("gemini-2.0-flash")
    report = model.generate_content(report_prompt)
    report_text = report.text if hasattr(report, "text") else str(report)

    output_dir = "output"
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, f"agent_report_{product_id}.txt"), "w", encoding="utf-8") as f:
        f.write(report_text)

    print(f"📄 Report saved to {output_dir}/agent_report_{product_id}.txt")

    return summary, df_sim, report_text


# ==========================================================
# 4️⃣ Run standalone
# ==========================================================
if __name__ == "__main__":
    results_df, summary_text, _ = run_inventory_agent(product_id=267, horizon_days=30)
