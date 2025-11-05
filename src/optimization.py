# src/optimization.py
import numpy as np
import pandas as pd
import optuna
from tqdm import tqdm
from src.simulation import simulate_inventory_with_perish
from src.forecasting import run_forecasting_pipeline
from src.data_loader import load_and_expand_data


def run_optuna_for_case(case_name, settings, forecast_period, avg_daily, n_trials=20):
    """
    Runs Optuna optimization for a single case (A, B, or C).
    Optimizes reorder policies to minimize total inventory cost while 
    balancing waste and stockout penalties.
    """

    wc = settings["waste_cost_per_unit"]
    sc = settings["stockout_cost_per_unit"]
    perish_days = settings["perish_days"]
    target_service = settings["target_service"]
    HOLDING_COST = 0.5
    PENALTY = avg_daily * 200.0

    def objective(trial):
        policy = {
            "initial_inventory": trial.suggest_int("initial_inventory", int(1.5 * avg_daily), int(2.2 * avg_daily)),
            "reorder_point": trial.suggest_int("reorder_point", int(1.0 * avg_daily), int(1.4 * avg_daily)),
            "reorder_quantity": trial.suggest_int("reorder_quantity", int(1.3 * avg_daily), int(1.9 * avg_daily)),
            "lead_time": trial.suggest_int("lead_time", 1, 2),
            "holding_cost_per_unit": HOLDING_COST,
            "waste_cost_per_unit": wc,
            "stockout_cost_per_unit": sc,
        }

        df_temp, s = simulate_inventory_with_perish(forecast_period, policy, perish_days=perish_days)
        penalty = PENALTY if s["service_level"] < target_service else 0
        return s["total_cost"] + penalty

    print(f"🧠 Running Optuna optimization for case: {case_name} ({n_trials} trials)...")
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=42))

    with tqdm(total=n_trials, desc=f"🔁 {case_name} Trials") as pbar:
        def callback(study, trial):
            pbar.update(1)
        study.optimize(objective, n_trials=n_trials, callbacks=[callback], show_progress_bar=False)

    best = study.best_params
    best_policy = {
        "initial_inventory": best["initial_inventory"],
        "reorder_point": best["reorder_point"],
        "reorder_quantity": best["reorder_quantity"],
        "lead_time": best["lead_time"],
        "holding_cost_per_unit": HOLDING_COST,
        "waste_cost_per_unit": wc,
        "stockout_cost_per_unit": sc,
    }

    df_sim, summary = simulate_inventory_with_perish(forecast_period, best_policy, perish_days=perish_days)
    print(f"✅ {case_name}: Total Cost={summary['total_cost']:.2f}, Service={summary['service_level']:.3f}, Waste={summary['total_waste']:.1f}, Lost Sales={summary['total_lost_sales']:.1f}")
    return best_policy, summary, df_sim


def run_full_optimization(forecast_period):
    """Runs all optimization scenarios (A, B, and C) and prints comparative results."""
    print("🚀 Starting Optimization Process...")
    avg_daily = float(forecast_period["forecast_demand"].mean())

    cases = {
        "A_waste_expensive": {
            "waste_cost_per_unit": 5.0,
            "stockout_cost_per_unit": 1.0,
            "perish_days": 3,
            "target_service": 0.70,
        },
        "B_stockout_expensive": {
            "waste_cost_per_unit": 1.0,
            "stockout_cost_per_unit": 5.0,
            "perish_days": 6,
            "target_service": 0.92,
        },
        "C_balanced": {
            "waste_cost_per_unit": 2.0,
            "stockout_cost_per_unit": 2.0,
            "perish_days": 5,
            "target_service": 0.85,
        },
    }

    all_out = {}
    for name, st in cases.items():
        pol, summ, dfb = run_optuna_for_case(name, st, forecast_period, avg_daily, n_trials=5)
        all_out[name] = {"policy": pol, "summary": summ, "df": dfb}

    rows = []
    for name, pack in all_out.items():
        p, s = pack["policy"], pack["summary"]
        rows.append({
            "Case": name,
            "Service Level": round(s["service_level"], 3),
            "Total Cost": round(s["total_cost"], 2),
            "Lost Sales": round(s["total_lost_sales"], 2),
            "Waste": round(s["total_waste"], 2),
            "Initial Inventory": p["initial_inventory"],
            "ROP": p["reorder_point"],
            "ROQ": p["reorder_quantity"],
            "LT": p["lead_time"],
        })

    results_df = pd.DataFrame(rows).sort_values("Total Cost")
    print("\n📊 Optimization Summary:")
    print(results_df)
    return results_df, all_out


# ===============================================
# ✅ Main Entry Point
# ===============================================
if __name__ == "__main__":
    from src.data_loader import load_and_expand_data
    from src.forecasting import run_forecasting_pipeline

    df_hourly = load_and_expand_data(sample_size=5000)
    forecast_period, df_hourly = run_forecasting_pipeline(df_hourly, product_id=267, horizon_days=30)
    results_df, all_out = run_full_optimization(forecast_period)

    results_df.to_csv("output/optimization_results.csv", index=False)
    print("\n💾 Results saved to output/optimization_results.csv")