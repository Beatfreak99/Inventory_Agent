# src/simulation.py
import pandas as pd
import matplotlib.pyplot as plt


# ----------------------------
# 1️⃣ Basic Non-Perishable Simulation
# ----------------------------
def simulate_inventory(forecast_df: pd.DataFrame, policy: dict, label: str = "Baseline"):
    """
    Simulates inventory levels over a forecast period (non-perishable goods).

    Parameters
    ----------
    forecast_df : pd.DataFrame
        DataFrame containing 'date' and 'forecast_demand'.
    policy : dict
        Inventory policy with keys:
        ['initial_inventory', 'reorder_point', 'reorder_quantity', 'lead_time',
         'holding_cost_per_unit', 'stockout_cost_per_unit']
    label : str
        Scenario label (for summaries or multiple runs).

    Returns
    -------
    df_result : pd.DataFrame
        Daily simulation results.
    summary : dict
        Summary of key metrics (cost, lost sales, service level).
    """
    inventory = policy["initial_inventory"]
    results = []

    for _, row in forecast_df.iterrows():
        demand = float(row["forecast_demand"])
        sales = min(inventory, demand)
        lost_sales = max(demand - inventory, 0)
        end_inventory = max(inventory - demand, 0)

        # cost components
        holding_cost = end_inventory * policy["holding_cost_per_unit"]
        stockout_cost = lost_sales * policy["stockout_cost_per_unit"]
        total_cost = holding_cost + stockout_cost

        results.append({
            "date": row["date"],
            "demand": demand,
            "sales": sales,
            "lost_sales": lost_sales,
            "end_inventory": end_inventory,
            "total_cost": total_cost
        })

        inventory = end_inventory

    df_result = pd.DataFrame(results)
    summary = {
        "Scenario": label,
        "Total Cost": df_result["total_cost"].sum(),
        "Total Lost Sales": df_result["lost_sales"].sum(),
        "Service Level": 1 - (df_result["lost_sales"].sum() / df_result["demand"].sum())
    }

    return df_result, summary


# ----------------------------
# 2️⃣ Perishable Inventory Simulation (FIFO + Spoilage)
# ----------------------------
def simulate_inventory_with_perish(forecast_df: pd.DataFrame, policy: dict, perish_days: int = 5):
    """
    Simulates inventory with perishability and FIFO-based waste tracking.

    Parameters
    ----------
    forecast_df : pd.DataFrame
        Must include 'date' and 'forecast_demand'.
    policy : dict
        Includes reorder thresholds, costs, and lead time.
    perish_days : int
        Shelf life in days.

    Returns
    -------
    df_sim : pd.DataFrame
        Daily simulation (demand, sales, waste, etc.)
    summary : dict
        Aggregated KPIs.
    """
    inv = []  # list of [qty, age]
    results = []
    rp = policy["reorder_point"]
    rq = policy["reorder_quantity"]
    lt = policy["lead_time"]
    hc = policy["holding_cost_per_unit"]
    sc = policy["stockout_cost_per_unit"]
    wc = policy.get("waste_cost_per_unit", 1.0)

    inv.append([policy["initial_inventory"], 0])
    f = forecast_df.copy()
    f["forecast_demand"] = f["forecast_demand"].clip(lower=0)

    pending = []  # deliveries pending
    for i, row in f.reset_index(drop=True).iterrows():
        demand = float(row["forecast_demand"])

        # process arrivals
        for a in [o for o in pending if o[0] == i]:
            inv.append([a[1], 0])
            pending.remove(a)

        # spoilage aging
        new_inv = []
        waste_today = 0
        for qty, age in inv:
            age2 = age + 1
            if age2 >= perish_days:
                waste_today += qty
            else:
                new_inv.append([qty, age2])
        inv = new_inv

        total = sum(q for q, _ in inv)
        sales = min(total, demand)
        lost = demand - sales

        # remove sold inventory FIFO
        to_sell = sales
        new_inv = []
        for qty, age in inv:
            if to_sell <= 0:
                new_inv.append([qty, age])
            elif qty <= to_sell:
                to_sell -= qty
            else:
                new_inv.append([qty - to_sell, age])
                to_sell = 0
        inv = new_inv

        end_inv = sum(q for q, _ in inv)
        holding = end_inv * hc
        stockout = lost * sc
        waste_cost = waste_today * wc
        total_cost = holding + stockout + waste_cost

        # reorder after serving demand
        if end_inv < rp:
            pending.append((i + lt, rq))

        results.append({
            "date": row["date"],
            "demand": demand,
            "sales": sales,
            "lost_sales": lost,
            "waste": waste_today,
            "end_inventory": end_inv,
            "total_cost": total_cost
        })

    df_sim = pd.DataFrame(results)
    fulfilled = df_sim["sales"].sum()
    total_dem = df_sim["demand"].sum()

    summary = {
        "total_cost": float(df_sim["total_cost"].sum()),
        "total_lost_sales": float(df_sim["lost_sales"].sum()),
        "total_waste": float(df_sim["waste"].sum()),
        "service_level": float(fulfilled / total_dem) if total_dem > 0 else 1.0
    }

    return df_sim, summary


# ----------------------------
# 3️⃣ Visualization Utilities
# ----------------------------
def plot_inventory_simulation(df_sim: pd.DataFrame, title: str = "Inventory Simulation"):
    """Plots demand, sales, and inventory trends."""
    plt.figure(figsize=(10, 5))
    plt.plot(df_sim["date"], df_sim["demand"], label="Forecasted Demand", color="orange", linewidth=2)
    plt.plot(df_sim["date"], df_sim["sales"], label="Sales Fulfilled", color="green", linewidth=2)
    plt.plot(df_sim["date"], df_sim["end_inventory"], label="Inventory Level", color="blue", linewidth=2)
    plt.title(title)
    plt.xlabel("Date")
    plt.ylabel("Units")
    plt.legend()
    plt.grid(True)
    plt.show()


def plot_waste(df_sim: pd.DataFrame):
    """Plots waste trends (daily + cumulative)."""
    if "waste" not in df_sim.columns:
        print("⚠️ No waste column found — skipping waste plots.")
        return

    plt.figure(figsize=(10, 4))
    plt.bar(df_sim["date"], df_sim["waste"], color="red")
    plt.title("Daily Waste (Units Expired)")
    plt.xlabel("Date")
    plt.ylabel("Units Wasted")
    plt.grid(True, axis="y")
    plt.show()

    plt.figure(figsize=(10, 4))
    plt.plot(df_sim["date"], df_sim["waste"].cumsum(), color="red", linewidth=2)
    plt.title("Cumulative Waste Over Time")
    plt.xlabel("Date")
    plt.ylabel("Total Units Wasted")
    plt.grid(True)
    plt.show()


def plot_waste_highlight(df_sim: pd.DataFrame):
    """Highlights waste occurrence days on inventory levels."""
    if "waste" not in df_sim.columns:
        print("⚠️ No waste column found — skipping waste highlight plot.")
        return

    plt.figure(figsize=(10, 4))
    plt.plot(df_sim["date"], df_sim["end_inventory"], label="Inventory Level", color="blue")
    plt.plot(df_sim["date"], df_sim["sales"], label="Sales Fulfilled", color="green")
    plt.scatter(
        df_sim.loc[df_sim["waste"] > 0, "date"],
        df_sim.loc[df_sim["waste"] > 0, "end_inventory"],
        color="red", label="Waste Occurred", s=60
    )
    plt.title("Inventory & Sales — Waste Days Highlighted")
    plt.xlabel("Date")
    plt.ylabel("Units")
    plt.legend()
    plt.grid(True)
    plt.show()


# ----------------------------
# 4️⃣ Standalone Testing
# ----------------------------
if __name__ == "__main__":
    # quick local test
    from src.forecasting import run_forecasting_pipeline
    from src.data_loader import load_and_expand_data

    df_hourly = load_and_expand_data(sample_size=5000)
    forecast_period = run_forecasting_pipeline(df_hourly, product_id=267, horizon_days=14)

    baseline_policy = {
        "initial_inventory": 600,
        "reorder_point": 300,
        "reorder_quantity": 400,
        "lead_time": 2,
        "holding_cost_per_unit": 0.5,
        "stockout_cost_per_unit": 1.0,
        "waste_cost_per_unit": 2.0,
    }

    df_sim, summary = simulate_inventory_with_perish(forecast_period, baseline_policy)
    print(summary)
    plot_inventory_simulation(df_sim)
    plot_waste(df_sim)
    plot_waste_highlight(df_sim)