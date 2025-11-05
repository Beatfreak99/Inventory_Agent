# main.py
from agent_runner import run_inventory_agent

def main():
    print("🧭 Starting Inventory Planning Agent...")
    forecast, report = run_inventory_agent(product_id=267)
    print("✅ Done! Report generated.")

if __name__ == "__main__":
    main()