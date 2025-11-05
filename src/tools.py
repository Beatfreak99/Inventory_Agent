# src/tools.py
import os
import time
import logging
import matplotlib.pyplot as plt

# ----------------------------
# Logger Setup
# ----------------------------
def setup_logger(name="inventory_agent", log_file="inventory.log", level=logging.INFO):
    """Sets up and returns a simple logger."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.FileHandler(log_file, mode="a")
        formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.setLevel(level)
    return logger


# ----------------------------
# Timer Context Manager
# ----------------------------
class Timer:
    """Simple timer for measuring execution time."""
    def __init__(self, label="Task"):
        self.label = label
        self.start = None

    def __enter__(self):
        print(f"⏳ Starting {self.label}...")
        self.start = time.time()
        return self

    def __exit__(self, *args):
        duration = time.time() - self.start
        print(f"✅ {self.label} completed in {duration:.2f} sec.")


# ----------------------------
# Plot Utilities
# ----------------------------
def save_plot(fig, name, folder="reports/plots"):
    """Save plot to file (used for automated reporting)."""
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, f"{name}.png")
    fig.savefig(path, bbox_inches="tight")
    print(f"📊 Saved plot: {path}")
    return path