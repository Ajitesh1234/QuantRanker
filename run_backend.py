"""
Master Pipeline Orchestrator with Telegram Alerts
"""

import sys
import subprocess
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

def run_step(step_name, script_path):
    print("\n" + "="*50)
    print(f" ▶️ STARTING: {step_name}")
    print("="*50)
    result = subprocess.run([sys.executable, script_path])
    if result.returncode != 0:
        print(f"❌ ERROR in {step_name}. Pipeline stopped.")
        sys.exit(1)
    print(f"✅ COMPLETED: {step_name}\n")

if __name__ == "__main__":
    run_step("1. Live Market Data Ingestion", "src/fetch_live_data.py")
    run_step("2. Signal Generation & Ranking", "src/predict_live.py")
    run_step("3. Telegram Signal Dispatch", "src/send_alerts.py")
    
    print("="*50)
    print(" 🎉 BACKEND PIPELINE COMPLETED SUCCESSFULLY!")
    print(" Check 'data/latest_live_signals.csv' for outputs.")
    print("="*50)
