import subprocess
import sys

for script in ["task5_validation.py", "update_results_task5.py"]:
    print(f"Running {script}...")
    subprocess.run([sys.executable, script], check=True)

print("Completed Member 3 kickoff validation and results.json update.")