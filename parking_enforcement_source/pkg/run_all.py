"""
Run the full pipeline end-to-end.
Usage:
  1. Put the dataset at  data/violations.csv
  2. python run_all.py
Outputs the interactive console at dashboard/parking_enforcement_dashboard.html
"""
import subprocess, sys, os
STEPS = [
    'src/stage1_clean.py',
    'src/stage2_hotspots.py',
    'src/stage3_score_and_deploy.py',
    'src/build_dashboard.py',
]
if not os.path.exists('data/violations.csv'):
    sys.exit("ERROR: place the dataset at data/violations.csv first.")
for s in STEPS:
    print(f"\n=== running {s} ===")
    subprocess.run([sys.executable, s], check=True)
print("\nDONE -> open dashboard/parking_enforcement_dashboard.html")
