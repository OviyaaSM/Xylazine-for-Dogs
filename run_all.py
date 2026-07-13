"""
Main runner script for Xylazine Dosage Detection Pipeline
Executes all stages: EDA, Preprocessing, Feature Engineering, Training, Evaluation
"""

import subprocess
import sys

scripts = [
    ("eda.py", "Exploratory Data Analysis"),
    ("preprocessing.py", "Preprocessing"),
    ("feature_engineering.py", "Feature Engineering"),
    ("train.py", "Training"),
    ("evaluate.py", "Evaluation"),
]

print("=" * 60)
print("Xylazine Dosage Detection Pipeline")
print("=" * 60)

for script, description in scripts:
    print(f"\n[Running] {description}...")
    try:
        result = subprocess.run([sys.executable, script], check=True)
        print(f"[✓ Completed] {description}")
    except subprocess.CalledProcessError as e:
        print(f"[✗ Error] {description} failed with exit code {e.returncode}")
        sys.exit(1)
    except FileNotFoundError:
        print(f"[⚠ Warning] {script} not found, skipping...")

print("\n" + "=" * 60)
print("Pipeline Complete!")
print("=" * 60)
