from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = ROOT / "data" / "raw" / "healthcare_dataset.csv"

if not DATA_FILE.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATA_FILE}\n"
        "Place the Kaggle Healthcare Dataset: Drug Persistency CSV here "
        "and name it healthcare_dataset.csv."
    )

df = pd.read_csv(DATA_FILE)
print("Rows:", len(df), "Columns:", len(df.columns))
print(df.info())
if "Persistency_Flag" not in df.columns:
    raise ValueError(
        "This CSV does not contain 'Persistency_Flag'. The supplied "
        "real_drug_dataset.csv has columns for drug, condition, dosage, "
        "treatment duration and improvement, but no persistency outcome. "
        "Use the Healthcare Dataset: Drug Persistency CSV for this project."
    )
print("\\nTarget distribution:")
print(df["Persistency_Flag"].value_counts(dropna=False))
