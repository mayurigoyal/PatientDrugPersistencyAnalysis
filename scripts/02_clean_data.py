from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
source = ROOT / "data/raw/healthcare_dataset.csv"
destination = ROOT / "data/processed/clean_data.csv"

if not source.exists():
    raise FileNotFoundError(f"Missing {source}. Add the required persistency dataset.")
df = pd.read_csv(source)
df.columns = (df.columns.str.strip().str.lower()
              .str.replace(r"[^a-z0-9]+", "_", regex=True)
              .str.strip("_"))

if "persistency_flag" not in df.columns:
    raise ValueError(
        "Required target 'Persistency_Flag' is missing. The included "
        "real_drug_dataset.csv is a different dataset and cannot support "
        "discontinuation analysis."
    )

print("Duplicate rows:", df.duplicated().sum())
df = df.drop_duplicates().copy()

na_counts = df.isna().sum()
print("\\nMissing values per column:")
print(na_counts[na_counts > 0])

df["discontinued"] = (df["persistency_flag"].astype(str).str.strip()
                      .str.lower().eq("non-persistent").astype(int))
df = df.drop(columns=["ptid"], errors="ignore")
for col in df.select_dtypes(include="object").columns:
    df[col] = df[col].astype("category")

destination.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(destination, index=False)
print(f"Final shape: {df.shape[0]} rows x {df.shape[1]} columns")
print(f"Discontinuation rate: {df['discontinued'].mean()*100:.1f}%")
print("Saved:", destination)
