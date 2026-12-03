from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
df = pd.read_csv(ROOT / "data/processed/clean_data.csv")
plots = ROOT / "outputs/plots"
tables = ROOT / "outputs/tables"
plots.mkdir(parents=True, exist_ok=True)
tables.mkdir(parents=True, exist_ok=True)

def rate_by(data, variable):
    return (data.groupby(variable, observed=False)
            .agg(patients=("discontinued", "size"),
                 n_discontinued=("discontinued", "sum"),
                 rate=("discontinued", "mean"))
            .assign(rate=lambda x: (x["rate"]*100).round(1))
            .sort_values("rate", ascending=False).reset_index())

variables = [
    "gender", "race", "region", "age_bucket", "ntm_speciality_bucket",
    "dexa_during_rx", "gluco_record_during_rx", "frag_frac_during_rx",
    "risk_segment_during_rx", "injectable_experience_during_rx"
]
for var in [v for v in variables if v in df.columns]:
    table = rate_by(df, var)
    table.to_csv(tables / f"rate_by_{var}.csv", index=False)
    ax = table.plot(kind="barh", x=var, y="rate", legend=False, figsize=(8, 5))
    ax.set(title=f"Discontinuation rate by {var}", xlabel="% discontinued", ylabel="")
    plt.tight_layout()
    plt.savefig(plots / f"rate_by_{var}.png", dpi=150)
    plt.close()

if "dexa_freq_during_rx" in df.columns:
    df.boxplot(column="dexa_freq_during_rx", by="discontinued")
    plt.title("DEXA scans during therapy")
    plt.suptitle("")
    plt.xlabel("Discontinued (0 = No, 1 = Yes)")
    plt.ylabel("Number of DEXA scans")
    plt.tight_layout()
    plt.savefig(plots / "dexa_freq_boxplot.png", dpi=150)
    plt.close()
print("EDA done. Check outputs/plots and outputs/tables.")
