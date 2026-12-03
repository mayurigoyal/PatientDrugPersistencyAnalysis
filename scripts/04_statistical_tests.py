from pathlib import Path
import pandas as pd
from scipy.stats import chi2_contingency, ttest_ind

ROOT = Path(__file__).resolve().parents[1]
df = pd.read_csv(ROOT / "data/processed/clean_data.csv")
out = ROOT / "outputs/tables"
out.mkdir(parents=True, exist_ok=True)

exclude = {"persistency_flag", "discontinued", "adherent_flag"}
categorical = [c for c in df.select_dtypes(include=["object", "category"]).columns if c not in exclude]
numeric = [c for c in df.select_dtypes(include="number").columns if c not in exclude]

chi_rows = []
for col in categorical:
    table = pd.crosstab(df[col], df["discontinued"])
    if table.shape[0] > 1 and table.shape[1] > 1:
        stat, p, _, _ = chi2_contingency(table)
        chi_rows.append({"variable": col, "chi_sq": stat, "p_value": p})
chi = pd.DataFrame(chi_rows).sort_values("p_value") if chi_rows else pd.DataFrame(columns=["variable","chi_sq","p_value"])

t_rows = []
for col in numeric:
    a = df.loc[df.discontinued == 0, col].dropna()
    b = df.loc[df.discontinued == 1, col].dropna()
    if len(a) and len(b):
        stat, p = ttest_ind(a, b, equal_var=False)
        t_rows.append({"variable": col, "mean_persistent": a.mean(),
                       "mean_discontinued": b.mean(), "p_value": p})
ttests = pd.DataFrame(t_rows).sort_values("p_value") if t_rows else pd.DataFrame(columns=["variable","mean_persistent","mean_discontinued","p_value"])

chi.to_csv(out / "chi_square_results.csv", index=False)
ttests.to_csv(out / "t_test_results.csv", index=False)
print("\\nTop significant categorical drivers:")
print(chi.head(10).to_string(index=False))
print("\\nNumeric drivers:")
print(ttests.head(10).to_string(index=False))

if "dexa_freq_during_rx" in df.columns:
    median = df["dexa_freq_during_rx"].median()
    df["dexa_group"] = df["dexa_freq_during_rx"].le(median).map(
        {True: "Fewer DEXA scans", False: "More DEXA scans"})
    rates = (df.groupby("dexa_group", observed=False)
             .agg(patients=("discontinued","size"), rate=("discontinued","mean"))
             .reset_index())
    rates.to_csv(out / "dexa_group_rates.csv", index=False)
    print("\\nDEXA group rates:")
    print(rates.to_string(index=False))
    if set(rates.dexa_group) == {"Fewer DEXA scans", "More DEXA scans"}:
        r = rates.set_index("dexa_group").rate
        print("Relative risk (fewer vs more):", round(r["Fewer DEXA scans"]/r["More DEXA scans"], 2))
