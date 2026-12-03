from pathlib import Path
import pandas as pd
import joblib

ROOT = Path(__file__).resolve().parents[1]
df = pd.read_csv(ROOT / "data/processed/clean_data.csv")
model_path = ROOT / "outputs/logistic_model.joblib"
if not model_path.exists():
    raise FileNotFoundError("Run scripts/05_logistic_model.py first.")
model = joblib.load(model_path)

import json
with open(ROOT / "outputs/model_metadata.json") as f:
    metadata = json.load(f)
predictors = metadata["predictors"]
scored = df.dropna(subset=["discontinued"]).copy()
scored["risk_prob"] = model.predict_proba(scored[predictors])[:, 1]

# Match the original R workflow: bottom 50%, next 25%, top 25%.
scored["risk_tier"] = pd.qcut(
    scored["risk_prob"].rank(method="first"),
    q=[0, 0.50, 0.75, 1],
    labels=["Low", "Medium", "High"]
)
tiers = (scored.groupby("risk_tier", observed=False)
         .agg(patients=("discontinued", "size"),
              n_discontinued=("discontinued", "sum"),
              discontinuation_rate=("discontinued", lambda x: round(x.mean()*100, 1)))
         .reset_index())
tiers["pct_of_patients"] = (tiers.patients / tiers.patients.sum() * 100).round(1)
total_dropoffs = tiers.n_discontinued.sum()
tiers["pct_of_dropoffs"] = (tiers.n_discontinued / total_dropoffs * 100).round(1) if total_dropoffs else 0
out = ROOT / "outputs/tables"
out.mkdir(parents=True, exist_ok=True)
tiers.to_csv(out / "risk_tiers.csv", index=False)
scored[["discontinued", "risk_prob", "risk_tier"]].to_csv(out / "patient_risk_scores.csv", index=False)
print(tiers.to_string(index=False))
print("\\nUse these figures for your resume only after validating the model and results.")
