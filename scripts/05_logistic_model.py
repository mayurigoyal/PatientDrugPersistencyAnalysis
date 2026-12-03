from pathlib import Path
import json
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score, roc_curve, confusion_matrix, classification_report
from sklearn.linear_model import LogisticRegression
from sklearn.base import clone

ROOT = Path(__file__).resolve().parents[1]
df = pd.read_csv(ROOT / "data/processed/clean_data.csv")
candidate = [
    "gender", "race", "region", "age_bucket", "ntm_speciality_bucket",
    "dexa_freq_during_rx", "gluco_record_during_rx", "frag_frac_during_rx",
    "risk_segment_during_rx", "tscore_bucket_during_rx",
    "injectable_experience_during_rx", "idn_indicator", "count_of_risks"
]
predictors = [c for c in candidate if c in df.columns]
if not predictors:
    raise ValueError("None of the expected predictor columns were found.")
model_df = df[["discontinued"] + predictors].dropna(subset=["discontinued"]).copy()
X, y = model_df[predictors], model_df["discontinued"].astype(int)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, random_state=42, stratify=y)

cat = X.select_dtypes(include=["object", "category"]).columns.tolist()
num = [c for c in predictors if c not in cat]
preprocess = ColumnTransformer([
    ("numeric", Pipeline([("imputer", SimpleImputer(strategy="median"))]), num),
    ("categorical", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ]), cat)
])
pipeline = Pipeline([
    ("preprocess", preprocess),
    ("model", LogisticRegression(max_iter=2000, class_weight="balanced"))
])
pipeline.fit(X_train, y_train)
prob = pipeline.predict_proba(X_test)[:, 1]
pred = (prob >= 0.5).astype(int)
auc = roc_auc_score(y_test, prob)
print("ROC-AUC:", round(auc, 3))
print("\\nConfusion matrix:\\n", confusion_matrix(y_test, pred))
print("\\nClassification report:\\n", classification_report(y_test, pred, zero_division=0))

fpr, tpr, _ = roc_curve(y_test, prob)
plt.figure(figsize=(6, 5))
plt.plot(fpr, tpr, label=f"AUC = {auc:.3f}")
plt.plot([0, 1], [0, 1], linestyle="--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.tight_layout()
(ROOT / "outputs/plots").mkdir(parents=True, exist_ok=True)
plt.savefig(ROOT / "outputs/plots/roc_curve.png", dpi=150)
plt.close()

# Export interpretable odds ratios using statsmodels on a one-hot encoded design matrix.
Xt = pipeline.named_steps["preprocess"].transform(X_train)
Xv = pipeline.named_steps["preprocess"].transform(X_test)
feature_names = pipeline.named_steps["preprocess"].get_feature_names_out()
Xt_df = pd.DataFrame(Xt.toarray() if hasattr(Xt, "toarray") else Xt,
                     columns=feature_names, index=X_train.index)
try:
    sm_model = sm.Logit(y_train, sm.add_constant(Xt_df, has_constant="add")).fit(disp=False)
    ci = sm_model.conf_int()
    odds = pd.DataFrame({
        "term": sm_model.params.index,
        "odds_ratio": sm_model.params.values,
        "p_value": sm_model.pvalues.values,
        "conf_low": ci[0].values,
        "conf_high": ci[1].values
    })
    for col in ["odds_ratio", "conf_low", "conf_high"]:
        odds[col] = odds[col].apply(lambda v: float(__import__("math").exp(v)) if abs(v) < 700 else float("inf"))
    odds = odds[odds.term != "const"].sort_values("p_value")
    odds.to_csv(ROOT / "outputs/tables/odds_ratios.csv", index=False)
except Exception as exc:
    print("Could not calculate statsmodels odds ratios:", exc)

import joblib
joblib.dump(pipeline, ROOT / "outputs/logistic_model.joblib")
(ROOT / "outputs").mkdir(exist_ok=True)
with open(ROOT / "outputs/model_metadata.json", "w") as f:
    json.dump({"predictors": predictors, "auc": auc, "threshold": 0.5}, f, indent=2)
print("Saved model and evaluation outputs.")
