import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, roc_auc_score, confusion_matrix, roc_curve
)
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
import joblib
import shap
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import json
import os

df = pd.read_excel("health_risk_dataset.xlsx")

exercise_map = {"Low": 0, "Medium": 1, "High": 2}
df["ExerciseLevel"] = df["ExerciseLevel"].map(exercise_map)

X = df[["Age", "BMI", "GlucoseLevel", "BloodPressure", 
        "FamilyHistory", "ExerciseLevel"]]
y = df["Outcome"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

dt = DecisionTreeClassifier(max_depth=5, random_state=42)
rf = RandomForestClassifier(
    n_estimators=200, max_depth=6, random_state=42
)
xgb = XGBClassifier(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=4,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    eval_metric="logloss"
)

dt.fit(X_train_scaled, y_train)
rf.fit(X_train_scaled, y_train)
xgb.fit(X_train_scaled, y_train)

def eval_model(name, model, X_tr, X_te, y_tr, y_te):
    y_tr_pred = model.predict(X_tr)
    y_te_pred = model.predict(X_te)
    y_tr_prob = model.predict_proba(X_tr)[:, 1]
    y_te_prob = model.predict_proba(X_te)[:, 1]

    acc_tr = accuracy_score(y_tr, y_tr_pred)
    acc_te = accuracy_score(y_te, y_te_pred)
    auc_tr = roc_auc_score(y_tr, y_tr_prob)
    auc_te = roc_auc_score(y_te, y_te_prob)

    print(f"{name} - Train ACC: {acc_tr:.3f}, Test ACC: {acc_te:.3f}")
    print(f"{name} - Train AUC: {auc_tr:.3f}, Test AUC: {auc_te:.3f}\n")
    return {
        "name": name,
        "acc_train": acc_tr,
        "acc_test": acc_te,
        "auc_train": auc_tr,
        "auc_test": auc_te,
        "y_test_prob": y_te_prob
    }

os.makedirs("models", exist_ok=True)
os.makedirs("plots", exist_ok=True)

res_dt = eval_model("Decision Tree", dt, X_train_scaled, X_test_scaled, y_train, y_test)
res_rf = eval_model("Random Forest", rf, X_train_scaled, X_test_scaled, y_train, y_test)
res_xgb = eval_model("XGBoost", xgb, X_train_scaled, X_test_scaled, y_train, y_test)

cm = confusion_matrix(y_test, (res_xgb["y_test_prob"] > 0.5).astype(int))

plt.figure()
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("XGBoost Confusion Matrix")
plt.tight_layout()
plt.savefig("plots/confusion_matrix_xgb.png")
plt.close()

fpr_xgb, tpr_xgb, _ = roc_curve(y_test, res_xgb["y_test_prob"])
fpr_rf, tpr_rf, _ = roc_curve(y_test, res_rf["y_test_prob"])
fpr_dt, tpr_dt, _ = roc_curve(y_test, res_dt["y_test_prob"])

fig_roc = go.Figure()
fig_roc.add_trace(go.Scatter(x=fpr_xgb, y=tpr_xgb, mode="lines", name="XGBoost"))
fig_roc.add_trace(go.Scatter(x=fpr_rf, y=tpr_rf, mode="lines", name="Random Forest"))
fig_roc.add_trace(go.Scatter(x=fpr_dt, y=tpr_dt, mode="lines", name="Decision Tree"))
fig_roc.add_trace(go.Scatter(x=[0,1], y=[0,1], mode="lines", name="Random", line=dict(dash="dash")))

fig_roc.update_layout(
    title="ROC Curve",
    xaxis_title="False Positive Rate",
    yaxis_title="True Positive Rate"
)

with open("plots/roc_curve.json", "w") as f:
    f.write(fig_roc.to_json())

importances = xgb.feature_importances_
feat_imp = pd.DataFrame({"feature": X.columns, "importance": importances}).sort_values(
    "importance", ascending=False
)
feat_imp.to_csv("plots/feature_importance.csv", index=False)

plt.figure()
sns.barplot(x="importance", y="feature", data=feat_imp)
plt.title("XGBoost Feature Importance")
plt.tight_layout()
plt.savefig("plots/feature_importance_xgb.png")
plt.close()

explainer = shap.TreeExplainer(xgb)
shap_values = explainer.shap_values(X_train_scaled)

shap.summary_plot(shap_values, X_train, show=False)
plt.tight_layout()
plt.savefig("plots/shap_summary.png", bbox_inches="tight")
plt.close()

model_comp = pd.DataFrame([
    {"model": res_dt["name"], "auc_test": res_dt["auc_test"]},
    {"model": res_rf["name"], "auc_test": res_rf["auc_test"]},
    {"model": res_xgb["name"], "auc_test": res_xgb["auc_test"]},
])
model_comp.to_csv("plots/model_comparison.csv", index=False)

plt.figure()
sns.barplot(x="model", y="auc_test", data=model_comp)
plt.ylim(0, 1)
plt.title("Model Comparison (Test AUC)")
plt.tight_layout()
plt.savefig("plots/model_comparison_auc.png")
plt.close()

risk_counts = y.value_counts()
fig_pie = go.Figure(data=[go.Pie(
    labels=["Sağlam (0)", "Xəstə (1)"],
    values=[risk_counts.get(0, 0), risk_counts.get(1, 0)]
)])
fig_pie.update_layout(title="Population Risk Distribution")
with open("plots/population_risk_pie.json", "w") as f:
    f.write(fig_pie.to_json())

plt.figure(figsize=(8,6))
sns.heatmap(df.corr(), annot=True, cmap="coolwarm")
plt.tight_layout()
plt.title("Correlation Heatmap")
plt.savefig("plots/correlation_heatmap.png")
plt.close()

joblib.dump(scaler, "models/scaler.pkl")
joblib.dump(dt, "models/dt_model.pkl")
joblib.dump(rf, "models/rf_model.pkl")
joblib.dump(xgb, "models/xgb_model.pkl")
joblib.dump(explainer, "models/xgb_shap_explainer.pkl")
