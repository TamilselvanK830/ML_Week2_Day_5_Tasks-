import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import (
    train_test_split,
    cross_validate,
    StratifiedKFold,
    RandomizedSearchCV
)

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, f1_score, roc_curve, recall_score

from xgboost import XGBClassifier
from scipy.stats import randint

df = pd.read_csv("Telco-Customer-Churn.csv")

print("Dataset Shape:", df.shape)


df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"], errors="coerce"
)

df["tenure_group"] = pd.cut(
    df["tenure"],
    bins=[-1, 12, 24, 48, 72],
    labels=["New", "Medium", "Long", "Very Long"]
)

df["spend_per_month"] = (
    df["TotalCharges"] /
    df["tenure"].replace(0, np.nan)
)

services = [
    "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport",
    "StreamingTV", "StreamingMovies",
    "MultipleLines"
]

df["service_count"] = (df[services] == "Yes").sum(axis=1)

df["is_senior"] = df["SeniorCitizen"]

train_df, test_df = train_test_split(
    df,
    test_size=0.20,
    random_state=42,
    stratify=df["Churn"]
)

X_train = train_df.drop(columns=["Churn", "customerID"])
y_train = train_df["Churn"].map({"No": 0, "Yes": 1})

X_test = test_df.drop(columns=["Churn", "customerID"])
y_test = test_df["Churn"].map({"No": 0, "Yes": 1})

print("\nTraining Shape:", X_train.shape)
print("Testing Shape:", X_test.shape)


numeric = X_train.select_dtypes(include="number").columns
categorical = X_train.select_dtypes(
    include=["object", "category"]
).columns

preprocessor = ColumnTransformer([
    ("num", Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]), numeric),

    ("cat", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]), categorical)
])

class_ratio = (
    (y_train == 0).sum() /
    (y_train == 1).sum()
)

models = {
    "Logistic Regression": Pipeline([
        ("preprocessor", preprocessor),
        ("model", LogisticRegression(
            max_iter=2000,
            class_weight="balanced"
        ))
    ]),

    "Random Forest": Pipeline([
        ("preprocessor", preprocessor),
        ("model", RandomForestClassifier(
            n_estimators=100,
            class_weight="balanced",
            random_state=42
        ))
    ]),

    "XGBoost": Pipeline([
        ("preprocessor", preprocessor),
        ("model", XGBClassifier(
            n_estimators=100,
            max_depth=4,
            learning_rate=0.05,
            scale_pos_weight=class_ratio,
            eval_metric="logloss",
            random_state=42
        ))
    ])
}


cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

results = []

for name, model in models.items():

    scores = cross_validate(
        model,
        X_train,
        y_train,
        cv=cv,
        scoring=["roc_auc", "f1"],
        n_jobs=-1
    )

    results.append({
        "Model": name,
        "CV ROC-AUC": scores["test_roc_auc"].mean(),
        "CV F1": scores["test_f1"].mean()
    })

baseline = pd.DataFrame(results)

print(baseline.round(4).to_string(index=False))


best_two = baseline.nlargest(2, "CV ROC-AUC")["Model"].tolist()

tuned_models = {}

for name in best_two:

    search = RandomizedSearchCV(
        models[name],
        {
            "model__n_estimators": randint(100, 300)
        } if name != "Logistic Regression" else {
            "model__C": [0.01, 0.1, 1, 10]
        },
        n_iter=5,
        scoring="roc_auc",
        cv=cv,
        random_state=42,
        n_jobs=-1
    )

    search.fit(X_train, y_train)

    tuned_models[name] = search.best_estimator_

    print("\nModel:", name)
    print("Best ROC-AUC:", round(search.best_score_, 4))



final_models = {}

for name, model in models.items():

    if name in tuned_models:
        final_models[name] = tuned_models[name]
    else:
        model.fit(X_train, y_train)
        final_models[name] = model

comparison = []
probabilities = {}

for name, model in final_models.items():

    pred_prob = model.predict_proba(X_test)[:, 1]
    pred = (pred_prob >= 0.5).astype(int)

    probabilities[name] = pred_prob

    comparison.append({
        "Model": name,
        "ROC-AUC": roc_auc_score(y_test, pred_prob),
        "F1": f1_score(y_test, pred)
    })

comparison_df = pd.DataFrame(comparison)

print(comparison_df.round(4).to_string(index=False))

plt.figure(figsize=(8, 5))

for name, pred_prob in probabilities.items():

    fpr, tpr, thresholds = roc_curve(y_test, pred_prob)

    auc = roc_auc_score(y_test, pred_prob)

    plt.plot(fpr, tpr, label=f"{name} AUC={auc:.3f}")

plt.plot([0, 1], [0, 1], "--")

plt.title("ROC Curve Comparison")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()
plt.tight_layout()
plt.savefig("roc_curve.png")
plt.show()

best_name = max(
    tuned_models,
    key=lambda name: next(
        item["Best CV ROC-AUC"]
        for item in [
            {"Best CV ROC-AUC": 0}
        ]
    )
) if False else best_two[0]

best_model = tuned_models[best_name]

from sklearn.model_selection import cross_val_predict
from sklearn.metrics import precision_recall_curve

oof_prob = cross_val_predict(
    best_model,
    X_train,
    y_train,
    cv=cv,
    method="predict_proba",
    n_jobs=-1
)[:, 1]

precision, recall, thresholds = precision_recall_curve(
    y_train, oof_prob
)

valid = thresholds[recall[:-1] >= 0.75]

threshold = valid.max() if len(valid) else 0.5

test_prob = best_model.predict_proba(X_test)[:, 1]
test_pred = (test_prob >= threshold).astype(int)

print("\n===== BUSINESS THRESHOLD =====")
print("Selected Model:", best_name)
print("Threshold:", round(threshold, 4))
print("Test Recall:", round(recall_score(y_test, test_pred), 4))


feature_names = best_model.named_steps[
    "preprocessor"
].get_feature_names_out()

importance = best_model.named_steps["model"].feature_importances_

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importance
})

importance_df = importance_df.sort_values(
    "Importance", ascending=False
)

print("\n===== TOP 5 IMPORTANT FEATURES =====")
print(importance_df.head(5).to_string(index=False))

top_features = importance_df.head(10).sort_values(
    "Importance"
)

plt.figure(figsize=(9, 5))
plt.barh(top_features["Feature"], top_features["Importance"])
plt.title("Top 10 Feature Importances")
plt.xlabel("Importance")
plt.tight_layout()
plt.savefig("feature_importance.png")
plt.show()

comparison_df.to_csv("model_comparison.csv", index=False)
importance_df.to_csv("feature_importance.csv", index=False)
baseline.to_csv("baseline_results.csv", index=False)

print("1. XGBoost, Logistic Regression and Random Forest models were trained and compared using ROC-AUC and F1 scores.")
print("2. RandomizedSearchCV was used to tune the best two models and improve model performance.")
print("3. A business threshold was selected to identify at least 75% of potential churners, and feature importance was visualized.")
