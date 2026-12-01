# %% [markdown]
# # Project 3: Income Category Prediction from Census Data
# **Aim:** To build classification models (Logistic Regression, KNN, Decision Tree, Random Forest, Gradient Boosting, SVM) that predict whether a person's annual income is `>50K` or `<=50K`, using the UCI Adult dataset, Python and scikit-learn.

# %%
# Importing the required libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
                             confusion_matrix, classification_report, roc_curve, precision_recall_curve)
import warnings
warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")
os.makedirs("figures", exist_ok=True)

# %% [markdown]
# ## 1. Load and inspect the dataset
# The dataset has 48,842 records and 14 features. Missing values are written as `?` in the file.

# %%
columns = ["age", "workclass", "fnlwgt", "education", "education-num", "marital-status", "occupation",
           "relationship", "race", "sex", "capital-gain", "capital-loss", "hours-per-week",
           "native-country", "income"]
# Combined (train + test) UCI Adult data; original source: https://archive.ics.uci.edu/dataset/2/adult
url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/adult-all.csv"
df = pd.read_csv(url, header=None, names=columns, na_values="?", skipinitialspace=True)

print(df.shape)
print(df.head())
df.info()

# %% [markdown]
# ## 2. Data quality: missing values, duplicates, class imbalance

# %%
print("Missing values in each column:")
print(df.isnull().sum()[df.isnull().sum() > 0])
print("\nDuplicate rows:", df.duplicated().sum())
print("\nClass counts:")
print(df["income"].value_counts())
print("\nClass percentage:")
print(df["income"].value_counts(normalize=True) * 100)

# Target as 0/1  (1 means income >50K)
df["target"] = (df["income"] == ">50K").astype(int)

# %% [markdown]
# ## 3. Exploratory Data Analysis (graphs)

# %%
# Graph 1: Income class distribution
plt.figure(figsize=(5, 4))
sns.countplot(x="income", data=df)
plt.title("Income class distribution")
plt.savefig("figures/fig01_class_distribution.png", bbox_inches="tight")
plt.show()

# Graph 2: Age distribution
plt.figure(figsize=(7, 4))
sns.histplot(data=df, x="age", hue="income", bins=30, element="step")
plt.title("Age distribution by income class")
plt.savefig("figures/fig02_age_distribution.png", bbox_inches="tight")
plt.show()

# %%
# Graph 3: Education vs income (percentage earning >50K for each education level)
edu_rate = df.groupby("education")["target"].mean().sort_values() * 100
plt.figure(figsize=(7, 5))
edu_rate.plot(kind="barh")
plt.xlabel("% earning >50K")
plt.title("Education vs income category")
plt.savefig("figures/fig03_education_vs_income.png", bbox_inches="tight")
plt.show()

# Graph 4: Hours per week vs income
plt.figure(figsize=(5, 4))
sns.boxplot(x="income", y="hours-per-week", data=df)
plt.title("Hours per week vs income category")
plt.savefig("figures/fig04_hours_vs_income.png", bbox_inches="tight")
plt.show()

# %%
# Graph 5: Occupation vs income
occ_rate = df.fillna({"occupation": "Unknown"}).groupby("occupation")["target"].mean().sort_values() * 100
plt.figure(figsize=(7, 5))
occ_rate.plot(kind="barh")
plt.xlabel("% earning >50K")
plt.title("Occupation vs income category")
plt.savefig("figures/fig05_occupation_vs_income.png", bbox_inches="tight")
plt.show()

# Graph 6: Correlation heatmap of numeric columns
numeric_cols = ["age", "fnlwgt", "education-num", "capital-gain", "capital-loss", "hours-per-week", "target"]
plt.figure(figsize=(7, 5))
sns.heatmap(df[numeric_cols].corr(), annot=True, fmt=".2f", cmap="coolwarm")
plt.title("Correlation heatmap")
plt.savefig("figures/fig06_correlation_heatmap.png", bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 4. Preprocessing
# Two versions are prepared (Experiment A):
# * **Basic:** fill missing values with the most frequent value, one-hot encode all categorical columns, scale numeric columns.
# * **Improved:** fill missing values with the label "Unknown", drop `fnlwgt` (sampling weight) and `education` (same as `education-num`), take log of capital gain/loss, add a few simple new columns, one-hot encode, scale.

# %%
def prepare_basic(data):
    d = data.drop(columns=["income", "target"])
    for col in ["workclass", "occupation", "native-country"]:
        d[col] = d[col].fillna(d[col].mode()[0])          # most frequent value
    d = pd.get_dummies(d)                                  # one-hot encoding
    return d

def prepare_improved(data):
    d = data.drop(columns=["income", "target", "fnlwgt", "education"])
    for col in ["workclass", "occupation", "native-country"]:
        d[col] = d[col].fillna("Unknown")
    # new features
    d["has_gain"] = (d["capital-gain"] > 0).astype(int)
    d["has_loss"] = (d["capital-loss"] > 0).astype(int)
    d["capital-gain"] = np.log1p(d["capital-gain"])
    d["capital-loss"] = np.log1p(d["capital-loss"])
    d["is_married"] = d["marital-status"].isin(["Married-civ-spouse", "Married-AF-spouse"]).astype(int)
    d["is_us"] = (d["native-country"] == "United-States").astype(int)
    d = d.drop(columns=["native-country"])
    d = pd.get_dummies(d)
    return d

X_basic = prepare_basic(df)
X_improved = prepare_improved(df)
y = df["target"]
print("Basic features   :", X_basic.shape[1])
print("Improved features:", X_improved.shape[1])

# One common train/test split (80/20) is used for both versions so that results can be compared
train_idx, test_idx = train_test_split(df.index, test_size=0.2, random_state=42, stratify=y)
y_train, y_test = y[train_idx], y[test_idx]
print("Train size:", len(train_idx), " Test size:", len(test_idx))

def scale_data(X, train_idx, test_idx):
    """Scales only the numeric columns; the scaler learns only from the training data."""
    X_train, X_test = X.loc[train_idx].copy(), X.loc[test_idx].copy()
    num_cols = [c for c in X.columns if X[c].nunique() > 2]    # columns that are not 0/1
    scaler = StandardScaler()
    X_train[num_cols] = scaler.fit_transform(X_train[num_cols])
    X_test[num_cols] = scaler.transform(X_test[num_cols])
    return X_train.astype(float), X_test.astype(float)

Xb_train, Xb_test = scale_data(X_basic, train_idx, test_idx)
Xi_train, Xi_test = scale_data(X_improved, train_idx, test_idx)

# %% [markdown]
# ## 5. Models and an evaluation function

# %%
def get_models():
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "KNN": KNeighborsClassifier(),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42),
        "SVM": SVC(random_state=42),
    }

def get_score(model, X):
    """Probability (or decision value for SVM) of the >50K class, used for ROC-AUC."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)

def evaluate(model, X_train, X_test):
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    score = get_score(model, X_test)
    result = {"Accuracy": accuracy_score(y_test, y_pred),
              "Precision": precision_score(y_test, y_pred),
              "Recall": recall_score(y_test, y_pred),
              "F1": f1_score(y_test, y_pred),
              "ROC-AUC": roc_auc_score(y_test, score)}
    return result, y_pred, score

# %% [markdown]
# ## 6. Experiment A: Basic vs improved preprocessing (default settings)

# %%
rows = []
default_results = {}      # results of default models on improved data (used later)
for name, model in get_models().items():
    res_b, _, _ = evaluate(model, Xb_train, Xb_test)
    res_i, pred_i, score_i = evaluate(get_models()[name], Xi_train, Xi_test)
    default_results[name] = res_i
    rows.append([name, res_b["F1"], res_i["F1"], res_b["ROC-AUC"], res_i["ROC-AUC"]])
    print(name, "done")
tableA = pd.DataFrame(rows, columns=["Model", "F1 basic", "F1 improved", "AUC basic", "AUC improved"]).round(4)
print(tableA)

tableA.plot(x="Model", y=["F1 basic", "F1 improved"], kind="bar", figsize=(8, 4))
plt.ylabel("F1 (>50K class)")
plt.title("Experiment A: basic vs improved preprocessing")
plt.xticks(rotation=25)
plt.savefig("figures/expA_preprocessing.png", bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 7. Experiment B: Logistic Regression vs tree-based models
# Default models on the improved data, compared on the test set and with 3-fold cross-validation on the training set.

# %%
rows = []
for name in ["Logistic Regression", "Decision Tree", "Random Forest", "Gradient Boosting"]:
    cv_f1 = cross_val_score(get_models()[name], Xi_train, y_train, cv=3, scoring="f1")
    rows.append([name, cv_f1.mean(), cv_f1.std(), default_results[name]["F1"], default_results[name]["ROC-AUC"]])
tableB = pd.DataFrame(rows, columns=["Model", "CV F1 mean", "CV F1 std", "Test F1", "Test AUC"]).round(4)
print(tableB)

# %% [markdown]
# ## 8. Experiment C: All features vs selected features
# `SelectKBest` with the ANOVA F-test is used. The value of k is chosen with cross-validation on Logistic Regression.

# %%
total_features = Xi_train.shape[1]
k_values = [10, 20, 30, 40, 50, total_features]
k_scores = []
for k in k_values:
    selector = SelectKBest(f_classif, k=k).fit(Xi_train, y_train)
    X_k = selector.transform(Xi_train)
    f1 = cross_val_score(LogisticRegression(max_iter=1000), X_k, y_train, cv=3, scoring="f1").mean()
    k_scores.append(f1)
    print("k =", k, " CV F1 =", round(f1, 4))

plt.figure(figsize=(6, 4))
plt.plot(k_values, k_scores, marker="o")
plt.xlabel("Number of selected features (k)")
plt.ylabel("CV F1")
plt.title("Feature selection: F1 vs k")
plt.savefig("figures/expC_k_vs_f1.png", bbox_inches="tight")
plt.show()

# %%
best_k = 50                                              # a smaller k with almost the same CV F1
selector = SelectKBest(f_classif, k=best_k).fit(Xi_train, y_train)
selected_columns = Xi_train.columns[selector.get_support()]
print("Features removed:", list(Xi_train.columns[~selector.get_support()]))

Xs_train, Xs_test = Xi_train[selected_columns], Xi_test[selected_columns]
rows = []
for name in get_models():
    res_s, _, _ = evaluate(get_models()[name], Xs_train, Xs_test)
    rows.append([name, default_results[name]["F1"], res_s["F1"], default_results[name]["ROC-AUC"], res_s["ROC-AUC"]])
tableC = pd.DataFrame(rows, columns=["Model", "F1 all features", "F1 selected", "AUC all features", "AUC selected"]).round(4)
print(tableC)

# %% [markdown]
# ## 9. Experiment D: Default vs tuned hyper-parameters
# `GridSearchCV` (3-fold, scoring = F1) is used. For the slow models the search is done on the first 10,000 training rows, and the best settings are then used to train on the full training data.

# %%
param_grids = {
    "Logistic Regression": {"C": [0.1, 1, 10], "class_weight": [None, "balanced"]},
    "KNN": {"n_neighbors": [5, 11, 21, 31], "weights": ["uniform", "distance"]},
    "Decision Tree": {"max_depth": [4, 6, 8, 12], "min_samples_leaf": [1, 10, 30]},
    "Random Forest": {"n_estimators": [100, 200], "max_depth": [8, 12, None], "min_samples_leaf": [1, 5]},
    "Gradient Boosting": {"n_estimators": [100, 200], "learning_rate": [0.05, 0.1], "max_depth": [3, 4]},
    "SVM": {"C": [1, 3], "gamma": ["scale", 0.05]},
}
slow_models = ["KNN", "Random Forest", "Gradient Boosting", "SVM"]

tuned_results, tuned_preds, tuned_scores, best_params, cv_best = {}, {}, {}, {}, {}
for name in get_models():
    if name in slow_models:
        X_search, y_search = Xi_train.iloc[:10000], y_train.iloc[:10000]
    else:
        X_search, y_search = Xi_train, y_train
    grid = GridSearchCV(get_models()[name], param_grids[name], cv=3, scoring="f1")
    grid.fit(X_search, y_search)
    best_params[name] = grid.best_params_
    cv_best[name] = grid.best_score_
    # train again on the full training data with the best settings
    tuned_model = get_models()[name].set_params(**grid.best_params_)
    res, pred, score = evaluate(tuned_model, Xi_train, Xi_test)
    tuned_results[name], tuned_preds[name], tuned_scores[name] = res, pred, score
    print(name, grid.best_params_, " test F1 =", round(res["F1"], 4))

tableD = pd.DataFrame([[n, default_results[n]["F1"], tuned_results[n]["F1"], default_results[n]["ROC-AUC"],
                        tuned_results[n]["ROC-AUC"], cv_best[n]] for n in get_models()],
                      columns=["Model", "F1 default", "F1 tuned", "AUC default", "AUC tuned", "CV F1 (search)"]).round(4)
print(tableD)

# %% [markdown]
# ## 10. Final evaluation of the tuned models

# %%
final_table = pd.DataFrame(tuned_results).T.round(4)
print(final_table)
best_name = max(cv_best, key=cv_best.get)          # best model chosen on cross-validation score
print("\nBest model (highest CV F1):", best_name)

# Model F1 comparison graph (default vs tuned)
tableD.plot(x="Model", y=["F1 default", "F1 tuned"], kind="bar", figsize=(8, 4))
plt.ylabel("F1 (>50K class)")
plt.title("Model F1 comparison: default vs tuned")
plt.xticks(rotation=25)
plt.savefig("figures/fig11_model_f1_comparison.png", bbox_inches="tight")
plt.show()

# %%
# Confusion matrices of all tuned models
fig, axes = plt.subplots(2, 3, figsize=(13, 7))
for ax, name in zip(axes.ravel(), get_models()):
    cm = confusion_matrix(y_test, tuned_preds[name])
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                xticklabels=["<=50K", ">50K"], yticklabels=["<=50K", ">50K"])
    ax.set_title(name)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
plt.tight_layout()
plt.savefig("figures/fig07_confusion_matrices.png", bbox_inches="tight")
plt.show()

# %%
# ROC curves and Precision-Recall curves
plt.figure(figsize=(6, 5))
for name in get_models():
    fpr, tpr, _ = roc_curve(y_test, tuned_scores[name])
    plt.plot(fpr, tpr, label=f"{name} (AUC={tuned_results[name]['ROC-AUC']:.3f})")
plt.plot([0, 1], [0, 1], "k--")
plt.xlabel("False positive rate")
plt.ylabel("True positive rate")
plt.title("ROC curves")
plt.legend()
plt.savefig("figures/fig08_roc_curves.png", bbox_inches="tight")
plt.show()

plt.figure(figsize=(6, 5))
for name in get_models():
    p, r, _ = precision_recall_curve(y_test, tuned_scores[name])
    plt.plot(r, p, label=name)
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall curves")
plt.legend()
plt.savefig("figures/fig09_precision_recall_curves.png", bbox_inches="tight")
plt.show()

# %%
# Class-wise performance of the best model
print("Class-wise report of", best_name)
print(classification_report(y_test, tuned_preds[best_name], target_names=["<=50K", ">50K"]))

# %% [markdown]
# ## 11. Experiment E: Subgroup analysis
# The predictions of the best model are checked separately for each subgroup. This only describes how the model performs on each group; it does **not** say that any group is more or less likely to earn a given income.

# %%
test_data = df.loc[test_idx].copy()
test_data["pred"] = tuned_preds[best_name]
test_data["age_group"] = pd.cut(test_data["age"], [0, 24, 34, 44, 54, 64, 100],
                                labels=["<=24", "25-34", "35-44", "45-54", "55-64", "65+"])
test_data["education_group"] = pd.cut(test_data["education-num"], [0, 8, 9, 12, 13, 16],
                                      labels=["Below HS", "HS graduate", "Some college", "Bachelors", "Postgraduate"])

def subgroup_report(column):
    rows = []
    for group, d in test_data.groupby(column, observed=True):
        tn, fp, fn, tp = confusion_matrix(d["target"], d["pred"], labels=[0, 1]).ravel()
        rows.append([group, len(d), d["target"].mean() * 100, d["pred"].mean() * 100,
                     (fp + fn) / len(d), fp / max(fp + tn, 1), fn / max(fn + tp, 1),
                     f1_score(d["target"], d["pred"], zero_division=0)])
    return pd.DataFrame(rows, columns=[column, "n", "Actual >50K %", "Predicted >50K %",
                                       "Error rate", "FPR", "FNR", "F1"]).round(3)

for col in ["sex", "race", "age_group", "education_group"]:
    print(subgroup_report(col))
    print()
print("Note: groups with very few records (for example some race categories) give unreliable numbers.")

# %%
# Graph: subgroup performance comparison
fig, axes = plt.subplots(2, 2, figsize=(13, 8))
for ax, col in zip(axes.ravel(), ["sex", "race", "age_group", "education_group"]):
    rep = subgroup_report(col).set_index(col)
    rep[["Error rate", "FPR", "FNR", "F1"]].plot(kind="bar", ax=ax)
    ax.set_title("By " + col)
    ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=30)
plt.tight_layout()
plt.savefig("figures/fig12_subgroup_performance.png", bbox_inches="tight")
plt.show()

# %% [markdown]
# ### Does removing sex and race from the data change the results?

# %%
drop_cols = [c for c in Xi_train.columns if c.startswith("sex_") or c.startswith("race_")]
model_ns = get_models()[best_name].set_params(**best_params[best_name])
res_ns, pred_ns, _ = evaluate(model_ns, Xi_train.drop(columns=drop_cols), Xi_test.drop(columns=drop_cols))
print("With sex and race   : F1 =", round(tuned_results[best_name]["F1"], 4), " Accuracy =", round(tuned_results[best_name]["Accuracy"], 4))
print("Without sex and race: F1 =", round(res_ns["F1"], 4), " Accuracy =", round(res_ns["Accuracy"], 4))
test_data["pred_ns"] = pred_ns
for sex, d in test_data.groupby("sex"):
    tn, fp, fn, tp = confusion_matrix(d["target"], d["pred_ns"]).ravel()
    print(sex, "FNR without sex/race =", round(fn / (fn + tp), 3), " FPR =", round(fp / (fp + tn), 3))

# %% [markdown]
# ## 12. Interpreting the important predictors

# %%
best_model = get_models()[best_name].set_params(**best_params[best_name]).fit(Xi_train, y_train)
fi = pd.Series(best_model.feature_importances_, index=Xi_train.columns).sort_values().tail(15)
plt.figure(figsize=(7, 5))
fi.plot(kind="barh")
plt.title(f"Feature importance ({best_name})")
plt.savefig("figures/fig10_feature_importance.png", bbox_inches="tight")
plt.show()
print(fi.sort_values(ascending=False).round(4))

# Logistic Regression coefficients (direction of effect)
lr = LogisticRegression(max_iter=1000).fit(Xi_train, y_train)
coef = pd.Series(lr.coef_[0], index=Xi_train.columns).sort_values()
print("\nLargest negative coefficients:\n", coef.head(8).round(3))
print("\nLargest positive coefficients:\n", coef.tail(8).round(3))

# %% [markdown]
# ## 13. Limitations and responsible use
# * The data is from the 1994 US Census, so it should not be used to make predictions about people today.
# * The model must not be used for real decisions about individuals (loans, jobs etc.).
# * Removing sex and race does not fully remove their effect because other columns (marital status, relationship, occupation) carry similar information.
# * Subgroup results are descriptive, and groups with few records give unreliable estimates.
