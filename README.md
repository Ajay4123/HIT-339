#Here is all the code that has been used in research projrct for eng 303 by Ajay Adhikari S361935
# Environment Setup and Library Imports
# - Installs and imports all required Python libraries (NumPy, Pandas, scikit-learn, imbalanced-learn, Matplotlib)
# - Configures warnings and output directory for model exports
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix, roc_auc_score
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.svm import SVC
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import RandomOverSampler
import os, glob, warnings; warnings.filterwarnings("ignore")
EXPORT_DIR = "/content/power_quality_outputs"; os.makedirs(EXPORT_DIR, exist_ok=True)


# Data Upload and Path Configuration in Google Colab
# - Opens a file-picker to upload the Power Quality dataset (.csv)
# - Automatically captures the uploaded filename and constructs its path
# - Confirms successful upload by printing the dataset path

from google.colab import files
uploaded = files.upload()  
DATA_PATH = "/content/" + next(iter(uploaded))
print("✅ Using file:", DATA_PATH)


# Dataset Loading and Preliminary Inspection
# - Reads the uploaded Power Quality dataset into a Pandas DataFrame
# - Displays dataset shape and the first 10 records
# - Automatically identifies the label (target) column (e.g., 'Label', 'Fault', 'Class')
# - Detects phase column if present (e.g., 'Phase' or 'phase')
# - Checks for missing values and prints class distribution

df = pd.read_csv(DATA_PATH)
print(df.shape); display(df.head(10))

# infer label column (common names: Label, fault, class, target)
for cand in ["label","Label","fault","Fault","class","Class","target","Target"]:
    if cand in df.columns: label_col = cand; break
else:
    # fallback guess if needed — edit if wrong
    label_col = [c for c in df.columns if df[c].dtype=="object" or df[c].nunique()<=10][0]
print("Label:", label_col)

phase_col = "Phase" if "Phase" in df.columns else ("phase" if "phase" in df.columns else None)
print("Phase:", phase_col)

print("Nulls:\n", df.isna().sum())
print("Class distribution:\n", df[label_col].value_counts())



numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
categorical_cols = [c for c in X.columns if c not in numeric_cols]

numeric_pre = Pipeline([
    ("imp", SimpleImputer(strategy="median")),
    ("sc",  StandardScaler())
])

categorical_pre = Pipeline([
    ("imp", SimpleImputer(strategy="most_frequent")),
    ("oh",  OneHotEncoder(handle_unknown="ignore"))
])

pre = ColumnTransformer([
    ("num", numeric_pre, numeric_cols),
    ("cat", categorical_pre, categorical_cols)
])


# Train-Test Split, Random Forest Model Training, and Initial Evaluation
# - Splits dataset into training (80%) and testing (20%) sets with class stratification
# - Builds a full ML pipeline: preprocessing + Random Forest classifier
# - Trains the model on X_train and evaluates performance on X_test using macro F1-score

X_train, X_test, y_train, y_test = train_test_split(
    X, y, stratify=y, test_size=0.2, random_state=42
)

rf = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1)
pipe = Pipeline([("pre", pre), ("clf", rf)])
pipe.fit(X_train, y_train)

print("Test macro-F1:",
      f1_score(y_test, pipe.predict(X_test), average="macro"))



 Dataset Integrity Check and Pipeline Feature Verification
# - Confirms whether columns like 'Fault_Type' or 'ID' are present in X
# - Prints the final list of features used by the fitted preprocessing pipeline
# - Ensures that only relevant predictors were included during model training

print("X has Fault_Type?", "Fault_Type" in X.columns)
print("X has ID?", "ID" in X.columns)
print("Pipeline fitted on:", pipe.named_steps["pre"].transformers_[0][2] + pipe.named_steps["pre"].transformers_[1][2])




# Data Type and Category Inspection
# - Displays the data types (numeric, object, etc.) of all dataset columns
# - Prints the unique values in the 'Phase' column (e.g., A, B, C)
# - Confirms correct data encoding and consistency before preprocessing

print(df.dtypes)
print(df["Phase"].unique())



# Feature Importance (Random Forest): Expand, Group One-Hot, Plot, and Export
# - Derives transformed feature names from the preprocessing pipeline
# - Aligns names with RF importances and validates lengths
# - Groups one-hot encoded categories back to base feature names
# - Plots grouped importances and saves CSVs/figure to EXPORT_DIR

# ---------- MODEL-BASED (RF) FEATURE IMPORTANCE: RAW + GROUPED ----------
import numpy as np, pandas as pd, matplotlib.pyplot as plt, os

EXPORT_DIR = "/content/power_quality_outputs"; os.makedirs(EXPORT_DIR, exist_ok=True)

pre = pipe.named_steps["pre"]
rf_model = pipe.named_steps["clf"]

# Expanded names that the RF actually saw (numeric + one-hot)
try:
    feat_names_expanded = pre.get_feature_names_out()
except AttributeError:
    feat_names_expanded = []
    for name, trans, cols in pre.transformers_:
        if name == "num":
            feat_names_expanded += list(cols)
        elif name == "cat":
            feat_names_expanded += list(trans.named_steps["oh"].get_feature_names_out(cols))

# Sanity: lengths must match
print("Expanded names:", len(feat_names_expanded), "| RF importances:", len(rf_model.feature_importances_))
assert len(feat_names_expanded) == len(rf_model.feature_importances_), "Length mismatch: names vs RF importances"

# RAW (one row per transformed column)
imp_rf_raw = (pd.DataFrame({
    "feature": feat_names_expanded,
    "model_based_importance": rf_model.feature_importances_
})
.sort_values("model_based_importance", ascending=False)
.reset_index(drop=True))

# Group one-hot cols back to base names
num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
cat_cols = [c for c in X.columns if c not in num_cols]

def base_name_from_onehot(feat: str) -> str:
    # drop 'num__' / 'cat__' prefixes added by ColumnTransformer
    if "__" in feat: feat = feat.split("__", 1)[1]
    for c in cat_cols:
        if feat.startswith(c + "_"):
            return c
    return feat

imp_rf_grouped = (imp_rf_raw
    .assign(base=lambda d: d["feature"].map(base_name_from_onehot))
    .groupby("base", as_index=False)["model_based_importance"].sum()
    .sort_values("model_based_importance", ascending=False)
    .reset_index(drop=True))

print("\n=== MODEL-BASED FEATURE IMPORTANCE (Grouped) ===")
print(imp_rf_grouped.head(12).to_string(index=False))

# Plot grouped
plt.figure(figsize=(9,6))
plt.barh(imp_rf_grouped["base"][::-1], imp_rf_grouped["model_based_importance"][::-1])
plt.title("Random Forest Feature Importance (Grouped)")
plt.xlabel("Gini-based importance")
plt.tight_layout()
plt.savefig(f"{EXPORT_DIR}/rf_feature_importance_grouped.png", dpi=160, bbox_inches="tight")
plt.show()

# Save
imp_rf_raw.to_csv(f"{EXPORT_DIR}/rf_feature_importance_raw.csv", index=False)
imp_rf_grouped.to_csv(f"{EXPORT_DIR}/rf_feature_importance_grouped.csv", index=False)
print("Saved:", f"{EXPORT_DIR}/rf_feature_importance_raw.csv",
      "and", f"{EXPORT_DIR}/rf_feature_importance_grouped.csv")



# Exploratory Analysis of Phase Distribution and Correlation
# - Displays all unique phase values (e.g., A, B, C)
# - Prints phase-wise sample counts to check data balance
# - Computes Pearson correlation of numerical features with 'Duration_ms'
# - Identifies which features are most associated with event duration

print("Unique Phases:", df["Phase"].unique())
print("\nPhase counts:")
print(df["Phase"].value_counts())

print("\nCorrelation with Duration_ms:")
print(df.corr(numeric_only=True)["Duration_ms"].sort_values(ascending=False))




# Feature/Target Setup, Preprocessing, Stratified Split, and Class Balancing
# - Defines X (features) and y (labels) with proper dtypes
# - Separates numeric vs categorical columns
# - Builds preprocessing (median impute + scale for numeric; mode impute for categorical)
# - Stratified 80/20 train–test split
# - Prepares RandomOverSampler to balance classes on the training set

from sklearn.model_selection import train_test_split
X = df.drop(columns=[label_col])
y = df[label_col].astype(str)
numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
categorical_cols = [c for c in X.columns if c not in numeric_cols]

numeric_pre = Pipeline([("imp", SimpleImputer(strategy="median")),
                        ("sc", StandardScaler())])
categorical_pre = Pipeline([("imp", SimpleImputer(strategy="most_frequent"))])

pre = ColumnTransformer([("num", numeric_pre, numeric_cols),
                         ("cat", categorical_pre, categorical_cols)],
                        remainder="drop")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, stratify=y, test_size=0.2, random_state=42
)

ros = RandomOverSampler(random_state=42)   # balances classes on training folds






from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
X = df.drop(columns=[label_col])
y = df[label_col].astype(str)
numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
categorical_cols = [c for c in X.columns if c not in numeric_cols]

numeric_pre = Pipeline([("imp", SimpleImputer(strategy="median")),
                        ("sc", StandardScaler())])
categorical_pre = Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                            ("ohe", OneHotEncoder(handle_unknown="ignore"))]) # Add OneHotEncoder

pre = ColumnTransformer([("num", numeric_pre, numeric_cols),
                         ("cat", categorical_pre, categorical_cols)],
                        remainder="drop")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, stratify=y, test_size=0.2, random_state=42
)

ros = RandomOverSampler(random_state=42)   # balances classes on training folds



# Model Training, Cross-Validation, and Performance Comparison
# - Defines three models: Random Forest, SVM (RBF kernel), and Histogram Gradient Boosting
# - Builds full Imbalanced-Learn pipelines: preprocessing + oversampling + classifier
# - Performs 5-fold stratified cross-validation (macro F1-score)
# - Prints mean ± std F1-scores for each model and identifies the best performer

models = {
  "RandomForest": RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=42),
  "SVC_RBF": SVC(kernel="rbf", C=5.0, gamma="scale", probability=True,
                 class_weight="balanced", random_state=42),
  "HistGradientBoosting": HistGradientBoostingClassifier(random_state=42)
}
pipelines = {name: ImbPipeline([("pre", pre), ("ros", ros), ("clf", clf)])
             for name, clf in models.items()}

from sklearn.model_selection import StratifiedKFold, cross_val_score
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = {}
for name, pipe in pipelines.items():
    s = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="f1_macro", n_jobs=-1)
    scores[name] = (s.mean(), s.std())
    print(f"{name}: F1_macro = {s.mean():.4f} ± {s.std():.4f}")

best_name = max(scores, key=lambda k: scores[k][0])
best_pipe = pipelines[best_name]
print("Best:", best_name, scores[best_name])




 Final Model Training, Evaluation, and Confusion Matrix Visualization
# - Fits the best-performing pipeline on full training data
# - Evaluates model on test set using Accuracy and Macro-F1 metrics
# - Prints classification report (per-class Precision, Recall, F1)
# - Saves evaluation summary to 'classification_report.txt'
# - Plots and exports confusion matrix for visual assessment of prediction accuracy

best_pipe.fit(X_train, y_train)
y_pred  = best_pipe.predict(X_test)

acc = accuracy_score(y_test, y_pred)
f1m = f1_score(y_test, y_pred, average="macro")
print(f"Accuracy: {acc:.4f} | Macro-F1: {f1m:.4f}\n")
print("Classification report:\n", classification_report(y_test, y_pred))

# Save report
with open(os.path.join(EXPORT_DIR, "classification_report.txt"), "w") as f:
    f.write(f"Best model: {best_name}\nAccuracy: {acc:.4f}\nMacro-F1: {f1m:.4f}\n\n")
    f.write(classification_report(y_test, y_pred))

# Confusion Matrix plot
import matplotlib.pyplot as plt, numpy as np
labels = sorted(y_test.unique())
cm = confusion_matrix(y_test, y_pred, labels=labels)

plt.figure(figsize=(6,5))
plt.imshow(cm, interpolation="nearest")
plt.title("Confusion Matrix")
plt.xticks(range(len(labels)), labels, rotation=45, ha="right")
plt.yticks(range(len(labels)), labels)
for (i,j), v in np.ndenumerate(cm):
    plt.text(j, i, int(v), ha="center", va="center")
plt.xlabel("Predicted"); plt.ylabel("True"); plt.tight_layout()
plt.savefig(os.path.join(EXPORT_DIR, "confusion_matrix.png"), dpi=160, bbox_inches="tight")
plt.show()





# Permutation Feature Importance on Final Pipeline (Test Set)
# - Rebuilds a scikit-learn Pipeline with fitted preprocessor + classifier
# - Computes permutation importance (macro F1) with 10 repeats
# - Ranks features by mean importance and displays top-10
# - Exports full importance table to 'feature_importance.csv'
# - Falls back gracefully if importance cannot be computed

from sklearn.pipeline import Pipeline as SKLPipeline
try:
    fitted_pre = best_pipe.named_steps["pre"]
    clf = best_pipe.named_steps["clf"]
    pi_pipe = SKLPipeline([("pre", fitted_pre), ("clf", clf)])
    pi_pipe.fit(X_train, y_train)

    result = permutation_importance(pi_pipe, X_test, y_test,
                                    scoring="f1_macro", n_repeats=10,
                                    random_state=42, n_jobs=-1)

    def get_feature_names(ct):
        num = ct.transformers_[0][2]
        cat = ct.transformers_[1][2] if len(ct.transformers_)>1 else []
        return list(num) + list(cat)

    feat_names = get_feature_names(fitted_pre)
    imp = (pd.DataFrame({"feature": feat_names,
                         "importance_mean": result.importances_mean,
                         "importance_std": result.importances_std})
           .sort_values("importance_mean", ascending=False))
    display(imp.head(10))
    imp.to_csv(os.path.join(EXPORT_DIR, "feature_importance.csv"), index=False)
except Exception as e:
    print("Permutation importance skipped:", e)




 Train the best model on the entire training data
best_pipe.fit(X_train, y_train)

# Evaluate the best model on the test data
y_pred = best_pipe.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("F1 Score (macro):", f1_score(y_test, y_pred, average='macro'))
print("Classification Report:\n", classification_report(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
