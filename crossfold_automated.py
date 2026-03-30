import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, roc_curve
from statsmodels.stats.proportion import proportion_confint


# =========================
# Accuracy with Wilson CI
# =========================
def accuracy_with_ci(y_true, y_pred, alpha=0.05):
    correct = (y_true == y_pred).sum()
    n = len(y_true)

    acc = correct / n
    ci_low, ci_high = proportion_confint(
        correct, n, alpha=alpha, method="wilson"
    )
    return acc, ci_low, ci_high


# =========================
# Load dataset
# =========================
def load_all_samples(csv_file):
    df = pd.read_csv(csv_file, low_memory=False)
    df.set_index("Samples", inplace=True)
    df = df.T

    y = df["target"].map({"Early": 0, "Advanced": 1}).values
    X = df.drop(columns=["target"])

    X = X.dropna(axis=1)

    return X, y


# =========================
# Load data
# =========================
data_file = "MSMF_Unnati_Final/Comparative_studies/IPF_stages/Early_Advanced/ML/30_genes/correlation_analysis/LOO/Genes_5_LOO.csv"

X, y = load_all_samples(data_file)

print("Total samples:", X.shape[0])
print("Total genes:", X.shape[1])
print("Class distribution:", dict(zip(*np.unique(y, return_counts=True))))


# =========================
# Stratified 4-Fold CV
# =========================
n_splits = 4
skf = StratifiedKFold(n_splits=n_splits,
                      shuffle=True,
                      random_state=1711)

fold_results = []

# For pooled ROC
all_y_true = []
all_y_prob = []

# =========================
# Cross-validation loop
# =========================
for fold, (train_idx, val_idx) in enumerate(skf.split(X, y), 1):

    print(f"\nFold {fold}")

    X_train = X.iloc[train_idx]
    X_val = X.iloc[val_idx]
    y_train = y[train_idx]
    y_val = y[val_idx]

    # Scaling
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)

    # Model
    clf = RandomForestClassifier(
        n_estimators=100,
        random_state=106,
        n_jobs=-1
    )

    clf.fit(X_train, y_train)

    # Predictions
    y_pred = clf.predict(X_val)
    y_prob = clf.predict_proba(X_val)[:, 1]

    # Store for pooled ROC
    all_y_true.extend(y_val)
    all_y_prob.extend(y_prob)

    # Accuracy + CI
    acc, ci_low, ci_high = accuracy_with_ci(y_val, y_pred)

    # AUC
    auc = roc_auc_score(y_val, y_prob)

    fold_results.append([acc, ci_low, ci_high, auc])

    print(f"Accuracy: {acc:.3f} [95% CI: {ci_low:.3f} – {ci_high:.3f}]")
    print(f"AUC: {auc:.3f}")


# =========================
# Cross-validation summary
# =========================
fold_results = np.array(fold_results)

mean_acc = fold_results[:, 0].mean()
mean_auc = fold_results[:, 3].mean()
std_auc = fold_results[:, 3].std()

print("\n===== Cross-Validation Summary =====")
print(f"Mean Accuracy: {mean_acc:.3f}")
print(f"Mean AUC: {mean_auc:.3f} ± {std_auc:.3f}")


# =========================
# Pooled ROC (Smooth Curve)
# =========================
fpr, tpr, _ = roc_curve(all_y_true, all_y_prob)
pooled_auc = roc_auc_score(all_y_true, all_y_prob)

print(f"Pooled CV AUC: {pooled_auc:.3f}")


# =========================
# Plot ROC (Same Resolution as Your 2nd Script)
# =========================
plt.figure(figsize=(3.15, 3.15), dpi=600)

plt.plot(fpr, tpr,
         label=f"(AUC = {pooled_auc:.2f})",
         linewidth=2.5)

plt.plot([0, 1], [0, 1],
         color='gray',
         linestyle='--',
         linewidth=1.5)

plt.xlabel("FPR", fontsize=10, fontweight='bold')
plt.ylabel("TPR", fontsize=10, fontweight='bold')
plt.xticks(fontsize=8, fontweight='bold')
plt.yticks(fontsize=8, fontweight='bold')
plt.legend(loc="lower right",
           fontsize=8,
           prop={'weight': 'bold'})

plt.savefig("ROC_Curve5_genes.png",
            dpi=600,
            bbox_inches='tight')

plt.show()