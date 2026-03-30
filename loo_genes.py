# import pandas as pd
# import numpy as np
# from sklearn.model_selection import LeaveOneOut
# from sklearn.metrics import roc_auc_score, roc_curve
# from sklearn.preprocessing import StandardScaler, LabelEncoder
# from sklearn.ensemble import RandomForestClassifier

# data = pd.read_csv("significant30genes.csv")
# sample_ids = data.columns[1:]
# data.set_index("Samples", inplace=True)
# data = data.T

# y = data['target'].values
# X_df = data.drop(columns='target')
# le = LabelEncoder()
# y = le.fit_transform(y)

# current_genes = list(X_df.columns)


# def compute_auc(X, y):
#     loo = LeaveOneOut()
#     y_true, y_scores = [], []

#     for train_idx, test_idx in loo.split(X):
#         X_train, X_test = X[train_idx], X[test_idx]
#         y_train, y_test = y[train_idx], y[test_idx]

#         scaler = StandardScaler()
#         X_train = scaler.fit_transform(X_train)
#         X_test = scaler.transform(X_test)

#         clf = RandomForestClassifier(random_state=106)
#         clf.fit(X_train, y_train)
#         y_prob = clf.predict_proba(X_test)[:, 1]

#         y_true.append(y_test[0])
#         y_scores.append(y_prob[0])

#     return roc_auc_score(y_true, y_scores)

# improving = True
# round_num = 1
# while improving:
#     print(f"\nRound {round_num}")
#     improving = False
#     X = X_df[current_genes].values
#     base_auc = compute_auc(X, y)
#     print(f"Current AUC with {len(current_genes)} genes: {base_auc:.4f}")

#     best_auc = base_auc
#     gene_to_remove = None

#     for gene in current_genes:
#         reduced_genes = [g for g in current_genes if g != gene]
#         X_reduced = X_df[reduced_genes].values
#         auc = compute_auc(X_reduced, y)
#         print(f"Removed {gene}, AUC: {auc:.4f}")

#         if auc >= best_auc:
#             best_auc = auc
#             gene_to_remove = gene

#     if gene_to_remove:
#         print(f"\n>>> Removing gene: {gene_to_remove} (AUC improved to {best_auc:.4f})")
#         current_genes.remove(gene_to_remove)
#         improving = True
#         round_num += 1
#     else:
#         print("\nNo further improvement. Final gene set selected.")
