import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.utils import resample

file_path = "D:/ECE5464/HW3/K8-100rows.xlsx"
df = pd.read_excel(file_path, header=None, na_values="?")

X = df.iloc[:, :-1]
y = df.iloc[:, -1]

X = SimpleImputer(strategy="mean").fit_transform(X)
y = LabelEncoder().fit_transform(y)
X = StandardScaler().fit_transform(X)

def balance_dataset(X, y):
    class_0 = X[y == 0]
    class_1 = X[y == 1]

    if len(class_0) < len(class_1):
        minority_X, majority_X = class_0, class_1
        minority_label, majority_label = 0, 1
    else:
        minority_X, majority_X = class_1, class_0
        minority_label, majority_label = 1, 0

    majority_down = resample(
        majority_X,
        replace=False,
        n_samples=len(minority_X),
        random_state=42
    )

    X_bal = np.vstack([minority_X, majority_down])
    y_bal = np.array([minority_label]*len(minority_X) + [majority_label]*len(minority_X))

    return X_bal, y_bal

neighbors = [1, 3, 5, 9, 11, 15, 21]
weights = ['uniform', 'distance']
balance_types = ['original', 'balanced']
results = []

print("\nSTEP 5: Training and testing KNC models...\n")

for balance_type in balance_types:
    if balance_type == 'balanced':
        X_used, y_used = balance_dataset(X, y)
    else:
        X_used, y_used = X, y

    X_train, X_test, y_train, y_test = train_test_split(
        X_used, y_used, test_size=0.3, stratify=y_used, random_state=42
    )

    for weight in weights:
        for k in neighbors:
            if k > len(X_train): continue

            model = KNeighborsClassifier(n_neighbors=k, weights=weight)
            model.fit(X_train, y_train)

            train_acc = model.score(X_train, y_train)
            test_acc = model.score(X_test, y_test)
            gap = abs(train_acc - test_acc)

            print(f"[Model] N={k}, Balance={balance_type}, Weight={weight}")
            print(f"  ➤ Train Accuracy: {train_acc:.4f}")
            print(f"  ➤ Test Accuracy : {test_acc:.4f}")
            print(f"  ➤ Gap           : {gap:.4f}")
            print("-" * 50)

            results.append({
                'n_neighbors': k,
                'balance': balance_type,
                'weight': weight,
                'train_accuracy': round(train_acc, 4),
                'test_accuracy': round(test_acc, 4),
                'gap': round(gap, 4)
            })

results_df = pd.DataFrame(results)
results_df = results_df.sort_values(by='test_accuracy', ascending=False)

print("\nSTEP 6: Summary Table of All Model Results")
print(results_df.to_string(index=False))

output_dir = "D:/ECE5464/HW3/"
results_df.to_csv(os.path.join(output_dir, "KNC_Results.csv"), index=False)
results_df.to_excel(os.path.join(output_dir, "KNC_Results.xlsx"), index=False)

print(f"\nSaved results to:")
print(f"→ {output_dir}KNC_Results.csv")
print(f"→ {output_dir}KNC_Results.xlsx")

best_model = results_df.loc[results_df['test_accuracy'].idxmax()]
most_overfit = results_df.loc[results_df['gap'].idxmax()]
most_consistent = results_df.loc[results_df['gap'].idxmin()]

print("\nSTEP 7: Model Analysis\n")

print("Best Test Accuracy:")
print(best_model.to_string())
print("-" * 50)

print("Most Overfit Model (largest gap):")
print(most_overfit.to_string())
print("-" * 50)

print("Most Consistent Model (smallest gap):")
print(most_consistent.to_string())
