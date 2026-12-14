import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, roc_auc_score, precision_score,
    recall_score, confusion_matrix
)
import warnings
warnings.filterwarnings("ignore")

print("Loading dataset...")
data = pd.read_excel("VWXYZ.xlsx")

X = data[['V', 'W', 'X', 'Y', 'Z']]
y = data['Binary']

def evaluate_and_print(name, y_true, y_pred, y_prob, cm, iterations):
    acc = accuracy_score(y_true, y_pred)
    auc = roc_auc_score(y_true, y_prob)
    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    TN, FP, FN, TP = cm.ravel()
    TPR = TP / (TP + FN)
    FNR = FN / (TP + FN)
    FPR = FP / (FP + TN)
    TNR = TN / (TN + FP)

    print(f"\n--- {name} ---")
    print(f"Classification test set: [{iterations[0]}] iterations, accuracy = {acc:.4f}, AUC = {auc:.4f}")
    print(f"Precision = {precision:.6f},  Recall = {recall:.6f}")
    print(f"[[{TN:5d} {FP:5d}]\n [{FN:5d} {TP:5d}]]")
    print(f"    TPR = {TPR:.4f}, FNR = {FNR:.4f}, FPR = {FPR:.4f}, TNR = {TNR:.4f}")

def run_scenario(name, add_poly=False, add_log=False):
    X_transformed = X.copy()

    if add_log:
        X_log = np.log1p(X_transformed)
        X_log.columns = [f"log_{col}" for col in X.columns]
        X_transformed = pd.concat([X_transformed, X_log], axis=1)

    if add_poly:
        poly = PolynomialFeatures(degree=2, include_bias=False)
        X_poly = poly.fit_transform(X_transformed)
        X_transformed = pd.DataFrame(X_poly)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_transformed)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.3, random_state=42
    )

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    cm = confusion_matrix(y_test, y_pred)
    evaluate_and_print(name, y_test, y_pred, y_prob, cm, model.n_iter_)

run_scenario("Original Only")
run_scenario("Polynomial Only", add_poly=True)
run_scenario("Log Only", add_log=True)
run_scenario("Polynomial + Log", add_poly=True, add_log=True)



"Once I ran the logistic regression models over all four scenarios, I noticed that there were few big differences on performance. A solid baseline was offered by the model trained from the original features, but it could not capture relationships in the data that were more complex. As I added polynomial features the model ‘got’ non linear patterns sometimes improving AUC and recall. In order to handle skewed distributions, log transformed features were added, slightly helping precision and decreasing false positives in some cases. Overall the best results were seen by combining both polynomial and log features — which allowed the model to have the most flexibility into representing the data, and better accuracy, at the expense of less balanced precision, recall, and AUC. Although this made the model more complex, it might not always be ideal especially if simplicity or interpretability is desired."