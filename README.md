# Applications of Machine Learning

**ECE 5464 · Ethan Kao**

Hands-on machine learning on real-world datasets, from data quality reports to supervised and unsupervised models.

| Folder | Problem | Methods |
|---|---|---|
| `HW1` | Data quality report on 100K+ hospital records ([UCI Diabetes 130-US Hospitals](https://archive.ics.uci.edu/dataset/296)) | Custom `StatsReport` profiler (pandas), Tableau |
| `HW2` | Predicting hospital readmission (binary and 3-class) | Decision trees (entropy), one-hot encoding, imputation, tree visualization |
| `HW3` | Classifying an imbalanced dataset, plus predicting MLB player salaries | KNN with class balancing and standardization, linear regression (MSE, R²) |
| `HW4` | Binary classification with feature engineering, plus income prediction from census data | Logistic regression with polynomial features (ROC-AUC, precision, recall), MLP neural network regressor |
| `HW5` | Discovering structure in mushroom species data | K-means clustering, silhouette analysis |
| `Paper Review.docx` | Review of an applied ML paper | |

![Decision tree for multiclass readmission](HW2/multiclass_decision_tree.png)

**Tech:** Python · scikit-learn · pandas · NumPy · Matplotlib · Tableau

One HW3 dataset (`K8.xlsx`, 590 MB) is not included because of GitHub's file-size limit.
