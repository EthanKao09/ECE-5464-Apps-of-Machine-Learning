import pandas as pd
import numpy as np
from sklearn.tree import DecisionTreeClassifier, export_graphviz
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.impute import SimpleImputer
import pydotplus
from IPython.display import Image

file_path = "diabetic_data.csv"  # Update path if needed
df = pd.read_csv(file_path)

df_processed = df.copy()
df_processed["readmitted_binary"] = df_processed["readmitted"].apply(lambda x: 0 if x == "NO" else 1)
df_processed["readmitted_multiclass"] = df_processed["readmitted"].map({"NO": 0, "<30": 1, ">30": 2})
df_processed.drop(columns=["encounter_id", "patient_nbr", "readmitted"], inplace=True)
categorical_cols = df_processed.select_dtypes(include=["object"]).columns
df_encoded = pd.get_dummies(df_processed, columns=categorical_cols, drop_first=True)

imputer = SimpleImputer(strategy="most_frequent")
df_encoded = pd.DataFrame(imputer.fit_transform(df_encoded), columns=df_encoded.columns)

X = df_encoded.drop(columns=["readmitted_binary", "readmitted_multiclass"])

y_binary = df_encoded["readmitted_binary"]
X_train_bin, X_test_bin, y_train_bin, y_test_bin = train_test_split(X, y_binary, test_size=0.2, random_state=42)

y_multiclass = df_encoded["readmitted_multiclass"]
X_train_multi, X_test_multi, y_train_multi, y_test_multi = train_test_split(X, y_multiclass, test_size=0.2, random_state=42)

clf_binary = DecisionTreeClassifier(criterion="entropy", max_depth=4, random_state=42)
clf_binary.fit(X_train_bin, y_train_bin)

clf_multiclass = DecisionTreeClassifier(criterion="entropy", max_depth=4, random_state=42)
clf_multiclass.fit(X_train_multi, y_train_multi)

binary_train_score = clf_binary.score(X_train_bin, y_train_bin)
binary_test_score = clf_binary.score(X_test_bin, y_test_bin)

multiclass_train_score = clf_multiclass.score(X_train_multi, y_train_multi)
multiclass_test_score = clf_multiclass.score(X_test_multi, y_test_multi)

print(f"Binary Classification - Training Accuracy: {binary_train_score:.2f}")
print(f"Binary Classification - Testing Accuracy: {binary_test_score:.2f}")
print(f"Multiclass Classification - Training Accuracy: {multiclass_train_score:.2f}")
print(f"Multiclass Classification - Testing Accuracy: {multiclass_test_score:.2f}")

def writegraphtofile(clf, featurelabels, filename):
    dot_data = export_graphviz(clf, feature_names=featurelabels, out_file=None, filled=True, rounded=True, special_characters=True)
    graph = pydotplus.graph_from_dot_data(dot_data)
    graph.write_png(filename)
    print(f"Decision Tree saved as {filename}")

binary_tree_filename = "binary_decision_tree.png"
multiclass_tree_filename = "multiclass_decision_tree.png"

writegraphtofile(clf_binary, list(X.columns), binary_tree_filename)
writegraphtofile(clf_multiclass, list(X.columns), multiclass_tree_filename)


