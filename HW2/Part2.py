import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn import tree
import pydotplus
import os

file_path = 'D:/ECE5464/HW2/AlienMushrooms.xlsx'  # Ensure this path is correct

if not os.path.exists(file_path):
    print(f"Error: The file '{file_path}' does not exist.")
else:
    data = pd.read_excel(file_path)

    X = data.iloc[:, :-1]  # Features
    y = data.iloc[:, -1]   # Target variable

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    clf = DecisionTreeClassifier(criterion='entropy', random_state=42)

    clf.fit(X_train, y_train)

    score = clf.score(X_train, y_train)

    print("Classifier Score on Training Data:", score)

    def writegraphtofile(clf, featurelabels, filename):
        dot_data = tree.export_graphviz(clf, feature_names=featurelabels, out_file=None)
        graph = pydotplus.graph_from_dot_data(dot_data)
        graph.write_png(filename)

    writegraphtofile(clf, X.columns, 'decision_tree.png')


