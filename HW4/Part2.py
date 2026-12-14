import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

file_path = "D:/ECE5464/HW4/Census_Supplement_Data.xlsx"
df = pd.read_excel(file_path, sheet_name="Data")

df.drop(columns=["HSUP_WGT", "MARSUPWT", "FSUP_WGT"], inplace=True)

df.dropna(inplace=True)

target = "AGI"
X = df.drop(columns=[target])
y = df[target]

binary_features = ["A_SEX", "HAS_DIV"]
ordinal_features = ["PEINUSYR"]
categorical_features = ["PAW_YN", "A_MARITL", "PENATVTY"]
numeric_features = [col for col in X.columns if col not in binary_features + ordinal_features + categorical_features]

preprocessor = ColumnTransformer(transformers=[
    ("num", StandardScaler(), numeric_features + ordinal_features),
    ("cat", OneHotEncoder(drop='first', handle_unknown='ignore'), categorical_features),
], remainder="passthrough")

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

architectures = [(4, 4), (10, 6), (32, 16), (8, 3, 5), (12, 9, 10)]
results = []

for arch in architectures:
    print(f"\nTraining architecture: {arch}")

    model = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("regressor", MLPRegressor(hidden_layer_sizes=arch,
                                   activation='relu',
                                   early_stopping=True,
                                   validation_fraction=0.1,
                                   tol=0.0005,
                                   max_iter=1000,
                                   random_state=42))
    ])

    model.fit(X_train, y_train)
    regressor = model.named_steps["regressor"]

    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)

    train_r2 = r2_score(y_train, y_train_pred)
    test_r2 = r2_score(y_test, y_test_pred)
    train_mse = mean_squared_error(y_train, y_train_pred)
    test_mse = mean_squared_error(y_test, y_test_pred)
    train_mae = mean_absolute_error(y_train, y_train_pred)
    test_mae = mean_absolute_error(y_test, y_test_pred)
    gen_gap = abs(train_r2 - test_r2)

    results.append({
        "Architecture": arch,
        "Epochs": len(regressor.loss_curve_),
        "Train R2": train_r2,
        "Test R2": test_r2,
        "Train MSE": train_mse,
        "Test MSE": test_mse,
        "Train MAE": train_mae,
        "Test MAE": test_mae,
        "Generalization Gap": gen_gap
    })

    plt.figure()
    plt.plot(regressor.loss_curve_, label="Training Loss")
    if hasattr(regressor, "validation_scores_"):
        val_loss = [1 - score for score in regressor.validation_scores_]
        plt.plot(val_loss, label="Validation Loss (1 - val_score)")
    plt.title(f"Loss Curves for Architecture {arch}")
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)
    plt.show()

print("\nDetailed Model Training (Part e):\n")
for result in results:
    print(f"Architecture: {result['Architecture']}")
    print(f"Epochs: {result['Epochs']}")
    print(f"Train R²: {result['Train R2']:.3f}, Train MSE: {result['Train MSE']:,.2f}, Train MAE: {result['Train MAE']:,.2f}")
    print(f"Test R²:  {result['Test R2']:.3f}, Test MSE:  {result['Test MSE']:,.2f}, Test MAE:  {result['Test MAE']:,.2f}")
    print(f"Generalization Gap: {result['Generalization Gap']:.5f}")
    print("-" * 60)

"Both the logistic regression and the neural networks had different goals and behaved differently. I predict using logistic regression model about a yes/no output, and I applied it for four different setups with original features, with the addition of polynomial features, log transformed features, and combined. I also realised that sometimes the model was picking up these extra features but wasn’t able to determine the pattern with the original data that it couldn’t catch otherwise. In an example, polynomial features assisted in catching on to more complicated relationships and the log features aided in lessening the quantity of false positives and decreasing the influence of skewed information. Yet, the benefits were often small, and could improve some measures of performance without necessarily improving all at once."
"Both the logistic regression and the neural networks had different goals and behaved differently. I predict using logistic regression model about a yes/no output, and I applied it for four different setups with original features, with the addition of polynomial features, log transformed features, and combined. I also realised that sometimes the model was picking up these extra features but wasn’t able to determine the pattern with the original data that it couldn’t catch otherwise. In an example, polynomial features assisted in catching on to more complicated relationships and the log features aided in lessening the quantity of false positives and decreasing the influence of skewed information. Yet, the benefits were often small, and could improve some measures of performance without necessarily improving all at once."