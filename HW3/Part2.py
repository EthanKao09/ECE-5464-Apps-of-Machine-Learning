import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score

df = pd.read_excel("BattingSalariesData.xlsx")
df = df.dropna(subset=["Salary"])

df_encoded = pd.get_dummies(df, columns=["lgID", "teamID"], drop_first=True)
df_encoded = df_encoded.drop(columns=["playerID", "yearPlayer"])

X = df_encoded.drop(columns=["Salary"])
y = df_encoded["Salary"]
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=22222
)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
mse_global = mean_squared_error(y_test, y_pred)
r2_global = r2_score(y_test, y_pred)

print("=== Question 4 ===")
print("a. Data split with random_state = 22222")
print("b. Linear Regression model trained on full training set")
print("c. Accuracy on test set:")
print(f"   - R²: {r2_global:.4f}")
print(f"   - MSE: {mse_global:,.2f}")

print("\n=== Question 5 ===")
yearly_results = []

for year in sorted(df["yearID"].unique()):
    df_year = df[df["yearID"] == year]
    if df_year.shape[0] < 10:
        continue

    print(f"\nYear {year}:")
    print(f"a. Dataset size: {df_year.shape[0]}")

    df_year_encoded = pd.get_dummies(df_year, columns=["lgID", "teamID"], drop_first=True)
    df_year_encoded = df_year_encoded.drop(columns=["playerID", "yearPlayer"])

    X_year = df_year_encoded.drop(columns=["Salary"])
    y_year = df_year_encoded["Salary"]
    X_year_scaled = StandardScaler().fit_transform(X_year)

    X_train_year, X_test_year, y_train_year, y_test_year = train_test_split(
        X_year_scaled, y_year, test_size=0.2, random_state=22222
    )

    print("b. Data split with random_state = 22222")
    print("c. Linear Regression model created")
    model = LinearRegression()
    model.fit(X_train_year, y_train_year)
    print("d. Model trained")

    y_pred_year = model.predict(X_test_year)
    mse_year = mean_squared_error(y_test_year, y_pred_year)
    r2_year = r2_score(y_test_year, y_pred_year)

    print("e. Accuracy on test set:")
    print(f"   - R²: {r2_year:.4f}")
    print(f"   - MSE: {mse_year:,.2f}")

    yearly_results.append({
        "year": year,
        "size": df_year.shape[0],
        "r2": r2_year,
        "mse": mse_year
    })

yearly_results_df = pd.DataFrame(yearly_results)

plt.figure(figsize=(12, 6))
plt.plot(yearly_results_df["year"], yearly_results_df["mse"], marker='o', linestyle='-')
plt.title("Question 6: MSE vs Year")
plt.xlabel("Year")
plt.ylabel("Mean Squared Error (MSE)")
plt.grid(True)
plt.tight_layout()
plt.show()

print("\n=== Summary of Yearly Results (R² and MSE) ===")
print(yearly_results_df)

yearly_results_df.to_excel("yearly_results.xlsx", index=False)
print("\n✅ Saved yearly results to 'yearly_results.xlsx'")
