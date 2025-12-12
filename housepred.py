import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# 1. LOAD YOUR CSV
data = pd.read_csv("data.csv")

print("First 5 rows:")
print(data.head())

print("\nColumns in dataset:")
print(list(data.columns))

# 2. DROP NON-NUMERIC COLUMNS
data = data.drop(columns=["date", "street", "city", "statezip", "country"])

# 3. SEPARATE FEATURES AND TARGET
TARGET_COLUMN = "price"

X = data.drop(TARGET_COLUMN, axis=1)
y = data[TARGET_COLUMN]

print("\nUsing features:")
print(list(X.columns))

# 4. TRAIN–TEST SPLIT
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\nTraining samples:", len(X_train))
print("Test samples:", len(X_test))

# 5. TRAIN LINEAR REGRESSION MODEL
model = LinearRegression()
model.fit(X_train, y_train)

# 6. PREDICT ON TEST SET
y_pred = model.predict(X_test)

# 7. MODEL EVALUATION
print("\n=== MODEL PERFORMANCE ===")
print("Mean Squared Error:", mean_squared_error(y_test, y_pred))
print("Mean Absolute Error:", mean_absolute_error(y_test, y_pred))
print("R² Score:", r2_score(y_test, y_pred))

# 8. USER INPUT PREDICTION
print("\n=== Predict House Price from User Input ===")

user_data = {}

for col in X.columns:
    value = float(input(f"Enter value for {col}: "))
    user_data[col] = value

user_df = pd.DataFrame([user_data])

predicted_price = model.predict(user_df)[0]

print("\nPredicted House Price:", predicted_price)
