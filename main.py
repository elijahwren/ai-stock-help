#matplotlib only for plotting
import matplotlib.pyplot as plt

#functions
from src.data_loader import load_stock_data
from src.features import add_features
from src.model import train_model, save_model
from src.evaluate import evaluate_model

#config
#apple ticker symbol
TICKER = "AAPL"

#date range for data
START = "2018-01-01"
END = "2024-01-01"

# 1. Load data
#dowloads data from yahoo finance
df = load_stock_data(TICKER, START, END)

# 2. Features
#add technical indicators and target variable
df = add_features(df)

#columns the model will use as input
FEATURES = [
    "Open", "High", "Low", "Close", "Volume",
    "SMA_10", "SMA_50", "Daily_Return"
]

#x = input features, y = target variable
X = df[FEATURES]
y = df["Target"]

# 3. Time-series split
split = int(len(df) * 0.8)

#first 80% of data for training, last 20% for testing
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

# 4. Train
#creates a linear regression model and fits it to the training data
#price = 0.5*close + 0.3*SMA_10 + ..
model = train_model(X_train, y_train)

# 5. Evaluate
#model now makes predictions on the unseen data
#MAE = average dollar error
mae, predictions = evaluate_model(model, X_test, y_test)

#print how far off the model is on average
print(f"Mean Absolute Error: ${mae:.2f}")

# 6. Save model
#stores saved model to disk
save_model(model, "models/stock_model.pkl")

# 7. Plot
#create new figure window
plt.figure(figsize=(10, 5))

#plot actual next-day prices
plt.plot(y_test.values, label="Actual")

#plot models predicted prices
plt.plot(predictions, label="Predicted")

#add labels and legends
plt.legend()
plt.title(f"{TICKER} Stock Price Prediction")
plt.show()

# 8. Future prediction
#take most recent day of data
#reshape is required because sklearn expects 2D input
latest = X.iloc[-1].values.reshape(1, -1)

#predict next day's closing price
tomorrow = model.predict(latest)
print(f"Predicted next close: ${tomorrow[0]:.2f}")
