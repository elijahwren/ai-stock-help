# AI Stock Price Predictor 📈

A simple Python-based AI project I built that demonstrates how machine learning can be used to predict stock prices using historical market data.  

---

## Project Overview

The project:
- Downloads historical stock price data
- Generates basic financial features
- Trains a machine learning model to predict future prices
- Evaluates model performance
- Visualizes predictions vs actual prices

⚠️ **Disclaimer:**  
This project is for learning purposes only and is **not financial advice**.

---

## Technologies Used

- **Python 3**
- **scikit-learn**
- **pandas**
- **numpy**
- **matplotlib**
- **yfinance**
- **uv** 

---

## 🚀 How It Works

1. **Data Collection**
   - Historical stock data is fetched using `yfinance`

2. **Feature Engineering**
   - Lagged prices and rolling averages are created
   - Features are aligned with prediction targets

3. **Model Training**
   - A regression model is trained on historical data
   - The model learns patterns in price movement

4. **Evaluation**
   - Predictions are compared against actual prices
   - Results are visualized using a line plot

---

## Demo

<img width="1440" height="900" alt="Screenshot 2026-01-14 at 3 12 04 PM" src="https://github.com/user-attachments/assets/55f4513f-839f-48c0-b2d2-d6f946c6b47c" />

---

## ▶️ How to Run the Project

### Clone Repo

git clone https://github.com/elijahwren/ai-stock-help.git
cd ai-stock-help

### 1️⃣ Install Dependencies
Make sure you have `uv` installed:

```bash
uv sync
python main.py
