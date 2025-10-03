📊 Market Pattern Classifier (ML)

A machine learning project for detecting next-day market direction from historical OHLCV (Open, High, Low, Close, Volume) data.
This tool extracts technical indicators, trains predictive models, evaluates their performance, and simulates simple backtests to understand trading potential.

🚀 Project Overview

This project demonstrates how machine learning can be applied to financial time series.
The classifier uses engineered features such as:

📈 Moving average gaps (e.g., SMA short-term vs. long-term)

🔄 RSI (Relative Strength Index)

📊 Historical volatility

With these, it predicts whether the next day's price will go up (Buy) or go down (Sell).

🧠 Features

📥 Load and preprocess historical OHLCV data

🧮 Feature engineering with SMA, RSI, and volatility indicators

🤖 Train machine learning models:

Logistic Regression

Random Forest Classifier

📈 Evaluate with metrics:

Precision, Recall, F1-score

ROC-AUC

💼 Optional: Mini backtest of signals (T+1 execution logic)

📊 Visualization of predictions and feature importance

📂 Project Structure
├── market_pattern_classifier.py   # Main Python script
├── ohlcv_5.csv                     # Sample historical OHLCV dataset
├── requirements.txt               # Dependencies
└── README.md                      # Project documentation

⚙️ Installation

Clone the repository:

git clone https://github.com/<your-username>/ml-market-signal-detector.git
cd ml-market-signal-detector


Create and activate a virtual environment (optional but recommended):

python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate


Install dependencies:

pip install -r requirements.txt

▶️ Usage

Run the classifier on your OHLCV dataset:

python market_pattern_classifier.py --csv ohlcv_5.csv --model rf --threshold 0.55 --out preds_rf.csv --bt yes --fee-bps 5


Arguments:

Argument	Description
--csv	Input CSV with OHLCV data
--model	Model type: lr (Logistic Regression) or rf (Random Forest)
--threshold	Probability threshold for classifying buy/sell signals
--out	Output CSV file for predictions
--bt	Run backtest (yes or no)
--fee-bps	Transaction cost in basis points
📊 Example Output
=== ML Market Signal Classifier ===
Model: RandomForest
Precision: 0.72
Recall: 0.68
F1-score: 0.70
ROC-AUC: 0.79
Backtest Total Return: +14.3%
Win Rate: 56%

📈 Why This Project Is Valuable

✅ Demonstrates real-world use of ML in trading
✅ Shows feature engineering and time-series analysis skills
✅ Connects model performance with practical trading outcomes
✅ Great portfolio project for quantitative finance and data science roles

📜 License

This project is licensed under the MIT License – feel free to use and modify it for your own work.