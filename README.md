# COVID-19 Forecasting using Machine Learning

## 📌 Project Overview
This project focuses on analyzing and forecasting COVID-19 case trends in India using historical data. The goal is to understand temporal patterns and build a predictive model for daily case counts.

---

## 📊 Datasets Used
- Johns Hopkins University COVID-19 Dataset:
  - Confirmed Cases
  - Deaths Data

---

## ⚙️ Methodology

### 1. Data Preprocessing
- Filtered data for India
- Removed unnecessary columns
- Converted data from wide to long format
- Converted date column to datetime format

### 2. Data Integration
- Merged confirmed and deaths datasets based on date

### 3. Feature Engineering
- Created daily cases from cumulative data
- Generated lag features:
  - lag_1 (previous day cases)
  - lag_7 (weekly trend)
- Calculated death rate

### 4. Model Development
- Used Random Forest Regressor
- Applied train-test split (80-20)
- Maintained time order (no shuffling)

### 5. Model Evaluation
- Metric used: Mean Absolute Error (MAE)
- Achieved MAE ≈ 1184

---

## 📈 Results
- The model successfully captured overall trends in daily COVID-19 cases
- Predictions closely follow actual values with acceptable error

---

## ⚠️ Limitations
- Recovered dataset was incomplete after 2021 and hence excluded
- Model does not account for external factors like mobility or policy changes

---

## 🚀 Future Work
- Incorporate Google Mobility Data
- Try advanced models (XGBoost, LSTM)
- Improve feature engineering

---

## ▶️ How to Run

pip install -r requirements.txt
python src/main.py

---

## 📁 Project Structure

covid_forecasting_project/
│
├── data/
├── notebooks/
│   └── analysis.ipynb
├── src/
│   └── main.py
├── README.md
├── requirements.txt

---

## 🧠 Key Learnings
- Data preprocessing and integration
- Time-series feature engineering
- Machine learning model development
- Model evaluation and debugging

---

## 👨‍💻 Author
Your Name
