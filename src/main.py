import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

# Load data
confirmed = pd.read_csv("data/time_series_covid19_confirmed_global.csv")
deaths = pd.read_csv("data/time_series_covid19_deaths_global.csv")

# Filter India
confirmed = confirmed[confirmed['Country/Region'] == 'India']
deaths = deaths[deaths['Country/Region'] == 'India']

# Drop columns
confirmed = confirmed.drop(['Province/State', 'Lat', 'Long', 'Country/Region'], axis=1)
deaths = deaths.drop(['Province/State', 'Lat', 'Long', 'Country/Region'], axis=1)

# Convert to long format
confirmed = confirmed.melt(var_name='date', value_name='confirmed')
deaths = deaths.melt(var_name='date', value_name='deaths')

# Convert date
confirmed['date'] = pd.to_datetime(confirmed['date'])
deaths['date'] = pd.to_datetime(deaths['date'])

# Merge
df = confirmed.merge(deaths, on='date')

# Daily cases
df['daily_cases'] = df['confirmed'].diff()

# Death rate
df['death_rate'] = df['deaths'] / df['confirmed']

# Lag features (on daily cases)
df['lag_1'] = df['daily_cases'].shift(1)
df['lag_7'] = df['daily_cases'].shift(7)

# Drop NA
df = df.dropna()

# Features and target
X = df[['lag_1', 'lag_7', 'death_rate']]
y = df['daily_cases']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

# Model
model = RandomForestRegressor()
model.fit(X_train, y_train)

# Prediction
pred = model.predict(X_test)

# Evaluation
mae = mean_absolute_error(y_test, pred)
print("MAE:", mae)

# Plot
plt.figure(figsize=(10,5))
plt.plot(y_test.values, label='Actual')
plt.plot(pred, label='Predicted')
plt.legend()
plt.title("COVID Daily Cases Prediction")
plt.show()