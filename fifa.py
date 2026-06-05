import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import r2_score, mean_absolute_error
import joblib as b

data = pd.read_csv('fifa21 raw data v2.csv', low_memory=False)
df = pd.DataFrame(data)

cols_to_drop = ['photoUrl', 'playerUrl', 'Name', 'LongName', 'ID']
df.drop(columns=cols_to_drop, axis=1, inplace=True, errors='ignore')

def clean_currency(value):
    if pd.isna(value):
        return 0.0
    value_str = str(value).replace('€', '').strip()
    if 'M' in value_str:
        return float(value_str.replace('M', '')) * 1_000_000
    elif 'K' in value_str:
        return float(value_str.replace('K', '')) * 1_000
    try:
        return float(value_str)
    except ValueError:
        return 0.0

df['Value'] = df['Value'].apply(clean_currency)
df['Wage'] = df['Wage'].apply(clean_currency)
df['Release Clause'] = df['Release Clause'].apply(clean_currency)

sim_cols = ['Release Clause', 'Wage']
gk_cols = ['Goalkeeping', 'GK Diving', 'GK Handling', 'GK Kicking', 'GK Positioning', 'GK Reflexes']
df.drop(columns=sim_cols + gk_cols, axis=1, inplace=True, errors='ignore')

features = ['BOV', 'OVA', 'POT', 'Reactions', 'Base Stats', 'Short Passing', 'Dribbling', 'Composure', 'Total Stats']

for col in features + ['Value']:
    df[col] = pd.to_numeric(df[col], errors='coerce')

df.dropna(subset=features + ['Value'], inplace=True)

X = df[features]
y = df['Value']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=45)

model = GradientBoostingRegressor(n_estimators=100, random_state=45)
model.fit(X_train, y_train)

predict = model.predict(X_test)

r2 = r2_score(y_test, predict)
error = mean_absolute_error(y_test, predict)

print(f"r2_score: {r2} and mean error: {error}")

b.dump(model, 'fifa_data.pkl')
print('Saved successfully')


