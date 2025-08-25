import pandas as pd
import os
import glob
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor
import joblib

print("Step 1: Loading and Combining Multi-City Data ")

# data folder path
path = 'data'
# Get a list of all CSV files in the data folder
all_files = glob.glob(os.path.join(path, "*.csv"))

# Create an empty list to hold the dataframes
df_list = []
# Loop through the files
for file in all_files:
    df_city = pd.read_csv(file)
    # Extract the city name from the filename (ex- 'data\\Delhi.csv' -> 'Delhi')
    city_name = os.path.basename(file).split('.')[0]
    # Add a 'City' column
    df_city['City'] = city_name
    df_list.append(df_city)

# Concatenate all dataframes in the list into a single dataframe
df = pd.concat(df_list, ignore_index=True)
print(f" Combined {len(all_files)} CSV files into a single dataset.")

# Feature Selection
features = [
    'Area', 'No. of Bedrooms', 'Resale', 'MaintenanceStaff', 'Gymnasium',
    'SwimmingPool', 'LandscapedGardens', 'JoggingTrack', 'ShoppingMall', 'Hospital',
    'Intercom', 'LiftAvailable', '24X7Security', 'PowerBackup', 'CarParking',
    'City' # Keep City as a feature
]
target = 'Price'

# Checking only existing columns are selected
existing_features = [f for f in features if f in df.columns]
df_selected = df[existing_features + [target]].copy()
df_selected.fillna(0, inplace=True)

# One-Hot Encoding and Training
df_encoded = pd.get_dummies(df_selected, columns=['City'], drop_first=True)
print(" 'City' column encoded.")

X = df_encoded.drop(target, axis=1)
y = df_encoded[target]

model_columns = X.columns
joblib.dump(model_columns, 'model_columns.pkl')
print(" Model columns saved.")

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = XGBRegressor(objective='reg:squarederror', n_estimators=100, learning_rate=0.1, random_state=42)
model.fit(X_train, y_train)

joblib.dump(model, 'model.pkl')
print(" New multi-city model saved.")