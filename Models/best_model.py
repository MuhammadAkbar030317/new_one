# """ 
# Eng yaxshi model bu Random Forest regression chiqdi log transform bilan  feature engineering qilganda
# """

import pandas as pd
df = pd.read_csv(filepath_or_buffer='C:/Users/User/Desktop/AI_Projects/Project002/Data/engineered_data/log_engeneered/log_engineered.csv')

x = df.drop("Sales", axis=1)
y = df["Sales"]

from sklearn.model_selection import train_test_split
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

from sklearn.ensemble import RandomForestRegressor
model = RandomForestRegressor()

model.fit(x_train, y_train)
y_pred = model.predict(x_test)

from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error, root_mean_squared_error

r2 = r2_score(y_test, y_pred)
print("R2   :", r2)
mae = mean_absolute_error(y_test, y_pred)
print("MAE  :", mae)
mse = mean_squared_error(y_test, y_pred)
print("MSE  :", mse)
rmse = root_mean_squared_error(y_test, y_pred)
print("RMSE :", rmse)





