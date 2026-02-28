import numpy as np
import pandas as pd     

data = pd.read_csv('chocolate-sales.csv')

print(data.head())
print(data.info())

print(data['Sales Person'].value_counts())

x = data[['Sales Person','Country','Product','Boxes Shipped']]
y = data['Amount']

#encode sales person country and amount because they are not regressive values

from sklearn.preprocessing import LabelEncoder 

labell = LabelEncoder()

x['Sales Person']=labell.fit_transform(x['Sales Person'])
x['Country']=labell.fit_transform(x['Country'])
x['Product']=labell.fit_transform(x['Product'])

#'y = y.str.replace()' replaces parts of string in y ------------------- 'y = y.astype()' can be used to change the type of object it is (e.g. string to float)

y = y.str.replace('$','')
y = y.str.replace(',','')
y = y.astype('float')
print(y)

print(x.info())

#tts start here

from sklearn.model_selection import train_test_split  

x_train,x_test,y_train,y_test = train_test_split(x,y, test_size = 0.2, random_state = 50)

print(x_train, y_train)

#randomforestregressor

from sklearn.ensemble import RandomForestRegressor

#number of trees in randomforest = n_estimators
regressor = RandomForestRegressor(n_estimators = 100)

regressor.fit(x_train, y_train)
y_pred = regressor.predict(x_test)

print(y_pred)

from sklearn.metrics import root_mean_squared_error

rmse = root_mean_squared_error(y_test, y_pred)
print(rmse)
