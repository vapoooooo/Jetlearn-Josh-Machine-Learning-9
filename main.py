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

print(x.info())