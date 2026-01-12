import pandas as pd
import numpy as np
from sklearn import linear_model

mydata=pd.read_excel("E:\Desktop\ML\employee.xlsx")

# Data
feature_data=mydata.drop('salary',axis='columns')
label_data=mydata.salary

# Train
model=linear_model.LinearRegression()
model.fit(feature_data,label_data)

# predict Salary for 22 experiance
print(model.predict([[22]]))

#---------------------------------------------------------------------------------------
# verify data with [least square method]
# predict value via y=mx+c...
m=model.coef_
c=model.intercept_

print("Formula Predicted value for 3500 area",m*22+c)

#---------------------------------------------------------------------------------------------