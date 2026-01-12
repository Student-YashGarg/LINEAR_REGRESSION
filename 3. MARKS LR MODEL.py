# LINEAR REGRESSION MODEL
# MARKS Prediction using Linear Regression

# Built a machine learning model using Python and scikit-learn to predict MARKS based on STUDY HOURS. 
# Implemented data preprocessing, feature-label separation, model training, prediction, 
# manual validation using least squares formula, batch prediction on unseen data, 
# and exported results to Excel.

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn import linear_model
import numpy as np

mydata=pd.read_excel(r"E:\Desktop\ML\LINEAR_REGRESSION\result.xlsx") # use raw string (r) to avoid invalid argument error
print(mydata)

# Data
feature_data=mydata.drop('marks',axis='columns') # Data without label(marks) in 2D
label_data=mydata.marks # label data in 1D

# Train Model
model=linear_model.LinearRegression()
model.fit(feature_data,label_data)
print("Model is trained successfully")

# Predict price for area
print("Model Predicted value for 16 hours",model.predict([[4.5]]))

#---------------------------------------------------------------------------------------
# verify data with [least square method]
# predict value via y=mx+c...
m=model.coef_
c=model.intercept_

print("Formula Predicted value for 3500 area",m*4.5+c)

#---------------------------------------------------------------------------------------------

# MARKS prediction for HOURS present in 'nohours.xlsx' file

# Data
hour_data=pd.read_excel(r"E:\Desktop\ML\LINEAR_REGRESSION\nohours.xlsx")
print(hour_data)

# Prediction
pred=model.predict(hour_data)
print(pred)

# Merge price with area
hour_data['marks']=pred
print(hour_data)

# visualize New Result
plt.figure(figsize=(10,3))
plt.plot(hour_data.hours,hour_data.marks,color='blue',marker='*')
plt.show()

# # Save Result to Excel 
# hour_data.to_excel(r"E:\Desktop\ML\New_Result.xlsx",index=False)
# print("New Result is Savel to Excel file Successfully")



