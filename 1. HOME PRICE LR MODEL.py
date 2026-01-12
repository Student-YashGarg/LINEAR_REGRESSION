# LINEAR REGRESSION MODEL
# House Price Prediction using Linear Regression

# Built a machine learning model using Python and scikit-learn to predict house prices based on area. 
# Implemented data preprocessing, feature-label separation, model training, prediction, 
# manual validation using least squares formula, batch prediction on unseen data, 
# and exported results to Excel.

import pandas as pd
import matplotlib.pyplot as plt
from sklearn import linear_model
import numpy as np

mydata=pd.read_excel("E:\Desktop\ML\LINEAR_REGRESSION\homeprice.xlsx")
print(mydata)

# Data
feature_data=mydata.drop('price',axis='columns') # Data without label(price) in 2D
label_data=mydata.price # label data in 1D

# Train Model
model=linear_model.LinearRegression()
model.fit(feature_data,label_data)
print("Model is trained successfully")

# Predict price for area
print("Model Predicted value for 3500 area",model.predict([[3500]]))

#---------------------------------------------------------------------------------------
# verify data with [least square method]
# predict value via y=mx+c...
m=model.coef_
c=model.intercept_

print("Formula Predicted value for 3500 area",m*3500+c)

#---------------------------------------------------------------------------------------------

# predict price for Areas present in 'homearea.xlsx' file

# Data
area_data=pd.read_excel("E:\Desktop\ML\LINEAR_REGRESSION\homearea.xlsx")

# Prediction
pred=model.predict(area_data)
print(np.round(pred,3))  # Round upto 3 using numpy

# Merge price with area
area_data['price']=np.round(pred,3)
print(area_data)

# # Save Result to Excel 
# area_data.to_excel("E:\Desktop\ML\homearea_with_Pridicted_price.xlsx",index=False)
# print("Area with predicted price is Savel to Excel file Successfully")

# visualize New Result
plt.figure(figsize=(10,3))
plt.plot(area_data.area,area_data.price,color='blue',marker='*')
plt.show()
