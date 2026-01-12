import pandas as pd
from sklearn import linear_model

# MyData
mydata=[[2005,12],[2006,19],[2007,29],[2008,37],[2009,45]]

# DataFrame
df=pd.DataFrame(data=mydata,columns=['year','sales'])
print(df)

# Traine Model
model=linear_model.LinearRegression()
f=df[['year']]
l=df['sales']
model.fit(f,l)

# Prediction
print(model.predict([[2012]]))

# Verify
print("m=",model.coef_)
print("c=",model.intercept_)

print(model.coef_*2012+model.intercept_)