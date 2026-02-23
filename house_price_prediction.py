
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score

#load dataset
house=pd.read_csv('/content/housing.csv')
house.head()

#check no. of duplicate data in a column
house.isnull().sum()

#remove if duplicate data, Here there is no duplicate data
house.dropna()

#analysze data(checking correlation)
new=house.corr()["MEDV"]
print(new)

#feature extraction(seperate data for x->independent columns, y->dependent columns)
x=house.drop(["MEDV"],axis=1)
y=house["MEDV"]

#data splitting
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=12)

#model select & training
model=LinearRegression()
model.fit(x_train,y_train)

#evaluate with trainned data
train_check=model.predict(x_train)
print(r2_score(train_check,y_train))

#evaluate with test data
test_check=model.predict(x_test)
print(r2_score(test_check,y_test))

#check with new data
new=np.array([[0.05,25,5.0,0,0.45,7.5,45,6.0,4,300,15,390,5]])

n=model.predict(new)
print(n)