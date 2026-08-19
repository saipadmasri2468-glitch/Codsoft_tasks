# Task 1: Titanic Survival Prediction
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

df = pd.read_csv('titanic.csv')
df['Age'].fillna(df['Age'].median(), inplace=True)
df.dropna(subset=['Embarked'], inplace=True)
df = pd.get_dummies(df, columns=['Sex', 'Embarked'], drop_first=True)
X = df[['Pclass', 'Age', 'SibSp', 'Parch', 'Fare', 'Sex_male']]
y = df['Survived']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = RandomForestClassifier()
model.fit(X_train, y_train)

# Task 3: Iris Flower Classification
from sklearn.datasets import load_iris
from sklearn.neighbors import KNeighborsClassifier
iris = load_iris()
X_iris, y_iris = iris.data, iris.target
model_iris = KNeighborsClassifier()
model_iris.fit(X_iris, y_iris)

# Task 4: Sales Prediction
from sklearn.linear_model import LinearRegression
X_sales = [[100, 20, 10], [200, 30, 15], [300, 40, 20]]
y_sales = [10, 20, 30]
model_sales = LinearRegression()
model_sales.fit(X_sales, y_sales)

