import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import mean_squared_error, r2_score

df = pd.read_csv("medical_insurance.csv")
X = df[['age', 'household_size', 'visits_last_year', 
        'hospitalizations_last_3yrs', 'days_hospitalized_last_3yrs',
        'medication_count', 'systolic_bp', 'diastolic_bp', 
        'ldl', 'hba1c', 'chronic_count', 
        'hypertension', 'diabetes', 'asthma', 'copd',
        'cardiovascular_disease', 'cancer_history', 'kidney_disease',
        'liver_disease', 'arthritis', 'mental_health', 'risk_score', 
        'bmi', 'deductible', 'income', 'policy_term_years', 'dependents']] #factors that influence annual medical cost

y = df['annual_medical_cost'] #wants to predict annual medical cost

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = LinearRegression()
model.fit(X_train, y_train)

print(model.intercept_)
print(model.coef_)

y_pred = model.predict(X_test)

predictions = pd.DataFrame({'Actual': y_test, 'Predicted' : y_pred})
print(predictions.head())

r2 = r2_score(y_test, y_pred)
print(f"R-squared score: {r2}")

#RIDGE REGRESSION
from sklearn.linear_model import Ridge, RidgeCV, Lasso
ridgeReg = Ridge(alpha=10)
ridgeReg.fit(X_train, y_train)
train_score_ridge = ridgeReg.score(X_train, y_train)
test_score_ridge = ridgeReg.score(X_test, y_test)
# lambda changes the strength of the penalty applied to the size of the regression coefficients 
print("The train score for ridge model is {}".format(train_score_ridge))
print("The test score for ridge model is {}".format(test_score_ridge))

#LASSO
LassoReg = Lasso(alpha=10)
LassoReg.fit(X_train, y_train)
train_score_lasso = LassoReg.score(X_train, y_train)
test_score_lasso = LassoReg.score(X_test, y_test)
# lambda changes the strength of the penalty applied to the size of the regression coefficients 
print("The train score for lasso model is {}".format(train_score_lasso))
print("The test score for lasso model is {}".format(test_score_lasso))
#What does it mean to change the alpha / tuning parameter?
        #alpha controls the strength of the regularization penalty added to the regression model (determines how much the model "shrinks")

#ELASTIC NET (combines ridge and lasso)
from sklearn.linear_model import ElasticNet
ElasticNetReg = ElasticNet(alpha=10, l1_ratio=0.5)
ElasticNetReg.fit(X_train, y_train)
train_score_elastic = ElasticNetReg.score(X_train, y_train)
test_score_elastic = ElasticNetReg.score(X_test, y_test)
print("The train score for elastic net model is {}".format(train_score_elastic))
print("The test score for elastic net model is {}".format(test_score_elastic))