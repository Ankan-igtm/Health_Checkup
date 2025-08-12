import pandas as pd
import seaborn as sns
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report

df1 = pd.read_csv('/content/Blood_samples_dataset_balanced.csv')

X = df1[['Glucose',	'Cholesterol',	'Hemoglobin',	'Platelets','White Blood Cells',	'Red Blood Cells',	'Hematocrit',	'Mean Corpuscular Volume',	'Mean Corpuscular Hemoglobin',	'Mean Corpuscular Hemoglobin Concentration', 'Triglycerides'	,'HbA1c',	'LDL Cholesterol',	'HDL Cholesterol',	'ALT',	'AST',	'Heart Rate',	'Creatinine',	'Troponin',	'C-reactive Protein']]
Y = df1['Disease']

x_train,x_test,y_train,y_test = train_test_split(X,Y,test_size=0.40,random_state=42)

dt = KNeighborsClassifier(n_neighbors=22)
dt.fit(x_train,y_train)

y_pred = dt.predict(x_test)

accuracy = accuracy_score(y_pred, y_test)
accuracy