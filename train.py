import os
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
file_path = os.path.join(BASE_DIR, 'Churn_Modelling.xls')
try:
    df = pd.read_excel(file_path, engine='xlrd')
except Exception:
    df = pd.read_csv(file_path)
df = df.drop(columns=['RowNumber', 'CustomerId', 'Surname'])
print('Data loaded successfully!\n')


X = df.drop(columns=['Exited'])
y = df['Exited']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
categorical_features = ['Geography', 'Gender']
print('Data splitting completed...\n')


model = CatBoostClassifier(
    iterations=500,
    depth=4,
    learning_rate=0.05,
    l2_leaf_reg = 1,
    cat_features=categorical_features,
    thread_count=-1,
    verbose=0,
    auto_class_weights='Balanced' 
)

print('Training the model...\n')
model.fit(X_train, y_train, eval_set=(X_test, y_test), early_stopping_rounds=50)
print('Model trained successfully!\n')


probabilities = model.predict_proba(X_test)
churn_probs = probabilities[:, 1]
custom_threshold = 0.65
custom_predictions = (churn_probs >= custom_threshold).astype(int)


conf_matrix = confusion_matrix(y_test, custom_predictions)
print("\nCONFUSION MATRIX:")
print(f"True Negatives (Correctly identified loyal): {conf_matrix[0][0]}")
print(f"False Positives (False alarms): {conf_matrix[0][1]}")
print(f"False Negatives (Missed churners): {conf_matrix[1][0]}")
print(f"True Positives (Correctly caught churn): {conf_matrix[1][1]}\n")
print("DETAILED METRICS:")
print(classification_report(y_test, custom_predictions))

model.save_model('bank_churn_model.cbm')