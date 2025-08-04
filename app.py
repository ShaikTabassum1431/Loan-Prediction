# train_and_save_model.py

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report
import joblib

# ---------------- STEP 1: Load the dataset ----------------
df = pd.read_csv("C:\\Users\\mansu\\Downloads\\archive (12)\\train_u6lujuX_CVtuZ9i.csv")
df = df.drop(columns=['Loan_ID'])

# ---------------- STEP 2: Handle Missing Values ----------------
for col in ['Gender', 'Married', 'Dependents', 'Self_Employed', 'Credit_History', 'Loan_Amount_Term']:
    df[col] = df[col].fillna(df[col].mode()[0])

df['LoanAmount'] = df['LoanAmount'].fillna(df['LoanAmount'].median())

# ---------------- STEP 3: Encode Categorical Features ----------------
cols = ['Gender', 'Married', 'Education', 'Self_Employed', 'Property_Area', 'Loan_Status', 'Dependents']
le = LabelEncoder()
for col in cols:
    df[col] = le.fit_transform(df[col])

# ---------------- STEP 4: Train the Model ----------------
X = df.drop('Loan_Status', axis=1)
y = df['Loan_Status']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# ---------------- STEP 5: Evaluate ----------------
y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Classification Report:\n", classification_report(y_test, y_pred))

# ---------------- STEP 6: Save the Model ----------------
joblib.dump(model, 'loan_model.pkl')
print("✅ Model saved as loan_model.pkl")
