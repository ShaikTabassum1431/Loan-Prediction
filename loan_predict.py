# load_and_predict.py

import joblib

# Load the trained model
model = joblib.load('loan_model.pkl')
print("✅ Model loaded successfully\n")

print("Enter loan applicant details for prediction:")

# Take user input
gender = input("Gender (Male/Female): ")
married = input("Married (Yes/No): ")
dependents = input("Number of Dependents (0/1/2/3+): ")
education = input("Education (Graduate/Not Graduate): ")
self_employed = input("Self Employed (Yes/No): ")
applicant_income = float(input("Applicant Income: "))
coapplicant_income = float(input("Coapplicant Income: "))
loan_amount = float(input("Loan Amount: "))
loan_term = float(input("Loan Amount Term (in days, e.g., 360): "))
credit_history = float(input("Credit History (1 for good, 0 for bad): "))
property_area = input("Property Area (Urban/Semiurban/Rural): ")

# Encode user input
gender = 1 if gender.lower() == 'male' else 0
married = 1 if married.lower() == 'yes' else 0
dependents_mapping = {'0': 0, '1': 1, '2': 2, '3+': 3}
dependents = dependents_mapping.get(dependents, 0)
education = 1 if education.lower() == 'graduate' else 0
self_employed = 1 if self_employed.lower() == 'yes' else 0
property_area_mapping = {'urban': 2, 'semiurban': 1, 'rural': 0}
property_area = property_area_mapping.get(property_area.lower(), 1)

# Make prediction
user_input = [[gender, married, dependents, education, self_employed,
               applicant_income, coapplicant_income, loan_amount,
               loan_term, credit_history, property_area]]

prediction = model.predict(user_input)
print("\nLoan Prediction Result:", "✅ Approved" if prediction[0] == 1 else "❌ Not Approved")
