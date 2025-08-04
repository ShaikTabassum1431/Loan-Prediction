from django.shortcuts import render
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder

def home_p(request):
    result = None

    if request.method == 'POST':
        # Load and preprocess dataset
        df = pd.read_csv("C:\\Users\\mansu\\Downloads\\archive (12)\\train_u6lujuX_CVtuZ9i.csv")
        df = df.drop(columns=['Loan_ID'])

        for col in ['Gender', 'Married', 'Dependents', 'Self_Employed', 'Credit_History', 'Loan_Amount_Term']:
            df[col] = df[col].fillna(df[col].mode()[0])
        df['LoanAmount'] = df['LoanAmount'].fillna(df['LoanAmount'].median())

        cols = ['Gender', 'Married', 'Education', 'Self_Employed', 'Property_Area', 'Loan_Status', 'Dependents']
        le = LabelEncoder()
        for col in cols:
            df[col] = le.fit_transform(df[col])

        X = df.drop('Loan_Status', axis=1)
        y = df['Loan_Status']
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        model = LogisticRegression(max_iter=1000)
        model.fit(X_train, y_train)

        # Get input from user
        gender = request.POST.get("gender")
        married = request.POST.get("married")
        dependents = request.POST.get("dependents")
        education = request.POST.get("education")
        self_employed = request.POST.get("self_employed")
        applicant_income = float(request.POST.get("applicant_income"))
        coapplicant_income = float(request.POST.get("coapplicant_income"))
        loan_amount = float(request.POST.get("loan_amount"))
        loan_term = float(request.POST.get("loan_term"))
        credit_history = float(request.POST.get("credit_history"))
        property_area = request.POST.get("property_area")

        # Encode user inputs
        gender = 1 if gender.lower() == 'male' else 0
        married = 1 if married.lower() == 'yes' else 0
        dependents_mapping = {'0': 0, '1': 1, '2': 2, '3+': 3}
        dependents = dependents_mapping.get(dependents, 0)
        education = 1 if education.lower() == 'graduate' else 0
        self_employed = 1 if self_employed.lower() == 'yes' else 0
        property_area_mapping = {'urban': 2, 'semiurban': 1, 'rural': 0}
        property_area = property_area_mapping.get(property_area.lower(), 1)

        # Prepare for prediction
        user_input = [[gender, married, dependents, education, self_employed,
                       applicant_income, coapplicant_income, loan_amount,
                       loan_term, credit_history, property_area]]

        prediction = model.predict(user_input)
        result = "✅ Loan Approved" if prediction[0] == 1 else "❌ Loan Not Approved"

    return render(request, 'home.html', {'result': result})
