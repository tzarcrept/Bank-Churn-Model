import pandas as pd
from catboost import CatBoostClassifier


model = CatBoostClassifier()
model.load_model('bank_churn_model.cbm')

def get_customer_data():
    print("="*50)
    print("      🏦 NEW CUSTOMER INQUIRY      ")
    print("="*50)
    
    try:
        credit_score = int(input("Credit Score (e.g., 600): "))
        geography = input("Country (France, Spain, Germany): ").strip()
        gender = input("Gender (Male, Female): ").strip()
        age = int(input("Age: "))
        tenure = int(input("Years with Bank (0-10): "))
        balance = float(input("Account Balance ($): "))
        num_products = int(input("Number of Bank Products (1-4): "))
        has_crcard = int(input("Has Credit Card? (1=Yes, 0=No): "))
        is_active = int(input("Is Active Member? (1=Yes, 0=No): "))
        salary = float(input("Estimated Salary ($): "))
    except ValueError:
        print("\nERROR: Please enter numbers where requested. Let's start over.\n")
        return None

    customer_df = pd.DataFrame([{
        'CreditScore': credit_score,
        'Geography': geography,
        'Gender': gender,
        'Age': age,
        'Tenure': tenure,
        'Balance': balance,
        'NumOfProducts': num_products,
        'HasCrCard': has_crcard,
        'IsActiveMember': is_active,
        'EstimatedSalary': salary
    }])
    
    return customer_df


while True:
    customer_data = get_customer_data()
    
    if customer_data is not None:
        probabilities = model.predict_proba(customer_data)
        churn_risk = probabilities[0][1] * 100  
        
        print("\n" + "-"*50)
        print(f"AI PREDICTION: {churn_risk:.1f}% chance of leaving.")
        
        if churn_risk >= 65.0:
            print("🚨 VERDICT: HIGH RISK")
        else:
            print("✅ VERDICT: SAFE")
        print("-"*50 + "\n")
        
    again = input("Check another customer? (y/n): ").strip().lower()
    if again != 'y':
        print("Shutting down AI. Goodbye!")
        break