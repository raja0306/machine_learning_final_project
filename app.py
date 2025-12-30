import pandas as pd
import pickle
import gradio as gr

# ----------------- Load Best Model and Preprocessors -----------------
with open("best_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

with open("encoders_label.pkl", "rb") as f:
    category_maps = pickle.load(f)

# Numerical and Categorical columns (must match training)
numerical_cols = ['ApplicantIncome', 'CoapplicantIncome', 'LoanAmount',
                  'Loan_Amount_Term', 'Credit_History']

categorical_cols = ['Gender', 'Married', 'Dependents', 'Education',
                    'Self_Employed', 'Property_Area']

# ----------------- Prediction Function -----------------
def predict_loan(Gender, Married, Dependents, Education, Self_Employed,
                 ApplicantIncome, CoapplicantIncome, LoanAmount, Loan_Amount_Term,
                 Credit_History, Property_Area):

    # Build input DataFrame
    input_data = pd.DataFrame([{
        "Gender": Gender,
        "Married": Married,
        "Dependents": Dependents,
        "Education": Education,
        "Self_Employed": Self_Employed,
        "ApplicantIncome": ApplicantIncome,
        "CoapplicantIncome": CoapplicantIncome,
        "LoanAmount": LoanAmount,
        "Loan_Amount_Term": Loan_Amount_Term,
        "Credit_History": Credit_History,
        "Property_Area": Property_Area
    }])

    # Encode categorical columns
    for col in categorical_cols:
        if col in input_data.columns:
            mapping = category_maps.get(col, {})
            input_data[col] = input_data[col].map(mapping).fillna(-1).astype(int)

    # Scale numerical columns
    input_data[numerical_cols] = scaler.transform(input_data[numerical_cols])

    # Predict
    pred = model.predict(input_data)[0]
    return "Loan Approved ✅" if pred == 1 else "Loan Rejected ❌"

# ----------------- Gradio Interface -----------------
demo = gr.Interface(
    fn=predict_loan,
    inputs=[
        gr.Dropdown(list(category_maps['Gender'].keys()), label="Gender"),
        gr.Dropdown(list(category_maps['Married'].keys()), label="Married"),
        gr.Dropdown(list(category_maps['Dependents'].keys()), label="Dependents"),
        gr.Dropdown(list(category_maps['Education'].keys()), label="Education"),
        gr.Dropdown(list(category_maps['Self_Employed'].keys()), label="Self Employed"),
        gr.Number(label="Applicant Income"),
        gr.Number(label="Coapplicant Income"),
        gr.Number(label="Loan Amount"),
        gr.Number(label="Loan Amount Term"),
        gr.Number(label="Credit_History"),
        gr.Dropdown(list(category_maps['Property_Area'].keys()), label="Property Area")
    ],
    outputs=gr.Textbox(label="Loan Status Prediction"),
    title="Loan Approval Prediction",
    description="Predict whether a loan will be approved or rejected using the best ML model."
)

demo.launch()
