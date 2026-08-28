# 🛡️ UPI Fraud Detection System

A machine-learning based prototype for detecting potentially fraudulent UPI transactions and assigning a risk level.

## 🚀 Project Overview

This project uses machine learning to analyze transaction and behavioral features and estimate the probability that a UPI transaction is fraudulent.

The system provides:

- Fraud probability
- Risk level
- Transaction decision
- Suspicious risk factors

## 🧠 Machine Learning

Several classification models were explored during development:

- Logistic Regression
- Random Forest
- XGBoost

Random Forest produced the strongest results on the original credit-card fraud dataset.

For the UPI prototype, a Random Forest model was trained using synthetically generated transaction data.

## 📊 Features

The UPI prototype uses features such as:

- Transaction amount
- Transaction hour
- Sender age
- Receiver age
- Account age
- Device change
- Location change
- Failed attempts
- Transactions in the last 10 minutes
- Average transaction amount
- Amount ratio
- New account indicator

## ⚙️ Fraud Detection Pipeline

```text
Transaction Input
       ↓
Feature Engineering
       ↓
Random Forest Model
       ↓
Fraud Probability
       ↓
Risk Classification
       ↓
Transaction Decision
| Fraud Probability | Risk Level | Decision                |
| ----------------- | ---------- | ----------------------- |
| < 20%             | LOW        | Approve                 |
| 20% – 39.99%      | MEDIUM     | Additional Verification |
| ≥ 40%             | HIGH       | Block / Manual Review   |
🖥️ Application

The project includes a Streamlit web application where users can enter transaction details and receive a fraud-risk assessment.

Run the application with:streamlit run app.py
Project Structure
UPI-Fraud-Detection/
│
├── app.py
├── upi_fraud_model.pkl
├── requirements.txt
├── README.md
└── notebooks/
    └── UPI_Fraud_Detection.ipynbeamlit run app.py
📦 Installation

Clone the repository and install the dependencies:
pip install -r requirements.txt
⚠️ Important Limitation

The UPI transaction dataset used in this prototype is synthetically generated for educational and demonstration purposes.

The reported model performance should therefore not be interpreted as real-world UPI fraud detection performance.

A production system would require real transaction data, proper privacy controls, extensive validation, monitoring, and additional security mechanisms.

🔮 Future Improvements

Possible future improvements include:

Real UPI transaction data
User transaction history
Device fingerprinting
Location/velocity analysis
Real-time fraud detection API
SHAP-based model explanations
Model monitoring and retraining
Database integration
Cloud deployment
Authentication and access control
👨‍💻 Technologies Used
Python
Pandas
NumPy
Scikit-learn
Random Forest
XGBoost
Joblib
Streamlit
