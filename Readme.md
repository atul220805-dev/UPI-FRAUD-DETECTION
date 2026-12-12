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
Fraud Detection under Class Imbalance (+ UPI Prototype)

A comparison of five ways to detect rare fraud, tested with a careful evaluation setup (validation-tuned thresholds, time-based and random splits, repeated seeds) instead of a single lucky train/test split.

A Streamlit UPI fraud-scoring prototype is also part of this project. It uses synthetic data, so its scores do not represent real-world performance (see Limitations).

Dataset
Kaggle "Credit Card Fraud Detection" (ULB), file creditcard.csv
284,807 transactions, about 0.17% fraud
Features used: V1-V28 and Amount. Time is used only to order rows for the time-based split, not as a feature.
Methods compared
Model	How imbalance is handled
Logistic Regression	class weights (balanced)
Random Forest	class weights (balanced per tree)
XGBoost	scale_pos_weight
Random Forest + SMOTE	synthetic oversampling of fraud, applied to training data only
Isolation Forest	unsupervised: never sees the fraud labels
Evaluation protocol
Three-way split: 60% train, 20% validation, 20% test.
Threshold tuning: the decision threshold is chosen on the validation set only (best F1), then applied unchanged to the test set. Test data is never used to tune anything.
Two split styles:
time: train on the oldest transactions and test on the newest (like predicting the future)
random: stratified random split (keeps the fraud rate equal in each part)
Metrics: PR-AUC (main metric for rare events), plus precision, recall and F1 at the tuned threshold. Accuracy is not reported because predicting "no fraud" every time scores about 99.8%.
Repeats: 2 random seeds, reported as mean +/- std. Random Forest and XGBoost use the seed for their own randomness; the random split also changes with the seed.
Random Forest models use 50 trees in the reported run.
Results (test set, mean +/- std over 2 seeds)

Time-based split (about 75 fraud cases in the test set)

Model	PR-AUC	Precision	Recall	F1
Logistic Regression	0.744 +/- 0.000	0.926 +/- 0.000	0.667 +/- 0.000	0.775 +/- 0.000
Random Forest	0.797 +/- 0.015	0.911 +/- 0.029	0.747 +/- 0.019	0.821 +/- 0.001
Random Forest + SMOTE	0.820 +/- 0.002	0.928 +/- 0.010	0.773 +/- 0.000	0.844 +/- 0.004
XGBoost	0.793 +/- 0.000	0.940 +/- 0.000	0.627 +/- 0.000	0.752 +/- 0.000
Isolation Forest	0.042 +/- 0.011	0.050 +/- 0.012	0.160 +/- 0.038	0.074 +/- 0.010

Random split (about 99 fraud cases in the test set)

Model	PR-AUC	Precision	Recall	F1
Logistic Regression	0.785 +/- 0.071	0.869 +/- 0.048	0.808 +/- 0.057	0.838 +/- 0.053
Random Forest	0.859 +/- 0.064	0.914 +/- 0.035	0.828 +/- 0.086	0.867 +/- 0.031
Random Forest + SMOTE	0.862 +/- 0.041	0.872 +/- 0.036	0.843 +/- 0.064	0.856 +/- 0.016
XGBoost	0.869 +/- 0.067	0.866 +/- 0.026	0.838 +/- 0.086	0.850 +/- 0.032
Isolation Forest	0.170 +/- 0.019	0.288 +/- 0.071	0.242 +/- 0.014	0.260 +/- 0.021

Full numbers are in results_table.md, results_summary.csv and results_raw.csv.

What the results show
Supervised models clearly beat the unsupervised one. Isolation Forest, which never sees fraud labels, is far behind (PR-AUC 0.04-0.17 vs 0.74-0.87).
Time-based testing is harder than random testing. For the tree models, PR-AUC is lower on the time split than on the random split (for example Random Forest + SMOTE: 0.82 vs 0.86). A random split mixes similar transactions from the same period into train and test, which makes results look better than a real "predict the future" setup.
The three tree models are close. On the random split, Random Forest, Random Forest + SMOTE and XGBoost differ by about 0.01 PR-AUC, which is much smaller than the seed-to-seed spread (0.04-0.07). I do not claim any one of them is best there. On the time split, Random Forest + SMOTE has the highest PR-AUC (0.820 vs 0.797 for plain Random Forest), but with this few fraud cases and only 2 seeds that gap is small.
Logistic Regression is a reasonable baseline, a few points behind the tree models.
Limitations
Small test sets. The test sets contain only about 75 (time) and 99 (random) fraud cases. One extra missed case changes recall by more than 1 percentage point, so differences of a few points are within noise.
Only 2 seeds. The std values are rough. A std of 0.000 for Logistic Regression and XGBoost on the time split does not mean they are perfectly stable: the time-split data is fixed and these models gave identical results each run. That std measures model randomness only, not variation across different data.
Features are anonymised. V1-V28 are PCA components, so results cannot be explained in terms of real transaction details.
UPI prototype uses synthetic data. Its engineered features (amount ratio, device change, location change, failed attempts, transactions in the last 10 minutes) were generated, so its scores do not represent real UPI fraud performance.
Not done yet: model explanations (SHAP), hyperparameter search, and testing on a second dataset.
How to run
bash
pip install scikit-learn xgboost imbalanced-learn pandas numpy
python fraud_experiments.py --data creditcard.csv --seeds 2 --trees 50

Options: --seeds N (number of seeds), --splits time random, --models logreg random_forest xgboost rf_smote isolation_forest, --trees N.

Outputs: results_raw.csv, results_summary.csv, results_table.md.

Files
fraud_experiments.py: the experiment pipeline
results_raw.csv, results_summary.csv, results_table.md: results
Streamlit UPI prototype: part of this project (synthetic data)
