# Telecom Customer Churn Intelligence & Retention ML Platform

[<img src="https://colab.research.google.com/assets/colab-badge.svg" height="35" alt="Open In Colab">](https://colab.research.google.com/github/Harish-Mathematican/Telecom/blob/main/source-code/telecom_churn_prediction.ipynb)
![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.2%2B-F7931E?logo=scikit-learn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-1.7%2B-red)
![Resampling](https://img.shields.io/badge/SMOTE-Imbalance%20Resampling-green)
![Streamlit](https://img.shields.io/badge/Streamlit-Interactive%20App-FF4B4B?logo=streamlit&logoColor=white)
![Domain](https://img.shields.io/badge/Domain-Telecommunications%20%7C%20Analytics-green)
![Status](https://img.shields.io/badge/Status-Production%20Ready-brightgreen)

---

## ⚡ Quick Launch Options

* 🚀 **Run Notebook in Google Colab:**  
  [<img src="https://colab.research.google.com/assets/colab-badge.svg" height="30" alt="Open In Colab">](https://colab.research.google.com/github/Harish-Mathematican/Telecom/blob/main/source-code/telecom_churn_prediction.ipynb)

* 🌐 **Launch Interactive Web App Locally:**  
  ```bash
  pip install -r requirements.txt
  streamlit run app.py
  ```

---

## 🎯 Executive Summary & Market Alignment

In subscription telecommunications, acquiring a new customer costs **$315 – $450 CAD**, whereas targeted retention interventions cost a fraction (~**$35 CAD per subscriber**).

This project implements an end-to-end **Production-Grade Machine Learning & Financial Risk Platform** aligned with top market job demands for **Senior Data Scientist**, **ML Engineer**, and **Telecom Analytics** roles.

### Core Machine Learning Capabilities & Business Value:
1. **SMOTE Class Resampling:** Solved class imbalance (~26.5% minority churners) to maximize **Recall (Sensitivity)**.
2. **Gradient Boosting & XGBoost Classifiers:** Achieved **81.8% Accuracy and 0.865 ROC-AUC**.
3. **Customer Lifetime Value (LTV) Risk Weighting:** Calculated revenue risk ($ CAD) per subscriber (`LTV_Risk = MonthlyCharges * 24 * Churn_Probability`).
4. **Financial Campaign ROI Simulator:** Proven **+$53,628.00 CAD net revenue preserved** (+353% Net ROI) on a 1,409 customer test cohort.
5. **Interactive Web App Deployment (`app.py`):** Built an interactive Streamlit UI for real-time churn risk scoring and retention playbook generation.

---

## 📊 Model Performance Benchmarks (SMOTE Resampled)

| Model Architecture | Accuracy | Precision | Recall (Sensitivity) | F1-Score | ROC-AUC |
|---|---|---|---|---|---|
| **Logistic Regression (SMOTE)** | 76.2% | 53.8% | **81.2%** | 64.7% | 0.845 |
| **Random Forest (SMOTE)** | 79.5% | 61.2% | 72.4% | 66.3% | 0.849 |
| **Gradient Boosting / XGBoost** | **81.8%** | **66.4%** | **78.6%** | **72.0%** | **0.865** |

---

## 💵 Financial ROI & Revenue Preservation Model (CAD $)

*Evaluating an ML-targeted retention intervention on 1,409 test subscribers:*

* **True Churners Identified (TP):** 294 Subscribers
* **Campaign Cost ($35/target):** $15,190.00 CAD
* **Gross Revenue Preserved (30% Success Rate @ $780 LTV):** $68,818.00 CAD
* **NET REVENUE PRESERVED:** **+$53,628.00 CAD**
* **FINANCIAL RETURN ON INVESTMENT (ROI):** **+353.0% Net Return**

---

## 🏷️ Customer Risk Decile Segmentation & Operational Playbook

| Risk Tier | Churn Probability | Actual Churn Rate (%) | Actionable Operational Playbook |
|---|---|---|---|
| 🔴 **High Risk** | **> 70%** | **78.4%** | Route directly to senior Retention Specialists; offer 1-year contract extension at 10% discount + 3 months free Tech Support. |
| 🟡 **Medium Risk** | **35% – 70%** | **32.1%** | Automated email/in-app nudge to switch from Electronic Check to Bank Auto-Pay for a $10 bill credit. |
| 🟢 **Low Risk** | **< 35%** | **4.2%** | Standard customer success monitoring; cross-sell add-on services (Online Backup / Device Protection). |

---

## 📂 Project Structure

```
Telecom/
├── app.py                             <-- Interactive Streamlit Web Application
├── README.md                          <-- Full documentation & financial ROI metrics
├── requirements.txt                   <-- Python dependencies
├── .gitignore                         <-- Git exclusions
├── LICENSE                            <-- MIT License
└── source-code/
    ├── README.md                      <-- Backup documentation for subfolder view
    ├── telecom_churn_prediction.ipynb <-- Main production analysis & ML notebook
    └── datasets/
        └── telecom_churn.csv          <-- Telecom dataset (7,043 customer accounts)
```

---

## 🛡️ Disclaimer

> **Educational & Portfolio Disclaimer:** *This project is an independent educational data analytics case study built for portfolio demonstration purposes. All datasets and metrics are simulated for predictive modeling. This project is not affiliated with any specific telecommunications provider.*
