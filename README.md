# Customer Intelligence & Churn Prediction Platform

## 🚀 Live Demo

**Live Application:** [Open Live Dashboard](https://customer-intelligence-churn-prediction-tldxdnksf2kypnkf62arzb.streamlit.app/)

**GitHub Repository:** [View Source Code](https://github.com/adsulrahul2005-crypto/customer-intelligence-churn-prediction)

---

## 📌 Project Overview

Customer Intelligence & Churn Prediction Platform is a Machine Learning based application that analyzes customer data and predicts the probability of customer churn.

The project helps businesses identify customers who are likely to leave and understand customer behavior through interactive analytics and visualizations.

## 🎯 Problem Statement

Customer churn is a major challenge for subscription-based businesses. Losing customers can affect business revenue.

This project uses Machine Learning and Data Analytics to identify potential churn customers and provide useful business insights.

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- SQL
- SQLite
- Streamlit
- Plotly
- Joblib

## 🤖 Machine Learning

- Logistic Regression
- Random Forest
- Data Preprocessing
- Feature Engineering
- Model Evaluation
- Churn Probability Prediction
- Customer Risk Segmentation

## 📊 Dashboard Features

### 1. Overview
Displays overall customer statistics and key performance indicators.

### 2. Customer Analysis
Analyzes customer demographics, services and subscription patterns.

### 3. Churn Prediction
Predicts churn probability for individual customers.

### 4. Risk Analysis
Classifies customers into:
- Low Risk
- Medium Risk
- High Risk

Includes interactive risk category filtering.

### 5. Business Insights
Provides contract-wise churn analysis, internet service analysis and business recommendations.

## 📈 Model Performance

**Selected Model:** Logistic Regression

| Metric | Score |
|---|---:|
| Accuracy | 80.55% |
| Precision | 65.72% |
| Recall | 55.88% |
| F1 Score | 60.40% |

**Note:** These are the reported test-set results from the current project run.

## 📁 Project Structure

```text
Customer-Intelligence-Churn-Prediction/
│
├── app/
│   ├── app.py
│   └── prediction.py
│
├── data/
│   ├── Telco-Customer-Churn.csv
│   └── processed/
│
├── models/
│   ├── best_churn_model.pkl
│   └── churn_pipeline.pkl
│
├── notebooks/
│
├── src/
│   ├── data_cleaning.py
│   ├── eda_analysis.py
│   ├── feature_engineering.py
│   ├── model_training.py
│   ├── model_evaluation.py
│   ├── customer_risk_segmentation.py
│   ├── sql_analysis.py
│   └── business_insights.py
│
├── requirements.txt
└── README.md
```

## ⚙️ Installation & Setup

### 1. Clone the Repository

```bash
git clone https://github.com/adsulrahul2005-crypto/customer-intelligence-churn-prediction.git
```

### 2. Navigate to Project Folder

```bash
cd customer-intelligence-churn-prediction
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run Streamlit Application

```bash
python -m streamlit run app/app.py
```

## 📂 Dataset

**IBM Telco Customer Churn Dataset**

The dataset contains customer information, subscription details, service usage and churn status.

## ⚠️ Disclaimer

This project is developed for educational and portfolio purposes. Risk categories are based on demonstration probability thresholds and require business validation before real-world use.

## 👨‍💻 Author

**Rahul Adsul**

Aspiring Data Analyst | Machine Learning Enthusiast

**GitHub:** [adsulrahul2005-crypto](https://github.com/adsulrahul2005-crypto)

---

⭐ If you find this project useful, consider giving it a star!
