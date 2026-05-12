# Customer Churn Prediction in E-Commerce
### A Comparative Evaluation of Machine Learning Models

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![Scikit-learn](https://img.shields.io/badge/scikit--learn-1.0+-orange.svg)
![Status](https://img.shields.io/badge/Status-Complete-green.svg)

---

## Overview

Customer churn — when users stop purchasing from a business — is one of the most costly challenges in e-commerce. Retaining an existing customer is estimated to be five to seven times cheaper than acquiring a new one, making early churn detection a strategic priority.

This project builds and compares two supervised machine learning models — **Logistic Regression** and **Decision Tree Classifier** — to predict customer churn using real e-commerce behavioural data. The focus is not only on predictive accuracy but also on **model interpretability** and **practical business applicability**.

This research was conducted as part of an MSc in Data Science dissertation at the University of East London (2026).

---

## Business Problem

> *Can we identify customers likely to churn before they leave — and do so using models that business stakeholders can actually understand and trust?*

Many churn studies use complex black-box models that achieve high accuracy but are difficult to explain. This project deliberately focuses on **interpretable models**, demonstrating that transparency and strong performance are not mutually exclusive.

---

## Dataset

**Source:** [Retail Rocket E-Commerce Churn Dataset](https://www.kaggle.com/datasets/fridrichmrtn/e-commerce-churn-dataset-retail-rocket) — Kaggle

| Property | Value |
|---|---|
| Records | 2,722 customers |
| Features | 228 predictor variables |
| Target Variable | `target_event` (1 = Churned, 0 = Retained) |
| Class Distribution | ~89.8% Churned / ~10.2% Retained |

Features capture behavioural and transactional patterns including purchase frequency, revenue, engagement recency, session activity, and product interaction events.

---

## The Class Imbalance Problem

![Class Distribution](class_distribution.png)

Nearly 90% of customers churned versus 10% retained. This is called **class imbalance** — and it matters a lot. A model that simply predicted "everyone churns" would look 89% accurate while being completely useless. This is why we use ROC-AUC, precision, and recall rather than accuracy alone.

---

## Methodology

### 1. Data Preprocessing
- Missing value treatment and data cleaning
- Feature scaling using `StandardScaler` for Logistic Regression
- Class imbalance handled via `class_weight='balanced'`
- Stratified 70/30 train-test split (1,905 train / 817 test)

### 2. Models Built
| Model | Key Strength |
|---|---|
| Logistic Regression | Interpretability, stable probability estimates |
| Decision Tree Classifier | Captures nonlinear relationships, visual rule-based explanation |

### 3. Evaluation Metrics
- Accuracy
- Precision & Recall
- F1-Score
- **ROC-AUC** (primary metric)
- Confusion Matrix

---

## Results

![Model Comparison](model_comparison.png)

| Metric | Logistic Regression | Decision Tree |
|---|---|---|
| Accuracy | 99.9% | 100% |
| ROC-AUC | 1.000 | 1.000 |

Both models achieved near-perfect performance on this dataset, demonstrating that well-engineered behavioural features can make churn highly predictable using even simple, interpretable models.

---

## Logistic Regression

![Logistic Regression Results](logistic_regression_results.png)

- Confusion matrix shows only 1 misclassification out of 817 test customers
- ROC-AUC of 1.000 — perfect discrimination between churned and retained customers
- Strong probabilistic output suitable for churn risk scoring systems

---

## Decision Tree

![Decision Tree Results](decision_tree_results.png)

- Zero misclassifications on the test set
- Rule-based structure makes it easy for non-technical teams to understand churn drivers
- Provides explicit feature importance rankings

---

## What Drives Churn?

![Feature Importance](feature_importance.png)

The Decision Tree identified **target_revenue** as the single most powerful churn predictor — a customer who generates zero revenue in the target period has almost certainly churned. Supporting features include:

- `customer_value_month_ma3` — 3-month moving average of customer value
- `haspurchase_min` — whether the customer made any purchase at all
- `time_to_purchase_min` — time taken from browsing to buying
- `cart_revenue_min` — minimum cart revenue across sessions

**Business insight:** Revenue drop is the earliest and strongest signal of churn. Businesses should monitor customers showing declining revenue trends and intervene before disengagement becomes permanent.

---

## Key Takeaways

- **Simple models can be powerful.** Both Logistic Regression and Decision Tree achieved perfect AUC without needing complex deep learning or ensemble methods.
- **Accuracy is misleading on imbalanced data.** Always evaluate with precision, recall, and ROC-AUC.
- **Interpretability has real business value.** A model whose decisions can be explained is far more likely to be trusted and adopted by business teams.
- **Revenue behaviour is the clearest churn signal** in e-commerce — more than session length, browsing frequency, or time of day.

---

## Project Structure

```
customer-churn-prediction/
│
├── Churn_Prediction.ipynb          # Full analysis notebook
├── class_distribution.png          # Class imbalance visualisation
├── logistic_regression_results.png # Confusion matrix + ROC curve
├── decision_tree_results.png       # Confusion matrix + ROC curve
├── feature_importance.png          # Top churn predictors
├── model_comparison.png            # Side by side model summary
└── README.md
```

> **Note:** The dataset is not included due to file size. Download it directly from [Kaggle](https://www.kaggle.com/datasets/fridrichmrtn/e-commerce-churn-dataset-retail-rocket) and place it in the same folder as the notebook.

---

## How to Run

```bash
# 1. Clone the repository
git clone https://github.com/Mus-Sly/customer-churn-prediction.git
cd customer-churn-prediction

# 2. Install dependencies
pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn

# 3. Download the dataset from Kaggle and place it in the project folder

# 4. Launch Jupyter Notebook
jupyter notebook Churn_Prediction.ipynb
```

---

## Technologies Used

- **Python** — core language
- **Pandas & NumPy** — data manipulation
- **Scikit-learn** — model building and evaluation
- **Matplotlib & Seaborn** — visualisation

---

## Author

**Musaazi Sylvester**
MSc Data Science — University of East London (2026)

🔗 [GitHub](https://github.com/Mus-Sly) | 📧 musaazi.sylvester@gmail.com | 🔗 www.linkedin.com/in/musaazi-sylvester-1a89a4182

---

## Academic Context

This project was submitted as a dissertation in partial fulfilment of the requirements for the degree of Master of Science in Data Science at the University of East London, February 2026.
