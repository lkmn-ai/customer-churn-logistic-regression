# customer-churn-logistic-regression

````markdown
# Customer Churn Prediction using Logistic Regression

## 📌 Project Overview

Customer churn is a major business problem for subscription-based companies. Identifying customers who are likely to churn allows a company to take proactive retention actions.

This project builds an end-to-end **Machine Learning classification system using Logistic Regression** to predict whether a telecom customer will churn.

The project covers the complete ML workflow:

- Data understanding
- Exploratory Data Analysis (EDA)
- Data quality analysis
- Missing-value analysis
- Feature selection
- Train/Test splitting
- Feature preprocessing
- Logistic Regression
- Model evaluation
- ROC-AUC analysis
- Hyperparameter tuning using GridSearchCV
- Hyperparameter tuning using RandomizedSearchCV
- Final model selection

---

# 🎯 Business Problem

The objective is to predict:

> **Will a customer churn?**

This is a **binary classification problem**.

### Target Variable

`Churn Label`

| Value | Meaning |
|---|---|
| `No` | Customer did not churn |
| `Yes` | Customer churned |

The dataset contains **7,043 customers**.

Target distribution:

| Churn | Count | Percentage |
|---|---:|---:|
| No | 5,174 | 73.46% |
| Yes | 1,869 | 26.54% |

The target is therefore moderately imbalanced, which is why metrics such as Precision, Recall, F1-score and ROC-AUC were considered in addition to Accuracy.

---

# 🗂️ Dataset

The project uses a telecom customer churn dataset containing customer demographic, service, contract, billing and customer-experience information.

### Dataset Size

```text
Rows:    7,043
Columns: 50
````

The original dataset contains information such as:

* Customer demographics
* Dependents
* Tenure
* Phone services
* Internet services
* Additional services
* Contract type
* Payment method
* Monthly charges
* Total charges
* Satisfaction score
* Customer lifetime value
* Churn information

---

# 🔍 Exploratory Data Analysis

EDA was performed before model development to understand the dataset and identify useful predictive variables.

## Target Distribution

The dataset contains:

```text
Non-Churned Customers: 73.46%
Churned Customers:     26.54%
```

This indicates that churn is not equally distributed across the two classes.

---

# 📊 Categorical Feature Analysis

Several categorical features showed meaningful differences in churn rates.

## Contract

| Contract       | Churn Rate |
| -------------- | ---------: |
| Month-to-Month |     45.84% |
| One Year       |     10.71% |
| Two Year       |      2.55% |

Month-to-month customers have substantially higher churn compared with customers on one-year or two-year contracts.

---

## Internet Service

| Internet Service | Churn Rate |
| ---------------- | ---------: |
| No               |      7.41% |
| Yes              |     31.83% |

Customers with internet service showed a higher churn rate.

---

## Internet Type

| Internet Type | Churn Rate |
| ------------- | ---------: |
| DSL           |     18.60% |
| Cable         |     25.70% |
| Fiber Optic   |     40.70% |

Fiber Optic customers showed a substantially higher churn rate in this dataset.

---

## Senior Citizen

| Senior Citizen | Churn Rate |
| -------------- | ---------: |
| No             |     23.61% |
| Yes            |     41.68% |

Senior citizens showed a higher churn rate.

---

## Dependents

| Dependents | Churn Rate |
| ---------- | ---------: |
| No         |     32.60% |
| Yes        |      6.50% |

Customers without dependents showed substantially higher churn.

---

## Offer

The offer category also showed substantial differences:

| Offer   | Churn Rate |
| ------- | ---------: |
| Offer A |      6.70% |
| Offer B |     12.30% |
| Offer C |     22.90% |
| Offer D |     26.70% |
| Offer E |     52.90% |

Offer E customers showed the highest churn rate among the offer categories.

---

# 📈 Numerical Feature Analysis

Numerical features were analyzed using statistical summaries, distributions and correlation with the binary churn target.

Some important observations included:

### Satisfaction Score

Churned customers had substantially lower satisfaction scores.

Correlation with churn:

```text
-0.7546
```

This was one of the strongest relationships observed during EDA.

---

### Tenure

Churned customers generally had lower tenure.

Correlation with churn:

```text
-0.3529
```

This suggests that customers with shorter tenure were more likely to churn.

---

### Number of Referrals

Correlation with churn:

```text
-0.2865
```

Customers with more referrals generally showed lower churn.

---

### Monthly Charge

Correlation with churn:

```text
+0.1934
```

Higher monthly charges showed a positive association with churn.

---

# 🔎 Correlation Analysis

Numerical features were compared with the binary churn target.

Important relationships included:

| Feature                     | Correlation with Churn |
| --------------------------- | ---------------------: |
| Satisfaction Score          |                -0.7546 |
| Tenure in Months            |                -0.3529 |
| Number of Referrals         |                -0.2865 |
| Total Long Distance Charges |                -0.2238 |
| Total Revenue               |                -0.2230 |
| Number of Dependents        |                -0.2188 |
| Total Charges               |                -0.1985 |
| Monthly Charge              |                +0.1934 |
| Age                         |                +0.1158 |

Correlation was used as one EDA signal and was not used as the only criterion for feature selection.

---

# 🧹 Data Quality Analysis

The following checks were performed:

* Dataset shape
* Data types
* Missing values
* Duplicate records
* Constant columns
* Potential outliers
* Target distribution
* Feature relationships
* Potential data leakage

No duplicate rows were identified.

---

# 🕳️ Missing Value Analysis

Missing values were investigated based on their meaning rather than blindly imputing them.

## Internet Type

`Internet Type` contained missing values because customers without internet service naturally do not have an internet type.

Example:

```text
Internet Service = No
        ↓
Internet Type = NaN
```

This represents **structural missingness** rather than necessarily corrupted data.

---

## Offer

`Offer` contained a substantial number of missing values.

The missing category was retained as part of the preprocessing strategy rather than removing thousands of customer records.

---

# 🚨 Data Leakage Analysis

Several columns from the original dataset were excluded because they contain information that would not be appropriate for predicting churn.

The following were excluded:

```text
Customer Status
Churn Score
Churn Category
Churn Reason
```

For example:

`Customer Status` directly indicates whether a customer has churned, stayed or joined.

Using such information would result in **data leakage**.

---

# 🗑️ Excluded Features

The following features were excluded from the modeling dataset:

```text
Customer ID
Country
State
City
Zip Code
Quarter
Customer Status
Churn Score
Churn Category
Churn Reason
```

### Reasons

| Feature         | Reason                                                      |
| --------------- | ----------------------------------------------------------- |
| Customer ID     | Identifier                                                  |
| Country         | Constant value                                              |
| State           | Constant value                                              |
| City            | High-cardinality geographic feature                         |
| Zip Code        | Geographic identifier, not a meaningful continuous variable |
| Quarter         | Constant value                                              |
| Customer Status | Data leakage                                                |
| Churn Score     | Potential leakage / outcome-derived information             |
| Churn Category  | Data leakage                                                |
| Churn Reason    | Data leakage                                                |

---

# 🎯 Selected Features

The initial modeling dataset contains **29 features**.

## Numerical Features

```text
Age
Number of Dependents
Number of Referrals
Tenure in Months
Avg Monthly Long Distance Charges
Avg Monthly GB Download
Monthly Charge
Total Charges
Satisfaction Score
```

## Categorical Features

```text
Senior Citizen
Married
Dependents
Referred a Friend
Phone Service
Multiple Lines
Internet Service
Internet Type
Online Security
Online Backup
Device Protection Plan
Premium Tech Support
Streaming TV
Streaming Movies
Streaming Music
Unlimited Data
Contract
Paperless Billing
Payment Method
Offer
```

---

# ✂️ Train/Test Split

The dataset was split into:

```text
80% → Training
20% → Testing
```

A fixed random state was used:

```python
random_state=42
```

Because the target is imbalanced, stratified splitting was used:

```python
stratify=y
```

This preserved approximately the same churn distribution in both datasets.

### Training Distribution

```text
No  → 73.46%
Yes → 26.54%
```

### Test Distribution

```text
No  → 73.46%
Yes → 26.54%
```

---

# ⚙️ Feature Preprocessing

The project uses a `ColumnTransformer` to apply different preprocessing techniques to numerical and categorical features.

## Numerical Pipeline

```text
Numerical Features
        ↓
SimpleImputer
        ↓
StandardScaler
```

Median imputation was used for numerical missing values.

Standardization was applied so that numerical variables operate on comparable scales.

---

## Categorical Pipeline

```text
Categorical Features
        ↓
SimpleImputer
        ↓
OneHotEncoder
```

Categorical missing values were handled using the most frequent category.

One-hot encoding converts categorical values into numerical binary features.

For example:

```text
Contract

Month-to-Month
One Year
Two Year
```

becomes multiple numerical columns.

---

# 🏗️ ML Pipeline Architecture

The preprocessing and model were combined into a single Scikit-learn Pipeline.

```text
Raw Customer Data
        │
        ▼
   ColumnTransformer
        │
        ├── Numerical
        │      ↓
        │   Imputer
        │      ↓
        │   Scaler
        │
        └── Categorical
               ↓
            Imputer
               ↓
         One-Hot Encoder
        │
        ▼
Feature Matrix
        │
        ▼
Logistic Regression
        │
        ▼
Churn Prediction
```

This approach ensures that the same preprocessing logic is applied consistently during training and prediction.

It also prevents preprocessing leakage from the test set.

---

# 🤖 Model

## Logistic Regression

Logistic Regression was selected because the problem is a binary classification task:

```text
Churn = Yes / No
```

The model produces a probability of churn.

For example:

```text
0.12 → Low churn probability
0.51 → Predicted churn
0.87 → High churn probability
```

The default classification threshold of `0.5` was used for the baseline classification results.

---

# 📏 Model Evaluation

The model was evaluated using:

* Accuracy
* Precision
* Recall
* F1-score
* Confusion Matrix
* ROC-AUC
* ROC Curve

---

# 📊 Baseline Logistic Regression Results

The baseline model achieved:

| Metric          |      Result |
| --------------- | ----------: |
| Accuracy        |  **96.31%** |
| Churn Precision |     **96%** |
| Churn Recall    |     **90%** |
| Churn F1-score  |     **93%** |
| ROC-AUC         | **0.99199** |

---

# 🔲 Confusion Matrix

The baseline confusion matrix was:

```text
[[1021   14]
 [  38  336]]
```

Represented as:

```text
                 Predicted
                 No      Yes

Actual No       1021     14
Actual Yes        38    336
```

### Interpretation

```text
True Negative  = 1021
False Positive = 14
False Negative = 38
True Positive  = 336
```

Therefore:

* 1,021 non-churn customers were correctly identified.
* 14 non-churn customers were incorrectly classified as churn.
* 38 actual churners were missed.
* 336 actual churners were correctly identified.

The model successfully identified approximately **90% of actual churners**.

---

# 📈 ROC-AUC

The baseline model achieved:

```text
ROC-AUC = 0.99199
```

ROC-AUC measures how well the model separates/ranks churners versus non-churners across different classification thresholds.

The ROC curve was also plotted to visualize this behavior.

A value close to `1.0` indicates excellent separation between the two classes.

---

# 🔧 Hyperparameter Tuning

Two hyperparameter search approaches were explored.

## 1. GridSearchCV

The Logistic Regression regularization parameter `C` was tested using:

```text
0.01
0.1
1
10
100
```

The search used:

```text
5-fold cross-validation
```

with:

```text
scoring = ROC-AUC
```

### Result

```text
Best C = 100
Best CV ROC-AUC = 0.99267
```

The tuned model was then evaluated on the untouched test set.

```text
Test ROC-AUC = 0.99215
Test Accuracy = 96.24%
```

The improvement over the baseline was very small.

---

# 🎲 RandomizedSearchCV

RandomizedSearchCV was also performed using a range of possible `C` values.

The search was evaluated using:

```text
5-fold cross-validation
```

and:

```text
scoring = ROC-AUC
```

The resulting model achieved:

```text
Test Accuracy = 96.24%
Churn Precision = 95%
Churn Recall = 90%
Churn F1 = 93%
Test ROC-AUC = 0.99218
```

---

# 🏆 Final Model Comparison

| Model                        |   Accuracy | Churn Precision | Churn Recall | Churn F1 |     ROC-AUC |
| ---------------------------- | ---------: | --------------: | -----------: | -------: | ----------: |
| Baseline Logistic Regression | **96.31%** |         **96%** |          90% |      93% |     0.99199 |
| GridSearchCV                 |     96.24% |             95% |          90% |      93% |     0.99215 |
| RandomizedSearchCV           |     96.24% |             95% |          90% |      93% | **0.99218** |

---

# 🏁 Final Model Selection

RandomizedSearchCV produced the highest test ROC-AUC:

```text
0.99218
```

However, the improvement compared with the baseline model was extremely small.

Therefore, the main conclusion from hyperparameter tuning is:

> Hyperparameter tuning produced only marginal improvement over the baseline Logistic Regression model.

This demonstrates an important ML principle:

> **A more complex tuning process does not necessarily produce a meaningfully better model.**

The baseline model was already performing very strongly.

---

# 💡 Key Machine Learning Learnings

This project helped demonstrate the complete workflow of a binary classification problem.

### 1. EDA before modeling

Understanding the data and target distribution is essential before training a model.

### 2. Correlation is not the only feature-selection method

A feature with low linear correlation can still contain useful information for a classification model.

### 3. Missing values need context

Not every missing value represents bad data.

Some missing values represent structural conditions.

### 4. Data leakage must be prevented

Features that contain information derived from the target should not be used for prediction.

### 5. Categorical variables require encoding

Logistic Regression requires numerical input, so categorical variables were transformed using OneHotEncoder.

### 6. Numerical variables were scaled

StandardScaler was used to place numerical features on comparable scales.

### 7. Pipelines prevent preprocessing inconsistencies

Using:

```text
ColumnTransformer + Pipeline
```

ensures that the same preprocessing logic is used during training and prediction.

### 8. Accuracy isn't enough

For churn prediction, Precision, Recall, F1-score and ROC-AUC provide additional insight into model performance.

### 9. ROC-AUC evaluates ranking ability

ROC-AUC evaluates how well the model separates churners from non-churners across classification thresholds.

### 10. Hyperparameter tuning isn't guaranteed to improve performance

GridSearchCV and RandomizedSearchCV produced only marginal improvements over the baseline model.

---

# 🛠️ Technologies Used

* Python
* Pandas
* NumPy
* Matplotlib
* Scikit-learn
* Jupyter Notebook

---

# 📁 Project Structure

```text
customer-churn-logistic-regression/
│
├── data/
│   └── customer_churn.csv
│
├── notebooks/
│   └── customer_churn_logistic_regression.ipynb
│
├── src/
│   └── ...
│
├── models/
│   └── ...
│
├── requirements.txt
│
├── README.md
│
└── .gitignore
```

> The exact project structure may vary depending on how the final training and deployment files are organized.

---

# 🚀 Future Improvements

The current project focuses on Logistic Regression.

Potential future improvements include:

* Threshold optimization based on business cost
* Additional feature engineering
* Cross-model comparison with:

  * Decision Tree
  * Random Forest
  * Gradient Boosting
  * XGBoost
* Class-weight optimization
* Calibration analysis
* Model explainability
* FastAPI deployment
* Dockerization
* Cloud deployment
* Production monitoring

These improvements were intentionally kept outside the scope of the current project to maintain focus on understanding the complete Logistic Regression workflow.

---

# 🎯 Conclusion

This project demonstrates an end-to-end **Customer Churn Prediction system using Logistic Regression**.

The final experiments showed that Logistic Regression can achieve very strong predictive performance on this dataset, with a test ROC-AUC of approximately:

```text
0.992
```

and approximately:

```text
96% Accuracy
90% Churn Recall
96% Churn Precision
93% Churn F1-score
```

The project also demonstrates that model development is not simply about achieving the highest metric.

A good ML workflow requires:

```text
Business Understanding
        ↓
Data Understanding
        ↓
EDA
        ↓
Feature Selection
        ↓
Train/Test Split
        ↓
Preprocessing
        ↓
Model Training
        ↓
Evaluation
        ↓
Hyperparameter Tuning
        ↓
Final Model Selection
```

The final result is a reproducible Logistic Regression classification pipeline that can serve as a foundation for future deployment and productionization.

```

