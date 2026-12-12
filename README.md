# Customer Churn Prediction

## Project Overview

This project uses machine learning to predict whether a telecommunications customer is likely to leave the company (churn) or stay. It is an introductory classification project built with Python and Scikit-learn.

The goal is to explore customer data, prepare it for machine learning, train a Logistic Regression model, and evaluate its predictions.

## Dataset

The project uses the Telco Customer Churn dataset.

- Original records: 7,043
- Original features: 20 input columns and 1 target column
- Target variable: `Churn`
  - `Yes`: the customer left the company.
  - `No`: the customer stayed.


## Tools and Libraries

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- Jupyter Notebook

## Project Workflow

### 1. Data Loading and Exploration

Loaded the dataset with Pandas and inspected its dimensions, columns, data types, summary statistics, and sample records.

### 2. Data Cleaning

- Found 11 blank values in `TotalCharges`.
- Converted `TotalCharges` to a numeric data type.
- Removed the 11 rows with missing `TotalCharges` values.
- The cleaned dataset contained 7,032 records and 21 columns.

### 3. Exploratory Data Analysis

Explored the target distribution and several features related to churn.

Key observations:

- Approximately 26.58% of customers in the cleaned dataset had churned.
- Month-to-month contracts had a churn rate of approximately 42.71%.
- Customers who churned had an average tenure of approximately 17.98 months, compared with 37.65 months for customers who stayed.
- Customers who churned had average monthly charges of approximately 74.44, compared with 61.31 for customers who stayed.
- The Fiber optic internet category had a churn rate of approximately 41.89%.
- Customers using electronic check had a churn rate of approximately 45.29%.

These are associations observed in this dataset; they do not establish that any feature causes churn.

### 4. Data Preparation

- Removed `customerID`.
- Separated the input features (`X`) from the target (`y`).
- Split the data into training and testing sets using an 80/20 split.
- Used `stratify=y` to preserve the approximate class proportions in both sets.
- Identified 4 numerical features and 15 categorical features.
- Used `StandardScaler` for numerical features and `OneHotEncoder` for categorical features through a Scikit-learn `ColumnTransformer`.
- Fitted the preprocessing steps on the training data and applied the fitted transformations to the test data.

After preprocessing, both training and testing data contained 45 features.

### 5. Model Training

Trained a Logistic Regression classifier using the processed training data, with `max_iter=1000`.

### 6. Model Evaluation

Evaluated the model on the held-out test set of 1,407 customers.

| Metric | Result |
|---|---:|
| Accuracy | 80.38% |
| Precision — Churn Yes | 0.65 |
| Recall — Churn Yes | 0.57 |
| F1-score — Churn Yes | 0.61 |

Confusion matrix (rows are actual classes; columns are predicted classes, ordered `No`, `Yes`):

              Predicted
===========================
              | No | Yes |
---------------------------
Actual|| No  |  917 | 116 |
      || Yes | 160  | 214 |
---------------------------
The model correctly identified 214 of the 374 customers who actually churned. It missed 160 customers who churned.

## Conclusion

The Logistic Regression model achieved 80.38% accuracy on the test set and provides a useful baseline for this customer churn prediction task. However, its recall for the `Yes` class was 0.57, meaning it identified 57% of the customers who actually left and missed the remaining 43%.

For a business interested in retaining customers, identifying potential churners is important. Therefore, accuracy alone is not enough to judge this model; recall, precision, and the F1-score for the churn class should also be considered.

This project is an initial machine learning implementation, not a finished production system. Further work could compare class weighting, adjust the classification decision threshold, and test other classifiers such as Random Forest. Any improved model should be evaluated on data that was not used for training or model selection.

## How to Run

1. Clone or download this repository.
2. Install the required libraries:

   ```bash
   pip install pandas numpy matplotlib scikit-learn jupyter
   ```

3. Place `Telco-Customer-Churn.csv` in the project directory.
4. Open the Jupyter Notebook and run the cells in order.

## Repository Structure

A simple suggested structure:

```text
customer-churn-prediction/
├── README.md
├── customer_churn_prediction.ipynb
└── Telco-Customer-Churn.csv   
```

## Disclaimer

This project is for educational purposes. The results are based on one train/test split and should not be treated as evidence of real-world business performance without further validation.
