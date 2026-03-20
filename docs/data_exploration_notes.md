Exploratory Data Analysis (EDA) Documentation

Dataset: Heart Disease Cleveland

1. Dataset Shape and Size

The dataset contains approximately 303 patient records and 14 columns (13 input features and 1 target variable).

Rows (Samples): 303

Columns (Features + Target): 14

This is considered a relatively small dataset. Because of its limited size:

There is a risk of overfitting.

Proper validation techniques such as train-test split or cross-validation are important.

2. Missing Values Findings

Using:

df.isnull().sum()

The dataset was checked for missing values.

If no missing values are found → The dataset is clean and ready for modeling.

If missing values exist (commonly in features like ca or thal in some versions), they must be handled carefully.

Possible handling strategies:

Mean/median imputation for numerical features.

Mode imputation for categorical features.

Avoid blindly dropping rows, especially in medical datasets, because it may distort the data distribution.

3. Class Balance Findings

Using:

df['target'].value_counts()

The distribution of the target variable was analyzed.

In this dataset:

One class represents patients with heart disease.

The other class represents healthy patients.

The dataset is relatively balanced, though slight imbalance may exist.

Important Note:

Accuracy alone is not sufficient for medical diagnosis systems.
For example, if out of 100 patients only 10 are sick and the model predicts all as healthy, accuracy would be 90%, yet
the model completely fails clinically.

Therefore, evaluation metrics such as:

Recall (especially for the positive/sick class)

Precision

F1-score

Confusion Matrix

are essential.

In this project, minimizing false negatives (predicting a sick patient as healthy) is especially critical because it can
lead to catastrophic medical consequences.

4. Categorical vs Numerical Columns
   Numerical Features

These contain measurable quantities:

age

trestbps (resting blood pressure)

chol (cholesterol level)

thalach (maximum heart rate achieved)

oldpeak (ST depression)

ca (number of major vessels)

These features may require normalization or scaling.

Categorical Features (Encoded as Numbers)

Although stored as integers, these represent categories:

sex

cp (chest pain type)

fbs (fasting blood sugar)

restecg

exang

slope

thal

These should be treated as categorical variables.
Some models may require one-hot encoding depending on the algorithm used.

5. Columns That Need Normalization

Normalization is important for algorithms sensitive to feature scale (e.g., Logistic Regression, SVM, KNN, Neural
Networks).

Features that should be normalized:

age

trestbps

chol

thalach

oldpeak

Reason:
These features are on different scales (for example, cholesterol values can be in the hundreds, while oldpeak is
typically small). Without scaling, models may give more importance to larger magnitude features.

Categorical features should not be normalized.

6. Concerns and Questions for Later Stages

Is the dataset fully clean (no hidden missing values such as '?')?

Is the class distribution slightly imbalanced, requiring threshold tuning?

Should threshold adjustment (e.g., 0.3 instead of 0.5) be used to reduce false negatives?

Which evaluation metric should be prioritized? (Recall for the positive class is critical.)

Is feature engineering needed?

Should cross-validation be used due to small dataset size?