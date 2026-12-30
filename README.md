##  Live Demo LINK !!

**Loan Approval Prediction Dashboard**

Access the deployed application here:

👉 [Open Live Dashboard](https://loan-approval-prediction-1-ak05.onrender.com/)

**Deployment Platform:** Render

**GitHub Repository:** [Loan Approval Prediction](https://github.com/Prabhavathi-Ai/loan-approval-prediction)


# Loan Approval Prediction System

### Building a Machine Learning Model to Predict Loan Approval

## About the Project

I developed this project to explore how Machine Learning can be used in the financial sector, particularly in the loan approval process.

When someone applies for a loan, several factors are considered before making a decision. These include annual income, credit score, loan amount, repayment period, and the applicant's financial assets.

My goal was to build a system that could learn patterns from historical loan application data and use those patterns to predict whether a new application is likely to be approved or rejected.

Rather than stopping at model development, I wanted to take the project a step further by building an interactive dashboard where users can access predictions and understand the factors behind them.

This project covers the complete workflow, from data preparation and model training to explainable AI and web application deployment.

## Understanding the Dataset

I started with an Indian Loan Approval Prediction dataset containing 4,269 records and 13 columns.

The dataset included information about applicants, such as:

- Number of dependents
- Education and employment status
- Annual income
- Requested loan amount
- Loan repayment term
- CIBIL score
- Residential, commercial, luxury and bank assets
- Previous loan status

The `loan_status` column was selected as the target variable, with two possible outcomes: Approved and Rejected.

## Preparing the Data

Before training the model, I focused on understanding and cleaning the dataset.

I first created a separate working copy so that the original dataset remained unchanged. I then checked for missing values, duplicate records, inconsistent categorical values, and invalid numerical entries.

One issue I identified was that the residential assets column contained 28 negative values. Since negative asset values were not valid for this dataset, I replaced them with the median of the valid values.

The calculated median was 5,700,000.

I also removed unnecessary spaces from categorical values to ensure consistent data representation.

After cleaning, the dataset retained all 4,269 records and 13 columns.

## Exploring the Data

Once the dataset was cleaned, I performed Exploratory Data Analysis to understand the distribution of loan approvals and rejections.

I analysed different applicant attributes and compared their patterns across the two loan status categories.

One of the most noticeable observations was the difference in CIBIL score distributions between approved and rejected applications.

I also explored annual income, loan amount, loan term, and asset values to understand how these features were distributed.

This stage helped me become more familiar with the dataset before moving towards model development.

## Preparing Features for Training

After completing data exploration, I prepared the input features and target variable.

I removed `loan_id` from the training features because it is used to identify an application rather than describe an applicant's financial profile.

I separated `loan_status` as the target variable and converted it into numerical labels:

- Approved: 1
- Rejected: 0

The Education and Self Employed columns contained categorical values, so I applied One-Hot Encoding to convert them into numerical features.

Finally, I obtained 11 input features for training the model.

## Training the Machine Learning Model

For classification, I selected the Random Forest Classifier from Scikit-learn.

I chose Random Forest because it combines predictions from multiple decision trees and can identify relationships between different input features.

I divided the dataset into training and testing sets using an 80:20 split. I also enabled stratification to maintain the class distribution in both sets.

The model was configured with 100 decision trees and a random state of 42.

I trained the model using the training data and then generated predictions on the test data.

```python
from sklearn.ensemble import RandomForestClassifier

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    max_depth=None
)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)
```

## Evaluating the Model

After training, I evaluated the model using accuracy, precision, recall, F1-score, and a confusion matrix.

The model achieved an accuracy of **98.36% on the test dataset**.

The classification results were:

| Metric | Rejected | Approved |
|---|---:|---:|
| Precision | 98% | 98% |
| Recall | 97% | 99% |
| F1-score | 98% | 99% |

I also examined the confusion matrix to understand how many applications were correctly and incorrectly classified.

These results gave me an understanding of how well the model performed on the test split.

## Understanding What Influences Predictions

After evaluating the model, I wanted to understand which input features were contributing most to its predictions.

I analysed the feature importance values generated by the Random Forest model.

CIBIL Score had the highest feature importance, followed by Loan Term, Loan Amount, Annual Income, and Luxury Assets.

However, feature importance alone does not explain why a particular applicant receives a specific prediction.

To make individual predictions more understandable, I integrated SHAP into the application.

SHAP helps identify how different applicant features contribute to a particular model prediction. In the dashboard, I display the three most influential factors for an individual application.

This was an important part of the project because I wanted the application to provide more information than simply displaying an approval or rejection result.

## Building the Dashboard

Once the model was trained, I saved it as a `.pkl` file using Joblib and integrated it into a Streamlit application.

I designed the dashboard around a simple workflow so that a manager does not need to manually enter all the applicant details.

The application contains four main sections.

**Dashboard Overview**

This section provides an overall view of the dataset, including the total number of applications, approval and rejection distribution, and model performance.

**Individual Application Lookup**

The user enters a Loan ID. The application searches the existing dataset and automatically retrieves the corresponding applicant information.

The retrieved information is passed to the trained model to generate a prediction. The dashboard then displays the predicted loan status, confidence score, and three important SHAP-based factors behind the prediction.

**Bulk Dataset Testing**

I also implemented a bulk prediction feature. Users can upload a CSV file containing multiple loan applications and generate predictions for all the records.

The prediction results can be viewed in the dashboard and downloaded as a CSV file.

**AI Model Insights**

This section provides information about the trained model, its evaluation results, and the features that contributed most to the model.

## Deployment

After integrating the model with the dashboard, I deployed the application using Render so that it could be accessed online.

**Live Application:**  
[Loan Approval Prediction Dashboard](https://loan-approval-prediction-1-ak05.onrender.com/)

**Source Code:**  
[GitHub Repository](https://github.com/Prabhavathi-Ai/loan-approval-prediction)

## Technologies I Used

- Python
- Google Colab
- Pandas and NumPy
- Scikit-learn
- Random Forest Classifier
- SHAP
- Joblib
- Streamlit
- GitHub
- Render

## What I Learned

Working on this project helped me understand how a machine learning application is developed beyond simply training an algorithm.

I worked through the different stages of the process, including cleaning real-world-style data, performing exploratory analysis, preparing features, training and evaluating a classification model, and integrating the trained model into a web application.

I also explored Explainable AI using SHAP to make predictions easier to understand.

One of the important things I learned was how to connect the different parts of a project into a complete working application and make it accessible through deployment.

## Final Thoughts

This project gave me an opportunity to work on the complete machine learning development process, from the initial dataset to a deployed application.

My aim was not just to build a model that predicts loan approval, but to create an application where predictions can be accessed easily and their underlying factors can be understood.

There is still scope to improve the project through external validation, additional models, and further evaluation of prediction fairness and reliability.
