# JRBA AI/ML Developer Practical Assessment Report

## 1. Introduction

This project implements machine learning solutions for customer churn prediction and support ticket classification using Python and scikit-learn. The objective is to clean real-world datasets, build reliable models, evaluate their performance, and document the development process.

## 2. Data Cleaning and Exploratory Data Analysis

The customer dataset initially contained 621 records. Data preprocessing included removing whitespace, standardizing categorical values, converting numeric columns, handling invalid churn labels, removing duplicate customer IDs, and validating customer tenure. After cleaning, 600 records remained. The observed churn rate was 26.3%, and 31 missing values were identified in average internet speed. Exploratory analysis was generated and saved as a visualization.

## 3. Customer Churn Prediction

Several classification models were implemented, including a DummyClassifier baseline, Logistic Regression, class-balanced Logistic Regression, and a Decision Tree. The data was divided into training and testing sets using stratified splitting with random state 42. Preprocessing was implemented through scikit-learn pipelines to avoid data leakage.

The balanced Logistic Regression model achieved an F1-score of 0.500 on the test set and a five-fold cross-validation F1-score of 0.527 ± 0.055. Performance was also examined across Rural and Urban customer groups. A separate experiment demonstrated the impact of using the potentially leaked final_bill_raised feature.

## 4. Support Ticket Classification

A text classification pipeline was developed using TF-IDF with unigram and bigram features and Multinomial Naive Bayes. The model achieved 0.967 accuracy and 0.963 macro F1-score on 60 test records. A confidence threshold was included to flag uncertain predictions for human review.

## 5. Testing and Quality Assurance

The project includes six documented bug fixes covering label normalization, data leakage, threshold handling, confusion matrix calculations, zero-division handling, and F1-score calculation. Automated testing was implemented using pytest. All 18 tests passed locally. A GitHub Actions workflow was also configured to install dependencies and execute the test suite on pushes and pull requests.

## 6. Conclusion

This project demonstrates a complete machine learning workflow, from data preparation to model evaluation and automated testing. It also highlights the importance of avoiding data leakage, evaluating imbalanced classification problems with suitable metrics, and retaining human oversight for uncertain predictions. The implementation uses Python, pandas, scikit-learn, matplotlib, and pytest.