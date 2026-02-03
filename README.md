###### Customer Churn Prediction with MLOps Pipeline

## Overview

This project implements an end-to-end Machine Learning workflow for customer churn prediction, extended with MLOps best practices.
The goal is to demonstrate reproducible training, metric-based evaluation, and a conditional deployment gate to ensure that only better-performing models are promoted to production.

The project simulates a real-world scenario where a newly trained model is evaluated against an existing production baseline before deployment.

## Problem Statement

Customer churn prediction is a common business problem in telecom, SaaS, and subscription-based industries.
The objective is to predict whether a customer is likely to churn based on demographic, service usage, and contract-related features.

This problem is modeled as a binary classification task, with F1-score used as the primary evaluation metric to handle class imbalance effectively.

What Was Implemented and Why
1. Baseline and Candidate Models

Baseline Model: Logistic Regression

Candidate Model: Random Forest Classifier

Logistic Regression was chosen as a stable and interpretable baseline representing the current production model.
Random Forest was evaluated as a more expressive candidate model capable of capturing non-linear patterns.

2. Data Preprocessing

Removed non-informative identifier (customerID)

Converted target variable (Churn) into binary numeric format

Encoded categorical features using label encoding

Standardized numerical features using StandardScaler

These steps ensure compatibility with scikit-learn models and help prevent data leakage.

3. MLOps Lifecycle Extension (Core Task)

The pipeline includes:

Reproducible training workflow

Metric tracking using F1-score

Model artifact versioning via serialized files

Automated comparison between baseline and candidate models

4. Mandatory Conditional Deployment Logic

A metric-based deployment gate was implemented:

The candidate model is approved for deployment only if its F1-score is greater than or equal to the baseline model’s F1-score.

If the condition fails, deployment is automatically blocked.

This enforces model governance and prevents performance regression in production systems.

## Results

During execution:

The baseline Logistic Regression model achieved a higher F1-score than the Random Forest model.

As a result, the pipeline correctly rejected deployment of the candidate model.

This behavior validates that the conditional deployment gate is functioning as intended and reflects real-world production safety practices.

How to Run the Project
1. Install Dependencies
python -m pip install pandas numpy scikit-learn joblib fastapi uvicorn

2. Run the Training Pipeline
python train_pipeline.py

3. Expected Output
Baseline F1-score: <value>
New Model F1-score: <value>
❌ New model rejected


(Exact values may vary depending on environment and random state.)

## Assumptions and Limitations

Dataset is assumed to be locally available and moderately clean

Label encoding is used for categorical features for simplicity

No hyperparameter tuning or cross-validation is applied

Artifact storage is file-based and local (no remote model registry)

## Reflection on Coding Assistant Usage

A coding assistant was used to accelerate development and validate architectural decisions.
It was particularly helpful in structuring the MLOps pipeline, implementing the conditional deployment logic, and ensuring reproducibility.

Some generated suggestions required manual refinement, especially around dataset preprocessing and evaluation strategy.
Overall, the assistant improved productivity while still requiring critical review and domain understanding.

## Future Improvements

Replace file-based artifact storage with MLflow

Add cross-validation and hyperparameter tuning

Deploy the model using a Dockerized FastAPI service

Introduce monitoring for inference-time performance

## Conclusion

This project demonstrates a practical application of ML engineering and MLOps principles, including model evaluation, governance, and deployment safety.
The pipeline reflects real-world production practices where not every trained model is automatically promoted, emphasizing reliability and stability over raw experimentation.