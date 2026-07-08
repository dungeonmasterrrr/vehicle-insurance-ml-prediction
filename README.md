# Vehicle Insurance Machine Learning Prediction

## Project Overview

This project builds a machine learning pipeline for vehicle insurance data. The main goals are to predict vehicle safety ratings using regression and predict insurance claim outcomes using classification.

The project includes data preprocessing, feature parsing, feature engineering, model training, and prediction generation. It demonstrates how raw vehicle and policy information can be transformed into useful machine learning features for insurance risk analysis.

## Key Features

- Cleaned and processed structured vehicle insurance data.
- Parsed complex text-based fields such as torque, power, car age, and vehicle features.
- Converted vehicle feature lists into binary indicators.
- Created additional engineered features, including:
  - power-to-weight ratio
  - displacement per cylinder
  - torque-to-power ratio
  - vehicle volume
  - mileage and policy exposure features
- Built a regression model to predict vehicle safety ratings.
- Built a classification model to predict whether an insurance claim will occur.
- Generated final prediction CSV files for both tasks.

## Technologies Used

- Python
- pandas
- NumPy
- scikit-learn
- LightGBM
- Jupyter Notebook

## Machine Learning Tasks

### 1. Safety Rating Prediction

The regression task predicts the `safety_rating` of a vehicle based on vehicle specifications, policy information, and engineered features.

The final regression model uses Ridge Regression with preprocessing steps including missing value imputation, feature scaling, and one-hot encoding for categorical variables.

### 2. Insurance Claim Prediction

The classification task predicts whether a policy holder will make an insurance claim.

The final classification model uses LightGBM with engineered numerical and categorical features. A custom probability threshold is applied to convert predicted probabilities into binary claim predictions.

## Project Structure

```text
vehicle-insurance-ml-prediction/
│
├── vehicle_insurance_ml_prediction.ipynb
├── vehicle_insurance_model.py
├── README.md
└── data/
    ├── train.csv
    └── test.csv
