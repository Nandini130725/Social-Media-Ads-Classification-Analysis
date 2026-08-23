# Social Network Ads Purchase Prediction

## Project Overview

This project uses Machine Learning to predict whether a user is likely to purchase a product based on their **Age** and **Estimated Salary**.

Multiple classification algorithms are trained and compared. The best-performing model is then integrated into a **Streamlit web application**, where users can enter their age and salary and receive a purchase prediction along with the estimated purchase probability.

---

## Problem Statement

Businesses spend money showing advertisements to potential customers on social media platforms.

However, not every user who sees an advertisement will purchase the product.

The objective of this project is to build a Machine Learning model that predicts whether a user is likely to purchase a product based on:

- Age
- Estimated Salary

This can help businesses identify potential customers and improve their advertising strategy.

---

## Dataset

The dataset contains information about users and their purchase decisions.

### Features

| Feature | Description |
|---|---|
| User ID | Unique identifier of the user |
| Gender | Gender of the user |
| Age | Age of the user |
| Estimated Salary | Estimated salary of the user |
| Purchased | Target variable: 0 = Not Purchased, 1 = Purchased |

For model training, **Age** and **Estimated Salary** are used as the input features, while **Purchased** is used as the target variable.

---

## Machine Learning Workflow

The project follows these steps:

1. Load the dataset
2. Perform Exploratory Data Analysis (EDA)
3. Select Age and Estimated Salary as features
4. Split the dataset into training and testing sets
5. Standardize the features using `StandardScaler`
6. Train multiple classification models
7. Evaluate each model using:
   - Accuracy
   - Precision
   - Recall
   - F1 Score
   - Confusion Matrix
8. Compare the performance of all models
9. Select the best-performing model
10. Use the trained Logistic Regression model for predictions
11. Integrate the model with a Streamlit web application
12. Allow users to enter Age and Estimated Salary and get a prediction

---

## Machine Learning Models Used

The following seven classification algorithms were compared:

1. Logistic Regression
2. Decision Tree
3. Random Forest
4. K-Nearest Neighbors (KNN)
5. Naive Bayes
6. Support Vector Machine (Linear Kernel)
7. Support Vector Machine (RBF Kernel)

---

## Model Performance

After comparing the models, **Logistic Regression achieved the best accuracy of approximately 92%** on the test data.

Therefore, Logistic Regression was selected as the final model for the prediction application.

---

## Streamlit Web Application

The project includes a Streamlit-based user interface.

The user enters:

- Age
- Estimated Salary

After clicking the **Predict** button, the application displays:

- Whether the user is likely or unlikely to purchase
- Purchase probability
- Logistic Regression model accuracy

### Example

```text
Age: 45
Estimated Salary: 80000

Prediction: The user is likely to purchase.
Purchase Probability: XX%