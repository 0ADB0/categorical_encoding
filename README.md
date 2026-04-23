# Handling Categorical Data: One-Hot Encoding

This project tackles one of the most common challenges in Machine Learning: dealing with text-based, categorical data. Since Machine Learning models are essentially mathematical equations, they cannot process raw strings like city names or colors.

## 🚀 Overview
I created a custom dataset containing both numerical features (Age) and categorical features (City). Instead of assigning arbitrary numbers to cities (which would trick the AI into thinking one city is "greater" than another), I implemented **One-Hot Encoding**.

## 🛠️ Technologies Used
- **Python**
- **Pandas** (For `get_dummies` function)
- **Scikit-Learn** (To prove the encoded data can train a model)

## 🧠 Core Concept: One-Hot Encoding
One-Hot Encoding converts each unique category value into a new column and assigns a `1` or `0` (True/False). 
- If a person is from Istanbul, the `City_Istanbul` column becomes 1, and others become 0.
- `drop_first=True` was used to avoid perfect collinearity (the Dummy Variable Trap), ensuring the matrix algebra behind the Linear Regression works flawlessly.

---
*Developed to master data preprocessing techniques before feeding data into AI algorithms.*