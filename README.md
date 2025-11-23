# Travel Insurance Prediction Analysis

## Table of Contents
- [Overview](#overview)
- [Goal of the Analysis](#goal-of-the-analysis)
- [Objective](#objective)
- [Context of the Data](#context-of-the-data)
- [Analysis Overview](#analysis-overview)
- [Results](#results)
- [Technologies Used](#technologies-used)
- [How to Run](#how-to-run)

## Overview
A Tour & Travels company offers travel insurance to its customers. In response to growing competition in the industry, the company introduced a new insurance package in 2019 — including Covid-19 coverage — and offered it to selected customers.

## Goal of the Analysis
To maximize the reach and effectiveness of this offering, the company seeks to identify which customers are most likely to purchase the insurance package. Historical data from 2019, covering the behavior and characteristics of nearly 2,000 customers, has been made available.

## Objective
The objective of this analysis is to build a predictive model that determines the likelihood of a customer purchasing the travel insurance package. The goal is to leverage data-driven insights to:
- Better target potential buyers
- Improve marketing strategies
- Increase overall customer satisfaction

## Context of the Data
The dataset includes the following features:
- **Age**: Age of the customer
- **Employment Type**: Sector in which the customer is employed (`Government Sector` or `Private Sector/Self Employed`)
- **GraduateOrNot**: Whether the customer is a college graduate
- **AnnualIncome**: Yearly income (in INR, rounded to the nearest ₹50,000)
- **FamilyMembers**: Number of family members
- **ChronicDisease**: Whether the customer suffers from chronic conditions like diabetes, hypertension, asthma, etc.
- **FrequentFlyer**: Whether the customer booked air tickets at least 4 times between 2017–2019
- **EverTravelledAbroad**: Whether the customer has ever travelled abroad (`not necessarily using the company's services`).
- **TravelInsurance**: Whether the customer purchased the insurance package during the 2019 campaign

## Analysis Overview
The project includes the following steps:

- **Exploratory Data Analysis (EDA)**: 
  - Handling missing and duplicated data
  - Visualizing distributions
  
- **Feature Engineering**: 
  - Encoding categorical variables
  - Making decision on duplicated values

- **Machine Learning Models**:
  - `Logistic Regression`: linear classifier often used for binary classification problems.
  - `Random Forest`: ensemble model based on decision trees. It performs well on a wide range of tasks and can capture complex interactions in the data.
  - `Gradient Boosting`: boosting method that builds an additive model in a forward stage-wise fashion. It usually provides high predictive performance.
  - `Support Vector Machine (SVM)`: model that finds the optimal hyperplane to separate classes.

- **Model Evaluation**:
  - Confusion Matrix
  - Accuracy, Precision, Recall, F1-Score, ROC-AUC score

- **Model Selection**:
  - Comparing performance to select the most effective model

## Results
The SVM model showed the best overall performance with:
- **Accuracy**: 72%
- **Precision**: 0.68
- **Recall**: 0.53
- **F1-Score**: 0.50
- **AUC-ROC**: 0.69

Key predictors of insurance purchase:
- **Employment type**
- **Frequent flyer status**
- **International travel experience**
- **Annual income**

## Technologies Used
- **Python**
  - `Pandas`, `NumPy`: data manipulation and numerical operations
  - `Matplotlib`, `Seaborn`: data visualization
  - `Scikit-learn`: building and evaluating machine learning models
  - `Statsmodels`: statistical modeling and inference
- **Jupyter Notebook**: Interactive development and analysis environment
- **Git & GitHub**: Version control and project collaboration


## How to Run

To run this project locally:

1. **Clone the repository**  
   ```bash
   git clone https://github.com/TuringCollegeSubmissions/ptrain-DS.v2.5.3.1.5
   
2. **Navigate to the project directory**
    ```bash
    cd ptrain-DS.v2.5.3.1.5

3. **Install the required packages**  
    ```bash
    pip install -r requirements.txt` 

4. **Open and run `travel_insurance_analysis.ipynb`** to see the full analysis.


## 🔗 Links
[![linkedin](https://img.shields.io/badge/linkedin-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/povilas-trainavičius-0163ab217/)