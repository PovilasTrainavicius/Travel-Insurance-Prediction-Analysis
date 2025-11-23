import pandas as pd
import numpy as np
from statsmodels.stats.outliers_influence import variance_inflation_factor
from scipy.stats import chi2_contingency
import statsmodels.api as sm


def check_outliers(data: pd.DataFrame) -> None:
    """
    Checks for outliers in the numeric columns of a DataFrame using the IQR method.
    Parameters:
        data (pd.DataFrame): The input DataFrame to check for outliers.
    Prints:
        A message indicating whether outliers are detected and the count of outliers 
        in each numeric column, if any.
    """

    
    numeric_columns = data.select_dtypes(include="number")
    
    q1 = numeric_columns.quantile(0.25)
    q3 = numeric_columns.quantile(0.75)
    iqr = q3 - q1

    outliers = (numeric_columns < (q1 - 1.5 * iqr)) | (numeric_columns > (q3 + 1.5 * iqr))
    total_outliers = outliers.sum().sum()
    
    if total_outliers > 0:
        print("Outliers detected in the following columns:\n")
        for col in outliers.columns:
            count = outliers[col].sum()
            print(f'{col}: {count} outliers')
    else:
        print("No outliers detected in the dataset.")
   
        
def multicollinearity_check(data: pd.DataFrame, target: str) -> pd.DataFrame:
    """
    Check for multicollinearity in a dataset using Variance Inflation Factor (VIF).
    Parameters:
        data (pd.DataFrame): The input dataframe containing features and target variable.
        target (str): The name of the target column to exclude from the VIF calculation.
    Returns:
        pd.DataFrame: A dataframe containing features and their corresponding VIF values, sorted in descending order.
    """

    df = data.drop(columns=[target])
    const = sm.add_constant(df)
    vif_data = pd.DataFrame()
    vif_data["Feature"] = df.columns
    vif_data["VIF"] = [variance_inflation_factor(const.values, i) for i in range(1, const.shape[1])]
        
    return vif_data.sort_values(by='VIF', ascending=False)\
        
        
def chi_square_test(data: pd.DataFrame, columns: list, target: str, alpha=0.05) -> pd.DataFrame:
    """
    Perform Chi-Square test of independence on categorical features.
    Parameters:
        data (pd.DataFrame): The input DataFrame containing categorical features and target variable.
        columns (list): List of categorical feature columns to test against the target variable.
        target (str): The name of the target column.
    Returns:
        pd.DataFrame: A DataFrame containing the Chi-Square statistic and p-value for each feature tested.
    """
    
    results = [] 
    
    for col in columns:
        contingency_table = pd.crosstab(data[col], data[target])
        chi2, p_value, _, _ = chi2_contingency(contingency_table)
        significant = "Yes" if p_value < alpha else "No"
            
        results.append({
            'Feature' : col,
            'Chi-Square Statistic' : round(chi2, 4),
            'p-value' : round(p_value, 4),
            'Significant (α=0.05)' : significant
        })
        
    return pd.DataFrame(results).sort_values(by='p-value', ascending=True)
        
        
        