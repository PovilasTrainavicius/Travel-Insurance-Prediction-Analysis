import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.graphics.gofplots import qqplot
import math
from sklearn.metrics import confusion_matrix, recall_score
from sklearn.model_selection import cross_val_predict
    
def plot_feature_correlation(data: pd.DataFrame) -> None:
    """
    Generates and displays a heatmap of the correlation matrix for the given DataFrame.
    Parameters:
        data (pd.DataFrame): The input DataFrame containing the data for which the correlation heatmap is to be generated.
    Returns:
        None: This function does not return any value. It displays the heatmap plot.
        The heatmap uses the 'coolwarm' colormap and annotates the correlation coefficients on the heatmap.
        The plot is titled 'Correlation Heatmap of Red Wine Features' and is formatted with specific font sizes and layout adjustments.
    """
    plt.figure(figsize=(15, 8))
    
    corr = data.corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    
    cmap = sns.diverging_palette(220, 10, as_cmap=True)
    
    sns.heatmap(
        corr, 
        annot=True, 
        mask=mask,
        cmap=cmap, 
        fmt=".3f",
        linewidths=0.5
    )
    
    plt.title("Feature Correlation Heatmap", fontsize=18, fontweight='bold', pad=20)
    
    plt.xticks(fontsize=12, rotation=45, ha='right')
    plt.yticks(fontsize=12)
    
    plt.subplots_adjust(left=0.1, right=0.9, top=0.9, bottom=0.1)
    plt.tight_layout()
    plt.show()


def plot_categorical_features(data: pd.DataFrame, hue: str) -> None:
    """
    Plots count plots for all categorical features in the given DataFrame, excluding the specified hue column.
    Displays 3 plots per row and shows percentages on bars.
    """
    columnns_to_plot = [col for col in data.columns if col != hue]
    num_columns = len(columnns_to_plot)
    plots_per_row = 3
    num_rows = math.ceil(num_columns / plots_per_row)
    
    fig, axes = plt.subplots(num_rows, plots_per_row, figsize=(5 * plots_per_row, 5 * num_rows))
    axes = axes.flatten()

    for index, column in enumerate(columnns_to_plot):
        ax = axes[index]

        sns.countplot(
            data=data,
            x=column,
            hue=hue,
            palette=["#4394E5", "#003366"],
            edgecolor='black',
            ax=ax
        )
        

        ax.set_title(f"Count Plot of {column}", fontsize=12)
        ax.set_xlabel(None, fontsize=10)
        ax.tick_params(axis='y', labelsize=10)
        ax.grid(axis='y', linestyle='--', alpha=0.3)
        

    for i in range(len(columnns_to_plot), len(axes)):
        fig.delaxes(axes[i])

    fig.suptitle("Categorical Feature Distributions", fontsize=16, fontweight='bold')
    sns.despine(top=True, right=True)
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    plt.show()


def plot_continious_distribution(data: pd.DataFrame, hue: str) -> None:
    """
    Plots the distribution and QQ plots of continuous features in a dataset.
    Parameters:
        data (pd.DataFrame): The input DataFrame containing the data to plot.
        hue (str): The column name used for grouping and coloring the plots.
    Returns:
        None: Displays the plots.
    """
    columns_to_plot = [col for col in data.columns if col != hue]
    num_columns = len(columns_to_plot)
    fig, ax = plt.subplots(num_columns, 2, figsize=(15, 4 * num_columns))
    

    for index, column in enumerate(columns_to_plot):   
        sns.histplot(
            data=data,
            x=column,
            kde=True,
            hue=hue,
            palette=['#1f77b4', '#d62728'],
            color='blue',
            edgecolor='black', alpha=0.6,
            ax=ax[index, 0],
            bins=30
        )
        
        qqplot(
            data[column],
            line='s',
            ax=ax[index, 1]
        )
        ax[index, 1].set_title(f"QQ Plot of {column}", fontsize=10)
        
    for axis in ax:
        axis[0].tick_params(axis="y", labelsize=10)
        axis[0].grid(axis="y", linestyle="--", alpha=0.3)
        axis[1].tick_params(axis="y", labelsize=10)
        axis[1].grid(axis="y", linestyle="--", alpha=0.3)
    
    fig.suptitle("Distribution of features in the dataset", fontsize=16, fontweight='bold')
    
    sns.despine(top=True, right=True)     
    
    plt.subplots_adjust(hspace=0.4, wspace=0.3)     
    plt.tight_layout(rect=[0, 0, 1, 0.98])
    plt.show()
    

def plot_annual_income_difference_ci(mead_diff: float,
                                     ci_diff: float,
                                     mean_insured : float, 
                                     mean_not_insured : float,
                                     ci_insured_income : float,
                                     ci_not_insured_income: float) -> None:
    
    """
    Plots the mean annual income by insurance status with 95% confidence intervals.
    Args:
        mead_diff (float): The mean difference between insured and not insured groups.
        ci_diff (float): The 95% confidence interval for the mean difference.
        mean_insured (float): The mean annual income for the insured group.
        mean_not_insured (float): The mean annual income for the not insured group.
        ci_insured_income (float): The 95% confidence interval for the insured group's income.
        ci_not_insured_income (float): The 95% confidence interval for the not insured group's income.
    Returns:
        None: Displays the plot.
    """
    
    means = [mean_insured, mean_not_insured]
    lower_bound = [mean_insured - ci_insured_income[0], ci_insured_income[1] - mean_insured]
    upper_bound = [mean_not_insured - ci_not_insured_income[0], ci_not_insured_income[1] - mean_not_insured]
    
    labels = ["Insured", "Not Insured"]
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    ax.axhline(
        y=mead_diff,
        color='red',
        linestyle='--',
        label=f"Diff = {mead_diff:.2f}"
    )
    
    ax.fill_between(
        [0, 1], 
        ci_diff[0], 
        ci_diff[1], 
        color='black', 
        alpha=0.4, 
        label='95% CI for diff', 
        zorder=2
    )
    
    ax.bar(
        labels,
        means,
        yerr=[lower_bound, upper_bound],
        capsize=12,
        color=["#4394E5", "#003366"]
    )
    
    ax.set_ylabel("Mean Annual Income", fontsize=14)
    ax.set_title("Mean Annuall Income by Insurance Status with 95% CI", fontsize=16, fontweight='bold')
    ax.tick_params(axis='both', labelsize=14)
    ax.legend(fontsize=14)

    sns.despine(top=True, right=True)
    plt.grid(True, axis='y', linestyle='--', alpha=0.7)
    plt.ticklabel_format(style='plain', axis='y')
    plt.tight_layout()
    plt.show()


def plot_coverage_ci(group1: float,
                     group2: float,
                     observed1: float,
                     observed2: float,
                     proportion1: float,
                     proportion2: float,
                     ci_low,
                     ci_high) -> None:
    """
    Plot insurance coverage proportions with 95% confidence intervals.

    Parameters:
        group1 (float): Number of insured individuals who traveled abroad.
        group2 (float): Number of insured individuals who did not travel abroad.
        observed1 (float): Total number of individuals who traveled abroad.
        observed2 (float): Total number of individuals who did not travel abroad.
        proportion1 (tuple): Lower and upper bounds of the 95% CI for group1's proportion.
        proportion2 (tuple): Lower and upper bounds of the 95% CI for group2's proportion.
        ci_low (float): Lower bound of the 95% CI for the difference in proportions.
        ci_high (float): Upper bound of the 95% CI for the difference in proportions.

    Returns:
        None: Displays a bar plot with error bars and confidence interval for the difference.
    """
    prop1 = group1 / observed1 
    prop2 = group2 / observed2 
    diff = prop1 - prop2

    err1 = [prop1 - proportion1[0], proportion1[1] - prop1]
    err2 = [prop2 - proportion2[0], proportion2[1] - prop2]

    labels = ["Travelled Abroad", "Not Travelled Abroad"]

    fig, ax = plt.subplots(figsize=(10, 6))
    
    ax.axhline(
        y=diff, 
        color='red', 
        linestyle='--', 
        label=f'Diff = {diff:.2%}')
    
    ax.fill_between(
        [0, 1], 
        ci_low, 
        ci_high, 
        color='black', 
        alpha=0.4, 
        label='95% CI for diff', 
        zorder=2)

    ax.bar(
        labels, 
        [prop1, prop2], 
        yerr=[err1, err2], 
        capsize=12,
        color=["#4394E5", "#003366"])
    
    ax.set_ylabel("Proportion with Insurance", fontsize=14)
    ax.set_title("Insurance Coverage by Travel Status with 95% CI", fontsize=16, fontweight='bold')
    ax.set_ylim(0, 1)
    ax.legend(fontsize=14)

    sns.despine(top=True, right=True)
    plt.grid(True, axis='y', linestyle='--', alpha=0.7)
    plt.ticklabel_format(style='plain', axis='y')
    plt.tight_layout()
    plt.show()
    
    
def plot_confusion_matrix(models: dict, X_train: pd.DataFrame, y_train: pd.Series, cv: int) -> None:
    """
    Plots confusion matrices with recall scores for multiple classification models using cross-validation.
    Args:
        models (dict): A dictionary where keys are model identifiers and values are tuples of (display_name, model_instance).
        X_train (pd.DataFrame): Feature data for training.
        y_train (pd.Series): Target labels for training.
        cv (int): Number of cross-validation folds.
    Returns:
        None: Displays the confusion matrices as subplots.
    Each subplot shows the confusion matrix and recall score for a model, with axes labeled as 'Predicted' and 'Actual'.
    """
    
    fig, ax = plt.subplots(2, 2, figsize=(12, 8))
    ax = ax.flatten()
    
    for m_name, (name, model) in enumerate(models.items()):
        y_pred = cross_val_predict(model, X_train, y_train, cv=cv)
        cm = confusion_matrix(y_train, y_pred)
        recall = recall_score(y_train, y_pred)
        
        sns.heatmap(
            cm,
            fmt='d',
            cmap= 'Blues',
            cbar=False,
            xticklabels=['No purchase', 'Purchase'],
            yticklabels=['No purchase', 'Purchase'],
            ax=ax[m_name],
            annot=True
        )
    
        ax[m_name].set_title(f'{name}\nRecall: {recall:.4f}')
        ax[m_name].set_xlabel('Predicted')
        ax[m_name].set_ylabel('Actual')
    
    plt.tight_layout()
    plt.show()
    

def final_confusion_matrix(model, y_test, y_pred) -> None:
    """
    Plots the confusion matrix for the final model.
    
    Args:
        model: The trained model.
        y_test: The true labels for the test set.
        y_pred: The predicted labels for the test set.
        
    Returns:
        None
    """
    
    cm = confusion_matrix(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    
    fig, ax = plt.subplots(figsize=(10, 4))
    
    sns.heatmap(
        cm,
        fmt='d',
        cmap='Blues',
        cbar=False,
        xticklabels=['No purchase', 'Purchase'],
        yticklabels=['No purchase', 'Purchase'],
        annot=True
    )
    
    ax.set_title(f'Final Model Confusion Matrix\nRecall: {recall:.4f}')
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')
    
    plt.tight_layout()
    plt.show()