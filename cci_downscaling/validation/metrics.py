import numpy as np


def bias(y_true, y_pred):
    """
    Calculate the Bias between predicted and actual values.

    Bias indicates the mean tendency of predictions to over- or under-predict.

    Parameters:
    y_true (list or np.array): The actual (true) values of the time series.
    y_pred (list or np.array): The predicted values of the time series.

    Returns:
    float: The bias value (positive for over-prediction, negative for under-prediction).
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    return np.mean(y_pred - y_true)


def aad(y_true, y_pred):
    """
    Calculate the Absolute Average Deviation (AAD) between predicted and actual values.

    AAD measures the average magnitude of prediction errors, ignoring direction.

    Parameters:
    y_true (list or np.array): The actual (true) values of the time series.
    y_pred (list or np.array): The predicted values of the time series.

    Returns:
    float: The AAD value (always positive).
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    return np.mean(np.abs(y_pred - y_true))


def rmsd(y_true, y_pred):
    """
    Calculate the Root Mean Square Deviation (RMSD) between predicted and actual values.

    RMSD combines bias and variability to measure the total deviation between two series.

    Parameters:
    y_true (list or np.array): The actual (true) values of the time series.
    y_pred (list or np.array): The predicted values of the time series.

    Returns:
    float: The RMSD value (always positive).
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    return np.sqrt(np.mean((y_pred - y_true) ** 2))


def ubrmsd(y_true, y_pred):
    """
    Calculate the Unbiased Root Mean Square Deviation (ubRMSD) between predicted and actual values.

    ubRMSD removes the effect of bias, focusing on the variability (spread) of the deviations.

    Parameters:
    y_true (list or np.array): The actual (true) values of the time series.
    y_pred (list or np.array): The predicted values of the time series.

    Returns:
    float: The ubRMSD value (always positive).
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    y_true_demeaned = y_true - np.mean(y_true)
    y_pred_demeaned = y_pred - np.mean(y_pred)
    return np.sqrt(np.mean((y_pred_demeaned - y_true_demeaned) ** 2))


def calculate_all_metrics(y_true, y_pred):
    """
    Calculate all key metrics for time series comparison: Bias, AAD, RMSD, and ubRMSD.

    This function calls the individual metric functions and returns a dictionary of results.

    Parameters:
    y_true (list or np.array): The actual (true) values of the time series.
    y_pred (list or np.array): The predicted values of the time series.

    Returns:
    dict: A dictionary containing the metrics 'Bias', 'AAD', 'RMSD', and 'ubRMSD'.
    """
    return {
        'Bias': bias(y_true, y_pred),
        'AAD': aad(y_true, y_pred),
        'RMSD': rmsd(y_true, y_pred),
        'ubRMSD': ubrmsd(y_true, y_pred)
    }
