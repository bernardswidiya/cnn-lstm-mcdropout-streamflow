"""Point and interval verification for discharge forecasts."""
import numpy as np

POINT_METRICS = ("NSE", "RMSE", "MAE")
INTERVAL_METRICS = ("PICP95", "MPIW95")


def evaluate(observed, predicted, lower=None, upper=None):
    squared_error = np.square(observed - predicted)
    result = {
        "NSE": 1 - squared_error.sum() / np.square(observed - observed.mean()).sum(),
        "RMSE": np.sqrt(squared_error.mean()),
        "MAE": np.abs(observed - predicted).mean(),
    }
    if lower is not None:
        result.update(PICP95=((lower <= observed) & (observed <= upper)).mean(),
                      MPIW95=(upper - lower).mean())
    return result
