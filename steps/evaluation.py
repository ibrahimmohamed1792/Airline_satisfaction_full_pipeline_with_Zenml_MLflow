import logging
import pandas as pd 
from zenml import step
from src.evaluation import CMX, Accs
from sklearn.base import ClassifierMixin
from pandas import Series
import numpy as np
from typing import Tuple

@step
def evaluate_model(
    model: ClassifierMixin,
    X_test: pd.DataFrame,
    y_test: Series
) -> Tuple[np.ndarray, float]:
    try:
        prediction = model.predict(X_test)

        cmx_cls = CMX()
        cmx = cmx_cls.calculatescores(y_test, prediction)

        acc_cls = Accs()
        acc = acc_cls.calculatescores(y_test, prediction)

        return cmx, acc
    except Exception as e:
        logging.error("Error in evaluating model: {}".format(e))
        raise e
