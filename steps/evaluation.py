import tempfile
import os
import logging
import pandas as pd 
from zenml import step
from src.evaluation import CMX, Accs
from sklearn.base import ClassifierMixin
from pandas import Series
import numpy as np
from typing import Tuple
from zenml.client import Client
import mlflow
experiment_tracker=Client().active_stack.experiment_tracker

@step(experiment_tracker=experiment_tracker.name)
def evaluate_model(
    model: ClassifierMixin,
    X_test: pd.DataFrame,
    y_test: Series
) -> Tuple[np.ndarray, float]:
    try:
        prediction = model.predict(X_test)

        cmx_cls = CMX()
        cmx = cmx_cls.calculatescores(y_test, prediction)
        

        with tempfile.TemporaryDirectory() as temp_dir:
            cmx_path = os.path.join(temp_dir, "confusion_matrix.npy")
            np.save(cmx_path, cmx)   # save as numpy binary
            mlflow.log_artifact(cmx_path)


        acc_cls = Accs()
        acc = acc_cls.calculatescores(y_test, prediction)
        mlflow.log_metric("Accuracy",acc)

        return cmx, acc
    except Exception as e:
        logging.error("Error in evaluating model: {}".format(e))
        raise e
