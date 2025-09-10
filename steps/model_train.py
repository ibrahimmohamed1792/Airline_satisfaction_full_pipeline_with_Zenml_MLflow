import logging
import pandas as pd
from zenml import step
from src.model_dev import Log_reg
from sklearn.base import ClassifierMixin
from steps.config import modelNameConfig
from pandas import Series

@step
def train_model(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    config: modelNameConfig
) -> ClassifierMixin:
    try:
        if config.model_name == "LogisticRegression":
            model = Log_reg()
            trained_model = model.train(X_train, y_train)
            return trained_model
        else:
            raise ValueError("model {} not supported".format(config.model_name))
    except Exception as e:
        logging.error("Error in training the model: {}".format(e))
        raise e
