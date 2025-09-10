import logging
import pandas as pd
from zenml import step
from src.model_dev import Log_reg
from sklearn.base import ClassifierMixin
from .config import modelNameConfig

@step
def train_model(X_train:pd.DataFrame,
   X_test:pd.DataFrame,
   y_train:pd.DataFrame,
   y_test:pd.DataFrame,
   config:modelNameConfig
) -> Log_reg:
   try:
      model=None
      if config=="LogisticRegression" :
         model=Log_reg()
         trained_model=model.train(X_train,y_train)
         return train_model
      else:
         raise ValueError("model {} not supported".format(config.model_name))
   except Exception as e:
      logging.error("Error in training the model: {}".format(e))


      
   