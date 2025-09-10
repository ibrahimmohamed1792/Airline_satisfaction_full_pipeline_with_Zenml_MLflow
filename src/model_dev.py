import logging
from abc import ABC, abstractmethod
from sklearn.linear_model import LogisticRegression

class Model(ABC):
    @abstractmethod
    def train(self, X_train, y_train):
        pass

class Log_reg(Model):
    def __init__(self):
        self.model = LogisticRegression()

    def train(self, X_train, y_train):
        try:
            self.model.fit(X_train, y_train)
            logging.info("model training completed")
            return self.model
        except Exception as e:
            logging.error("model training failed {} ".format(e))
            raise e
