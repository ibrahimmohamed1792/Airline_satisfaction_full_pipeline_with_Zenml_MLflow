import logging
from abc import ABC, abstractmethod
from sklearn.linear_model import LogisticRegression
class Model(ABC):
    @abstractmethod
    def train(self,X_train,y_train):
        pass



class Log_reg(Model):
    def __init__(self):
        self.model=Log_reg()
    

    def train(self, X_train, y_train,**kwargs):
        try:
            model=LogisticRegression()
            model.fit(**kwargs)
            logging.info("model training completed")
        except Exception as e:
            logging.error("model training failed {} ".format(e))

            raise e