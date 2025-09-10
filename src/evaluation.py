import logging
from abc import ABC, abstractmethod
import numpy as np
from sklearn.metrics import confusion_matrix, accuracy_score

class Evaluation(ABC):
    @abstractmethod
    def calculatescores(self, y_true: np.ndarray, y_pred: np.ndarray):
        pass

class CMX(Evaluation):
    def calculatescores(self, y_true: np.ndarray, y_pred: np.ndarray):
        try:
            logging.info("Entering confusion matrix evaluation")
            cmx = confusion_matrix(y_true, y_pred)
            logging.info("Confusion matrix:\n{}".format(cmx))
            return cmx
        except Exception as e:
            logging.error("evaluation failed {}".format(e))
            raise e

class Accs(Evaluation):
    def calculatescores(self, y_true: np.ndarray, y_pred: np.ndarray):
        try:
            logging.info("Calculating accuracy score")
            acc = accuracy_score(y_true, y_pred)
            logging.info("Accuracy score: {:.4f}".format(acc))
            return acc
        except Exception as e:
            logging.error("evaluation failed {}".format(e))
            raise e
