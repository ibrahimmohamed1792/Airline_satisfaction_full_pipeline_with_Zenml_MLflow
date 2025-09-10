import logging
from abc import ABC, abstractmethod
from typing import Union
import pandas as pd
import numpy as np 
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder

class DataCleanstrategy(ABC):
    '''
    abstract base class for data cleaning operations
    '''

    @abstractmethod
    def handel_data (self,data:pd.DataFrame)-> Union[pd.DataFrame,pd.Series]:
        pass


class Datapreprocess(DataCleanstrategy):
    def handel_data(self, data:pd.DataFrame):
        try:
            data=data.drop(["id"],axis=1)
            data=data.dropna()
            data_object=data.select_dtypes(include=["object"])
            data_numeric=data.select_dtypes(include=[np.number])

            if not data_object.empty:
                encoder=OneHotEncoder(sparse=False,handle_unknown='ignore')
                enocded=encoder.fit_transform(data_object)
                encoded_df=pd.DataFrame(enocded,columns=encoder.get_feature_names_out(data_object.columns),index=data_object.index)
                data=pd.concat([data_numeric,encoded_df],axis=1)
            else:
                data=data_numeric

        except Exception as e:
            logging.error("Error in preprocessing the data: {}".format(e))    
            raise e
        
class DataDivide(DataCleanstrategy):
    def handel_data (self,data:pd.DataFrame)-> Union[pd.DataFrame,pd.Series]:
        
        try:
            X=data.drop(["satisfaction"],axis=1)
            y=data["satisfaction"]
            X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=.2,random_state=42)
            return   X_train,X_test,y_train,y_test
        except Exception as e:
            logging.error("Error in preprocessing the data: {}".format(e))    
            raise e
        
class datacleaninig:
    def __init__(self,data:pd.DataFrame,strategy:DataCleanstrategy):
        self.data=data
        self.strategy=strategy
        
    def handel_data (self)-> Union[pd.DataFrame,pd.Series]:

        try:
            return self.strategy.handel_data(self.data)
        except Exception as e:
            logging.error("Error in preprocessing the data: {}".format(e))    
            raise e