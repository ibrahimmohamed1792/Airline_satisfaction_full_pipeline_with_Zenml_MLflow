import logging
from abc import ABC, abstractmethod
import pandas as pd
import numpy as np
from sklearn.preprocessing import OneHotEncoder
from sklearn.model_selection import train_test_split

class DataStrategy(ABC):
    """Abstract class for handling data"""
    @abstractmethod
    def handle_data(self, data: pd.DataFrame) -> pd.DataFrame:
        pass

class DataPreprocessStrategy(DataStrategy):
    """
    Data pre-processing strategy which preprocesses the data.
    """
    def handle_data(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Removes columns, fills null values, and one-hot encodes categorical columns.
        """
        try:
            # Drop the id and Unnamed: 0 columns if they exist
            data = data.drop(columns=["id", "Unnamed: 0"], axis=1, errors='ignore')

            # Fill missing 'Arrival Delay in Minutes' with the mean
            if 'Arrival Delay in Minutes' in data.columns:
                data["Arrival Delay in Minutes"].fillna(data["Arrival Delay in Minutes"].mean(), inplace=True)

            # Separate categorical and numerical features
            data_object = data.select_dtypes(include=["object"])
            data_numeric = data.select_dtypes(include=[np.number])

            # One-Hot Encode categorical features
            if not data_object.empty:
                # Use handle_unknown='ignore' to prevent errors if test set has categories not in train set
                encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
                encoded_df = pd.DataFrame(encoder.fit_transform(data_object))
                encoded_df.columns = encoder.get_feature_names_out(data_object.columns)
                
                # Reset index to ensure proper concatenation
                data_numeric.reset_index(drop=True, inplace=True)
                encoded_df.reset_index(drop=True, inplace=True)
                
                data = pd.concat([data_numeric, encoded_df], axis=1)
            else:
                data = data_numeric
            return data

        except Exception as e:
            logging.error("Error in preprocessing data: {}".format(e))
            raise e

class DataDivideStrategy(DataStrategy):
    """
    Data dividing strategy which divides the data into train and test data.
    """
    def handle_data(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Divides the data into train and test data.
        """
        try:
            X = data.drop("satisfaction", axis=1)
            y = data["satisfaction"]
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42
            )
            return X_train, X_test, y_train, y_test
        except Exception as e:
            logging.error("Error in dividing data: {}".format(e))
            raise e  
class DataCleaning:
    def __init__(self,data:pd.DataFrame,strategy:DataStrategy):
        self.data=data
        self.strategy=strategy
        
    def handle_data (self)-> pd.DataFrame:

        try:
            return self.strategy.handle_data(self.data)
        except Exception as e:
            logging.error("Error in preprocessing the data: {}".format(e))    
            raise e