import logging
import pandas as pd
from zenml import step
from src.data_cleaning import DataCleaning, DataPreprocessStrategy
from typing import Tuple
from typing_extensions import Annotated
from sklearn.model_selection import train_test_split

@step
def clean_data(df: pd.DataFrame) -> Tuple[
    Annotated[pd.DataFrame, "X_train"],
    Annotated[pd.DataFrame, "X_test"],
    Annotated[pd.Series, "y_train"],
    Annotated[pd.Series, "y_test"],
]:
    """
    Cleans the data and divides it into train and test sets.

    Args:
        df: The raw data from the ingest_data step.
    Returns:
        X_train, X_test, y_train, y_test
    """
    try:
        # 1. Separate features (X) and target (y) BEFORE preprocessing
        X = df.drop("satisfaction", axis=1)
        y = df["satisfaction"]

        # 2. Preprocess ONLY the features
        preprocess_strategy = DataPreprocessStrategy()
        data_cleaning = DataCleaning(X, preprocess_strategy)
        X_processed = data_cleaning.handle_data()
        y = y.map({"neutral or dissatisfied": 0, "satisfied": 1})
        # 3. Split the processed features and the original target
        X_train, X_test, y_train, y_test = train_test_split(
            X_processed, y, test_size=0.2, random_state=42
        )
        
        logging.info("Data cleaning and splitting completed successfully.")
        return X_train, X_test, y_train, y_test

    except Exception as e:
        logging.error(f"Error in cleaning data: {e}")
        raise e