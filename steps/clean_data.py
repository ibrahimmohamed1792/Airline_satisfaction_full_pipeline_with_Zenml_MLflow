import logging 
import pandas as pd
from zenml import step
@step
def clean_data(data: pd.DataFrame) -> pd.DataFrame:
    return data  # Placeholder for actual cleaning logic