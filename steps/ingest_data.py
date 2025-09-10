import logging
import pandas as pd
from zenml import step


class ingestdata :
    def __init__(self,datapath:str):
        self.datapath=datapath


    def get_data (self):
        
        logging.info(f"Reading data from {self.datapath}")
        data=pd.read_csv(self.datapath)
        
        return pd.DataFrame(data)
        
"""
args:
    datapath: str - Path to the data file
    ops:
    1. Reads data from the specified path
    2. Returns the data as a pandas DataFrame
"""
@step
def ingest_data(data:str) ->pd.DataFrame:
   
        data_ingest= ingestdata(data)
        df=pd.DataFrame(data_ingest.get_data())
        return df
   