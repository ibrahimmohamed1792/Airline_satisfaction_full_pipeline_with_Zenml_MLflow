from pydantic import BaseModel

class modelNameConfig(BaseModel):
    model_name:str="LogisticRegression"