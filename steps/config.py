from pydantic import BaseModel

class modelNameConfig(BaseModel):
    model_name:str="LogisticRegression"
    n_iters: int = 100
    learning_rate: float = 0.01
    regularization: float = 0.1
    solver: str = "lbfgs"