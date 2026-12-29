import joblib
import numpy as np
import pandas as pd
from src.core.config import REGRESSION_MODEL
import xgboost as xgb

model = joblib.load(REGRESSION_MODEL)

# model = xgb.XGBRegressor()
# model.load_model(REGRESSION_MODEL)


class WeightPredictor:
    def __init__(self) -> None:
        ...

    def predict_weight(self, length, depth):
        features = pd.DataFrame(
            [[length, depth]],
            columns=['Length', 'Depth']
        )

        predicted_weight = model.predict(features)[0]
        return round(float(predicted_weight), 2)


# for batch testing only
# class WeightPredictor:
#     def __init__(self, model) -> None:
#         self.model = model

#     def predict_weight(self, length, depth, model_key):
#         model = None

#         if model_key == 'xgb':
#             model = xgb.XGBRegressor()
#             model.load_model(self.model)
#         else:
#             model = joblib.load(self.model)

#         features = pd.DataFrame(
#             [[length, depth]],
#             columns=['Length', 'Depth']
#         )

#         predicted_weight = model.predict(features)[0]
#         return round(float(predicted_weight), 2)
