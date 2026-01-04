from typing import List,Union
from fastapi import FastAPI,HTTPException, logger
from pydantic import BaseModel, Field
import pandas as pd
from app.pipeline_wrapper import ModelPipeline
from app.validate import validate_input_data
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

app = FastAPI(title="Sales Prediction API")

try:
    quantity_pipeline = ModelPipeline(pipeline_path="Pipelines/pipeline_Quantity.pkl")
except Exception as e:
    raise RuntimeError(f"Failed to initialize quantity pipeline: {e}")

class QuantityFeatures(BaseModel):
    StockCode: str = Field(..., example="22879")
    Month: str = Field(..., example="7",description="Month of the year")
    Quantity_t_1: float = Field(..., example=50)
    Quantity_t_2: float = Field(..., example=45)
    UnitPrice: float = Field(..., example=20.5)
    UnitPrice_t_1: float = Field(..., example=20.0)
    UnitPrice_t_2: float = Field(..., example=19.8)
    Revenue_t_1: float = Field(..., example=1025)
    Revenue_t_2: float = Field(..., example=900)
    Quantity_avg: float = Field(..., example=47.5)
    UnitPrice_avg: float = Field(..., example=20.1)
    Revenue_avg: float = Field(..., example=962.5)


class SalesInput(BaseModel):
    data: Union[QuantityFeatures,List[QuantityFeatures]] 

class QuantityPredictionResponse(BaseModel):
    quantity_prediction: List[float]

def make_prediction(pipeline: ModelPipeline, input_data: Union[QuantityFeatures, List[QuantityFeatures]]):
    try:
        
        if isinstance(input_data, BaseModel):
            data_dict = input_data.dict()
            df = pd.DataFrame([data_dict])
        elif isinstance(input_data, list):
            data_dicts = [item.dict() for item in input_data]
            df = pd.DataFrame(data_dicts)
        else:
            raise HTTPException(status_code=400, detail="Invalid input type")
        
        # rename_map = {f"Quantity_t_{i}": f"Quantity_t-{i}" for i in range(1, 3)}
        # rename_map.update({f"UnitPrice_t_{i}": f"UnitPrice_t-{i}" for i in range(1, 3)})
        # rename_map.update({f"Revenue_t_{i}": f"Revenue_t-{i}" for i in range(1, 3)})
        # df = df.rename(columns=rename_map)

        logger.info("df_before_validation: %s", df.describe())
        pipeline.derive_features(df)
        logger.info("df_after_features: %s", df.describe())
        validated_df = validate_input_data(
            df,
            expected_columns=pipeline.get_expected_columns(),
            numeric_columns=pipeline.numeric_columns,
            categorical_columns=pipeline.categorical_columns
        )
        validated_df = validated_df[pipeline.get_expected_columns()]
        logger.info("validated_df: %s", validated_df.describe())
        prediction = pipeline.predict(validated_df)
        return prediction.tolist()
    
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

    


@app.post("/predict/quantity", response_model=QuantityPredictionResponse, summary="Predict Quantity Sold", description="Accepts single or batch sales record and return predicted quantity.")

def predict_quantity(sales_input: SalesInput):
    if not sales_input.data:
        raise HTTPException(status_code=400, detail="Input data is empty.")
    prediction = make_prediction(quantity_pipeline, sales_input.data)
    return QuantityPredictionResponse(quantity_prediction=prediction)