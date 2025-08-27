from fastapi import FastAPI
import uvicorn
import joblib
from pydantic import BaseModel

avocado_app = FastAPI()

model = joblib.load('model.pkl')
scaler = joblib.load('scaler.pkl')

class AvocadoSchema(BaseModel):
    firmness: float
    hue: float
    saturation : float
    brightness: float
    color_category : str
    sound_db: float
    weight_g: float
    size_cm3: float

@avocado_app.post('/predict')
async def avocado(avocado : AvocadoSchema):
    dict = avocado.dict()

    new_color = dict.pop('color_category')
    new_color0_1 = [
        1 if new_color == "dark green" else 0,
        1 if new_color == "green" else 0,
        1 if new_color == "purple" else 0,
    ]
    features = list(dict.values()) + new_color0_1

    scaled = scaler.transform([features])
    pred = model.predict(scaled)[0]
    proba = model.predict_proba(scaled)[0][1]

    return {"pred " : pred,
            "вероятность" : f'{round(proba) * 100} % '}


if __name__ == '__main__':
    uvicorn.run(avocado_app, host='127.0.0.1' , port=8000)

