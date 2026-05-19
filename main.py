from fastapi import FastAPI
from pydantic import BaseModel
import joblib

model = joblib.load("recipe_model.pkl")
recipe_steps = joblib.load("recipe_steps.pkl")

app = FastAPI()

class RecipeInput(BaseModel):
    text: str

@app.get("/")
def home():
    return {"message": "Recipe ML API is running 🚀"}

@app.post("/predict")
def predict_recipe(data: RecipeInput):

    category = model.predict([data.text])[0]

    steps = recipe_steps.get(category, "No steps found")

    return {
        "input": data.text,
        "category": category,
        "steps": steps
    }