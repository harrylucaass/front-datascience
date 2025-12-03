
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import joblib
import pandas as pd

app = FastAPI()

# Libera o front para chamar a API (CORS)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],      # em produção você restringe
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Carrega o modelo treinado
model = joblib.load("hist_model.pkl")
features = joblib.load("features.pkl")

# Função de pré-processamento (mesma lógica usada no Colab)
def preprocess(data):
    df = pd.DataFrame([data])

    # One-hot encoding igual ao treino
    df = pd.get_dummies(df)

    # Ajusta para ter as mesmas colunas do treino
    df = df.reindex(columns=features, fill_value=0)

    return df

@app.post("/predict")
def predict(data: dict):
    df = preprocess(data)

    pred = model.predict(df)[0]
    prob = float(model.predict_proba(df)[0][1])

    return {
        "prediction": int(pred),
        "probability": prob
    }
