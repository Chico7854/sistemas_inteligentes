import sys
import joblib
import pandas as pd
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 67
FEATURES = ["idade", "fc", "fr", "pas", "spo2", "temp", "pr", "sg", "fx", "queim"]
TARGET = "tri"  # 0=verde, 1=amarelo, 2=vermelho, 3=preto
CSV_TREINO = "../atv3/VictSim3/datasets/vict/10000v/data.csv"
ARQ_MODELO = "modelo_tri.joblib"


def criar_classificador():
    return make_pipeline(
        StandardScaler(),
        MLPClassifier(hidden_layer_sizes=(10,) * 7, max_iter=1000,
                      activation="tanh", solver="sgd",
                      learning_rate_init=0.03, random_state=SEED),
    )


def treinar(csv_path):
    df = pd.read_csv(csv_path)
    modelo = criar_classificador()
    modelo.fit(df[FEATURES].values, df[TARGET].astype(int).values)
    return modelo


def treinar_e_salvar(csv_path=CSV_TREINO, arq_modelo=ARQ_MODELO):
    modelo = treinar(csv_path)
    joblib.dump(modelo, arq_modelo)
    print(f"Modelo salvo em {arq_modelo}")
    return modelo


def carregar(arq_modelo=ARQ_MODELO):
    return joblib.load(arq_modelo)


if __name__ == "__main__":
    treinar_e_salvar(*sys.argv[1:3])
