"""
Modelo entrenado de coincidencia de PetRadar.

No es una red neuronal: es una **regresión logística** entrenada con pares de
fotos etiquetados como "mismo animal" (1) o "animal distinto" (0). Aprende por
sí mismo cuánto pesa cada uno de los 8 descriptores y cómo combinarlos, en vez
de que una persona fije los pesos a mano.

El modelo se guarda en modelo.joblib y su umbral en modelo_info.json. La app lo
carga al arrancar; si no existe, sigue funcionando con los pesos calibrados.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import extractor, raza as raza_mod

RAIZ = Path(__file__).resolve().parent.parent
ARCHIVO = RAIZ / "modelo.joblib"
INFO = RAIZ / "modelo_info.json"
# La raza es una pista blanda: se escala para que el modelo no la sobrepese
# cuando la CNN se equivoca (por ejemplo, en fotos sintéticas o razas ausentes).
RAZA_ESCALA = 0.25


def descriptores_disponibles() -> list[str]:
    """Los 8 descriptores clásicos, más la huella CNN si PyTorch está instalado."""
    extra = [extractor.DESCRIPTOR_CNN] if raza_mod.identidad_disponible() else []
    return list(extractor.DESCRIPTORES) + extra


def vector(partes: dict, descriptores: list[str] | None = None) -> np.ndarray:
    """Convierte las similitudes en el vector de características del modelo."""
    descriptores = descriptores or extractor.DESCRIPTORES
    valores = [float(partes.get(d, 0.0)) for d in descriptores]
    if "raza" in descriptores:
        i = descriptores.index("raza")
        valores[i] *= RAZA_ESCALA
    return np.array([valores], dtype=np.float32)


def construir():
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=3000, class_weight="balanced", C=1.0),
    )


def entrenar(pares: list[dict], etiquetas: list[int], descriptores: list[str] | None = None):
    """Entrena con pares de descriptores y etiquetas 1=mismo animal, 0=distinto."""
    x = np.vstack([vector(p, descriptores) for p in pares])
    y = np.asarray(etiquetas, dtype=np.int8)
    modelo = construir()
    modelo.fit(x, y)
    return modelo


class Modelo:
    """Envoltorio que la app coloca en extractor.MODELO."""

    def __init__(self, pipeline, umbral: float = 0.5, info: dict | None = None):
        self.pipeline = pipeline
        self.umbral = float(umbral)
        self.info = info or {}
        # Modelos antiguos no guardaban la lista: eran los 8 descriptores clásicos.
        self.descriptores = list(self.info.get("descriptores") or extractor.DESCRIPTORES)

    def probabilidad(self, partes: dict) -> float:
        return float(self.pipeline.predict_proba(vector(partes, self.descriptores))[0, 1])

    def pesos_aprendidos(self) -> dict:
        """Coeficientes estandarizados: explican qué descriptores usa más."""
        coef = self.pipeline.named_steps["logisticregression"].coef_[0]
        return {d: round(float(c), 3) for d, c in zip(self.descriptores, coef)}


def guardar(pipeline, umbral: float, info: dict | None = None,
            descriptores: list[str] | None = None) -> None:
    descriptores = list(descriptores or extractor.DESCRIPTORES)
    joblib.dump(pipeline, ARCHIVO)
    coef = pipeline.named_steps["logisticregression"].coef_[0]
    datos = {"umbral": float(umbral), "descriptores": descriptores,
             "coeficientes": {d: round(float(c), 3)
                              for d, c in zip(descriptores, coef)}}
    datos.update(info or {})
    INFO.write_text(json.dumps(datos, indent=2, ensure_ascii=False), encoding="utf-8")


def cargar() -> Modelo | None:
    if not ARCHIVO.exists():
        return None
    modelo = joblib.load(ARCHIVO)
    info = json.loads(INFO.read_text(encoding="utf-8")) if INFO.exists() else {}
    envuelto = Modelo(modelo, float(info.get("umbral", 0.5)), info)
    if extractor.DESCRIPTOR_CNN in envuelto.descriptores and not raza_mod.identidad_disponible():
        # El modelo se entrenó con la huella CNN pero aquí no hay PyTorch: usarlo
        # daría puntajes falsos. Se vuelve a los pesos calibrados.
        print("[PetRadar] El modelo usa la huella CNN pero PyTorch no está disponible: "
              "se usan los pesos calibrados. Instala torch o ejecuta python entrenar.py.",
              flush=True)
        return None
    return envuelto
