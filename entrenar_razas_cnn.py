"""
Entrena el clasificador de razas con una CNN local (PyTorch, sin APIs).

Usa ResNet18 pre-entrenada descargada en la máquina como extractor de
características, entrena encima una regresión logística con nuestras 20.580
fotos de Stanford Dogs y guarda todo en el proyecto.

Salida:
  raza_cnn_backbone.pt   pesos del extractor (estado local)
  raza_cnn_head.joblib   clasificador entrenado por nosotros
  raza_cnn_info.json     clases y precisión
"""

from __future__ import annotations

import io
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torchvision import models, transforms

RAIZ = Path(__file__).resolve().parent
BASE = RAIZ / "datos" / "razas" / "stanford"
CACHE = RAIZ / "datos" / "razas" / "embeddings_cnn.npz"
BATCH = 64


def main():
    torch.set_num_threads(max(1, torch.get_num_threads()))
    print("Torch", torch.__version__, "hilos", torch.get_num_threads(), flush=True)

    df = pd.concat([pd.read_parquet(a) for a in sorted(BASE.glob("*.parquet"))],
                   ignore_index=True)
    print("Imágenes:", len(df), "razas:", df["label"].nunique(), flush=True)

    pre = transforms.Compose([
        transforms.Resize((160, 160)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    pesos = models.ResNet18_Weights.IMAGENET1K_V1
    red = models.resnet18(weights=pesos)
    red.fc = torch.nn.Identity()
    red.eval()
    # Guardamos el extractor en el proyecto para que la app no dependa de internet.
    torch.save(red.state_dict(), RAIZ / "raza_cnn_backbone.pt")

    if CACHE.exists():
        datos = np.load(CACHE)
        x, y = datos["x"], datos["y"]
        print("Usando caché", x.shape, flush=True)
    else:
        x, y = [], []
        t0 = time.time()
        imagenes, etiquetas = [], []
        for img_data, et in zip(df["image"], df["label"]):
            try:
                imagenes.append(pre(Image.open(io.BytesIO(img_data["bytes"])).convert("RGB")))
                etiquetas.append(int(et))
            except Exception:
                continue
            if len(imagenes) == BATCH:
                with torch.no_grad():
                    f = red(torch.stack(imagenes)).numpy().astype(np.float32)
                x.append(f)
                y.extend(etiquetas)
                imagenes, etiquetas = [], []
                if len(x) % 50 == 0:
                    print(f"  {len(x)*BATCH}/{len(df)} ({time.time()-t0:.0f}s)", flush=True)
        if imagenes:
            with torch.no_grad():
                x.append(red(torch.stack(imagenes)).numpy().astype(np.float32))
            y.extend(etiquetas)
        x = np.vstack(x).astype(np.float32)
        y = np.asarray(y)
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(CACHE, x=x, y=y)
        print("Embeddings", x.shape, "en", round(time.time()-t0, 1), "s", flush=True)

    rng = np.random.default_rng(42)
    idx = rng.permutation(len(y))
    corte = int(len(y) * 0.85)
    tr, va = idx[:corte], idx[corte:]

    print("Entrenando clasificador sobre embeddings…", flush=True)
    modelo = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=8.0, max_iter=1200, class_weight="balanced"),
    )
    modelo.fit(x[tr], y[tr])
    acc = float((modelo.predict(x[va]) == y[va]).mean())
    print("Exactitud validación:", round(acc, 4), flush=True)

    joblib.dump(modelo, RAIZ / "raza_cnn_head.joblib")
    # Nombres canónicos (mismo orden que el dataset).
    from petradar.raza import CLASES
    (RAIZ / "raza_cnn_info.json").write_text(json.dumps({
        "clases": CLASES,
        "exactitud_validacion": round(acc, 4),
        "descriptor": "ResNet18 local -> logistic regression entrenada en PetRadar",
        "dimension": int(x.shape[1]),
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Guardado: raza_cnn_backbone.pt, raza_cnn_head.joblib, raza_cnn_info.json", flush=True)


if __name__ == "__main__":
    main()
