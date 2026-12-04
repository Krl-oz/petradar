"""
Fine-tuning local de ResNet18 para clasificación de razas (sin APIs).

Parte de los pesos guardados por entrenar_razas_cnn.py, descongela las últimas
capas y entrena con aumentación sobre Stanford Dogs. Guarda el mejor modelo en
raza_cnn_ft.pt y su precisión en raza_cnn_ft_info.json.
"""

from __future__ import annotations

import io
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

RAIZ = Path(__file__).resolve().parent
BASE = RAIZ / "datos" / "razas" / "stanford"
PESOS = RAIZ / "raza_cnn_backbone.pt"
SALIDA = RAIZ / "raza_cnn_ft.pt"
INFO = RAIZ / "raza_cnn_ft_info.json"
TAM = 128
BATCH = 128
EPOCHS = 40            # límite superior; para antes con early stopping
PACIENCIA = 4          # épocas sin mejora notable antes de parar
MEJORA_MIN = 0.002     # mejora mínima de accuracy para considerar avance


class Perros(Dataset):
    def __init__(self, registros, transform):
        self.registros = registros
        self.transform = transform

    def __len__(self):
        return len(self.registros)

    def __getitem__(self, i):
        datos, etiqueta = self.registros[i]
        imagen = Image.open(io.BytesIO(datos)).convert("RGB")
        return self.transform(imagen), etiqueta


def main():
    torch.set_num_threads(8)
    df = pd.concat([pd.read_parquet(a) for a in sorted(BASE.glob("*.parquet"))],
                   ignore_index=True)
    registros = [(f["bytes"], int(e)) for f, e in zip(df["image"], df["label"])]
    rng = np.random.default_rng(42)
    idx = rng.permutation(len(registros))
    corte = int(len(idx) * 0.85)
    train = [registros[i] for i in idx[:corte]]
    val = [registros[i] for i in idx[corte:]]
    print("train", len(train), "val", len(val), flush=True)

    normaliza = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    tr = transforms.Compose([
        transforms.Resize((TAM, TAM)), transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(12), transforms.ColorJitter(0.25, 0.25, 0.25, 0.05),
        transforms.ToTensor(), normaliza])
    va = transforms.Compose([transforms.Resize((TAM, TAM)), transforms.ToTensor(), normaliza])
    dl_tr = DataLoader(Perros(train, tr), batch_size=BATCH, shuffle=True, num_workers=0)
    dl_va = DataLoader(Perros(val, va), batch_size=BATCH, shuffle=False, num_workers=0)

    red = models.resnet18(weights=None)
    estado = torch.load(PESOS, map_location="cpu", weights_only=True)
    red.fc = nn.Identity()  # el backbone guardado no tiene cabezal
    red.load_state_dict(estado)
    red.fc = nn.Linear(512, 120)
    # Congelamos las primeras capas; ajustamos layer4 + cabezal.
    for nombre, parametro in red.named_parameters():
        parametro.requires_grad = nombre.startswith("layer3") or nombre.startswith("layer4") or nombre.startswith("fc")
    red.train()
    optim = torch.optim.AdamW([p for p in red.parameters() if p.requires_grad],
                              lr=1e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=EPOCHS)
    criterion = nn.CrossEntropyLoss()

    mejor = 0.0
    mejor_notable = 0.0
    sin_mejora = 0
    for epoca in range(EPOCHS):
        t0 = time.time()
        perdida = 0.0
        red.train()
        for x, y in dl_tr:
            optim.zero_grad()
            salida = red(x)
            loss = criterion(salida, y)
            loss.backward()
            optim.step()
            perdida += float(loss.item()) * len(y)
        red.eval()
        correctas = total = 0
        with torch.no_grad():
            for x, y in dl_va:
                pred = red(x).argmax(1)
                correctas += int((pred == y).sum())
                total += len(y)
        acc = correctas / total
        if acc > mejor_notable + MEJORA_MIN:
            mejor_notable = acc
            sin_mejora = 0
        else:
            sin_mejora += 1
        print(f"época {epoca+1}/{EPOCHS} loss={perdida/len(train):.4f} "
              f"acc={acc:.4f} sin_mejora={sin_mejora} ({time.time()-t0:.0f}s)", flush=True)
        if acc > mejor:
            mejor = acc
            torch.save({"state_dict": red.state_dict(), "clases": 120,
                        "exactitud": acc}, SALIDA)
        sched.step()
        if sin_mejora >= PACIENCIA:
            print(f"Early stopping: {PACIENCIA} épocas sin mejorar {MEJORA_MIN:.3f}", flush=True)
            break

    INFO.write_text(json.dumps({
        "exactitud_validacion": round(mejor, 4),
        "descriptor": "ResNet18 con fine-tuning local + softmax (120 razas)",
        "epocas": EPOCHS,
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Guardado", SALIDA.name, "mejor acc", round(mejor, 4), flush=True)


if __name__ == "__main__":
    main()
