"""
Análisis de errores de PetRadar (experimento exploratorio, no cambia la app).

1. Mide cuánto separa cada descriptor clásico a "mismo animal" de "animal distinto".
2. Compara el ranking del modelo actual con la similitud de embeddings de una CNN
   (ResNet18 local, raza_cnn_backbone.pt) calculada sobre el recorte del animal.
3. Entrena, solo con ensayo, tres regresiones logísticas (clásica, solo CNN e
   híbrida) y las mide en prueba con un mismo protocolo.

Uso (desde la raíz del proyecto; requiere torch y torchvision):
    python experimentos/analisis_errores.py
Genera resultados_analisis_errores.md.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torchvision import models, transforms

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
from petradar import extractor, modelo as modelo_mod  # noqa: E402

DATOS = RAIZ / "datos"
D = extractor.DESCRIPTORES

# --- CNN: ResNet18 sin la capa final -> vector de 512 números por foto ---
red = models.resnet18(weights=None)
red.fc = torch.nn.Identity()
red.load_state_dict(torch.load(RAIZ / "raza_cnn_backbone.pt", map_location="cpu",
                               weights_only=True), strict=False)
red.eval()
tf = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(),
                         transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])


def embedding(imagen: Image.Image) -> np.ndarray:
    """Recorta al animal con la misma máscara GrabCut de PetRadar y calcula el embedding."""
    imagen = ImageOps.exif_transpose(imagen).convert("RGB")
    bgr = extractor.preparar_imagen(imagen)
    mascara = extractor.segmentar_animal(bgr)
    ys, xs = np.where(mascara > 0)
    alto, ancho = mascara.shape
    sx, sy = imagen.width / ancho, imagen.height / alto
    m = 0.05
    caja = (max(0, (xs.min() - m * ancho) * sx), max(0, (ys.min() - m * alto) * sy),
            min(imagen.width, (xs.max() + m * ancho) * sx), min(imagen.height, (ys.max() + m * alto) * sy))
    recorte = imagen.crop(caja)
    with torch.no_grad():  # promedio con la imagen espejada: menos sensible a la orientación
        e = red(torch.stack([tf(recorte), tf(ImageOps.mirror(recorte))])).mean(0).numpy()
    return e / np.linalg.norm(e)


def cargar_catalogo():
    cat = {}
    with open(DATOS / "catalogo" / "catalogo.csv", encoding="utf-8") as f:
        for fila in csv.DictReader(f):
            with Image.open(DATOS / "catalogo" / fila["archivo"]) as im:
                cat[fila["nombre"]] = (fila["especie"], extractor.extraer(im), embedding(im))
    return cat


def cargar_consultas():
    qs = []
    for sub in ("ensayo", "prueba"):
        with open(DATOS / "evaluacion" / sub / "consultas.csv", encoding="utf-8") as f:
            for fila in csv.DictReader(f):
                qs.append((sub, fila["archivo"], fila["esperado"], fila["especie"]))
    return qs


def main():
    modelo = modelo_mod.cargar()
    extractor.MODELO = modelo
    cat = cargar_catalogo()
    consultas = cargar_consultas()

    filas = []   # (sub, archivo, esperado, {nombre: (partes, cos, prob_actual)})
    for sub, archivo, esperado, especie in consultas:
        with Image.open(DATOS / "evaluacion" / sub / archivo) as im:
            h, e = extractor.extraer(im), embedding(im)
        comp = {}
        for nombre, (esp, hc, ec) in cat.items():
            if esp != especie:
                continue
            partes = extractor.comparar(h, hc)
            comp[nombre] = ([float(partes[d]) for d in D], float(e @ ec), float(partes["puntaje"]))
        filas.append((sub, archivo, esperado, comp))

    out = ["# Análisis de errores (experimento exploratorio)", "",
           "Generado por `experimentos/analisis_errores.py`. No modifica la app ni el modelo.", "",
           f"Catálogo: {len(cat)} mascotas. Consultas: "
           f"{sum(1 for f in filas if f[0] == 'ensayo')} de ensayo y {sum(1 for f in filas if f[0] == 'prueba')} de prueba.", ""]

    # 1. Separación por descriptor
    out += ["## 1. ¿Cuánto separa cada descriptor?", "",
            "Parecido medio (0 a 1) entre cada foto de ensayo/prueba y cada mascota del catálogo de su especie.",
            "Si los dos promedios son casi iguales, el descriptor no ayuda a distinguir animales.", "",
            "| Descriptor | Mismo animal | Animal distinto | Diferencia |", "|---|---|---|---|"]
    mismos = [v for _, _, esp, comp in filas for n, v in comp.items() if n == esp]
    distintos = [v for _, _, esp, comp in filas for n, v in comp.items() if n != esp]
    for i, d in enumerate(D + ["cnn"]):
        a = np.mean([v[0][i] if d != "cnn" else v[1] for v in mismos])
        b = np.mean([v[0][i] if d != "cnn" else v[1] for v in distintos])
        out.append(f"| {d} | {a:.3f} | {b:.3f} | {a - b:+.3f} |")
    out += ["", f"Pares: {len(mismos)} mismo animal y {len(distintos)} distinto.", ""]

    # 2. Ranking: modelo actual vs. CNN (sin entrenar)
    out += ["## 2. Posición del animal correcto: modelo actual vs. similitud CNN", "",
            "El modelo actual se entrenó con ensayo, así que sus filas de ensayo no son una medición limpia.",
            "La similitud CNN no se entrena con estos datos.", "",
            "| Conjunto | Foto | Esperado | Modelo actual: posición (1.º) | CNN: posición (1.º) |", "|---|---|---|---|---|"]
    tot = {"ensayo": [0, 0, 0], "prueba": [0, 0, 0]}
    for sub, archivo, esperado, comp in filas:
        if esperado == "ausente":
            continue
        r1 = sorted(comp, key=lambda n: -comp[n][2])
        r2 = sorted(comp, key=lambda n: -comp[n][1])
        p1, p2 = r1.index(esperado) + 1, r2.index(esperado) + 1
        tot[sub][0] += p1 == 1; tot[sub][1] += p2 == 1; tot[sub][2] += 1
        out.append(f"| {sub} | {archivo} | {esperado} | {p1} ({r1[0]}) | {p2} ({r2[0]}) |")
    out += ["", "| Conjunto | Modelo actual en 1.er lugar | CNN en 1.er lugar |", "|---|---|---|"]
    for sub, (a, b, n) in tot.items():
        out.append(f"| {sub} | {a}/{n} | {b}/{n} |")
    out.append("")

    # 3. Tres regresiones logísticas entrenadas solo con ensayo
    out += ["## 3. Regresión logística clásica, solo CNN e híbrida", "",
            "Mismo protocolo para las tres: se entrenan con los pares de ensayo; el umbral es la mayor",
            "probabilidad de un animal ausente de ensayo + 0.01; se mide en prueba. Este protocolo es más",
            "simple que el de `entrenar.py` (no usa la regla de candidato dominante), así que sus números",
            "solo se comparan entre sí, no con `resultados_modelo.md`.", "",
            "| Variante | Umbral | Correcto en 1.er lugar | Correcto y aceptado | Falsas alarmas |", "|---|---|---|---|---|"]
    def vec(v, modo):
        return {"clasica": v[0], "cnn": [v[1]], "hibrida": v[0] + [v[1]]}[modo]
    for modo in ("clasica", "cnn", "hibrida"):
        x, y = [], []
        for sub, _, esperado, comp in filas:
            if sub == "ensayo":
                for n, v in comp.items():
                    x.append(vec(v, modo)); y.append(int(n == esperado))
        lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced")).fit(x, y)
        prob = {(s, a): {n: float(lr.predict_proba([vec(v, modo)])[0, 1]) for n, v in comp.items()}
                for s, a, _, comp in filas}
        umbral = max(max(prob[(s, a)].values()) for s, a, e, _ in filas if s == "ensayo" and e == "ausente") + 0.01
        top1 = acept = fa = pres = aus = 0
        for s, a, e, _ in filas:
            if s != "prueba":
                continue
            p = prob[(s, a)]; primero = max(p, key=p.get)
            if e == "ausente":
                aus += 1; fa += p[primero] >= umbral
            else:
                pres += 1; top1 += primero == e; acept += primero == e and p[primero] >= umbral
        out.append(f"| {modo} | {umbral:.3f} | {top1}/{pres} | {acept}/{pres} | {fa}/{aus} |")
    out += ["", f"Pares de entrenamiento (ensayo): {len(y)} ({sum(y)} mismo animal, {len(y) - sum(y)} distinto).", ""]

    (RAIZ / "resultados_analisis_errores.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
