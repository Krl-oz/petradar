"""
Genera imágenes SINTÉTICAS (figuras con colores y manchas sobre fondos
texturados) solo para comprobar que el código corre de punta a punta.
No sirven para medir precisión: para eso se usan fotos reales en datos/.
"""

import csv
from pathlib import Path

import cv2
import numpy as np


def fondo(rng, alto=300, ancho=300):
    base = rng.integers(60, 200, size=3)
    img = np.clip(base + rng.normal(0, 15, (alto, ancho, 3)), 0, 255).astype(np.uint8)
    for _ in range(6):  # objetos del fondo (autos, veredas...)
        c = tuple(int(x) for x in rng.integers(0, 255, 3))
        p1 = tuple(int(x) for x in rng.integers(0, 300, 2))
        cv2.rectangle(img, p1, (p1[0] + 60, p1[1] + 30), c, -1)
    return cv2.GaussianBlur(img, (5, 5), 0)


def animal(semilla):
    rng = np.random.default_rng(semilla)
    return {"cuerpo": rng.integers(20, 235, 3), "mancha": rng.integers(20, 235, 3),
            "manchas": [(int(rng.integers(-40, 40)), int(rng.integers(-25, 25)), int(rng.integers(8, 20)))
                        for _ in range(int(rng.integers(1, 5)))],
            "ruido": float(rng.uniform(5, 30))}


def dibujar(a, rng, angulo=0.0, escala=1.0, brillo=1.0, desplaz=(0, 0)):
    img = fondo(rng)
    capa = np.zeros_like(img)
    mascara = np.zeros(img.shape[:2], np.uint8)
    cx, cy = 150 + desplaz[0], 160 + desplaz[1]
    ejes = (int(85 * escala), int(55 * escala))
    cv2.ellipse(capa, (cx, cy), ejes, angulo, 0, 360, a["cuerpo"].tolist(), -1)
    cv2.ellipse(mascara, (cx, cy), ejes, angulo, 0, 360, 255, -1)
    cabeza = (int(cx + 80 * escala * np.cos(np.radians(angulo))), int(cy - 45 * escala))
    cv2.circle(capa, cabeza, int(32 * escala), a["cuerpo"].tolist(), -1)
    cv2.circle(mascara, cabeza, int(32 * escala), 255, -1)
    for dx, dy, r in a["manchas"]:
        cv2.circle(capa, (cx + int(dx * escala), cy + int(dy * escala)), int(r * escala), a["mancha"].tolist(), -1)
    pelaje = rng.normal(0, a["ruido"], capa.shape)
    capa = np.clip(capa + pelaje, 0, 255).astype(np.uint8)
    img = np.where(mascara[..., None] > 0, capa, img)
    return np.clip(img * brillo, 0, 255).astype(np.uint8)


def generar(destino: Path, n_mascotas=8):
    rng = np.random.default_rng(123)
    animales = {f"mascota{i}": animal(i) for i in range(n_mascotas)}
    cat = destino / "catalogo"
    cat.mkdir(parents=True, exist_ok=True)
    with open(cat / "catalogo.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["archivo", "nombre", "especie", "tipo", "comuna", "lugar", "fecha",
                    "contacto", "senia"])
        for nombre, a in animales.items():
            cv2.imwrite(str(cat / f"{nombre}.jpg"), dibujar(a, rng))
            w.writerow([f"{nombre}.jpg", nombre, "perro", "perdido", "Santiago", "Plaza de prueba",
                        "2026-11-20 10:00", "demo@ejemplo.cl", f"mancha {nombre[-1]}"])
    for conjunto, semilla in [("ensayo", 7), ("prueba", 99)]:
        r = np.random.default_rng(semilla)
        carpeta = destino / "evaluacion" / conjunto
        carpeta.mkdir(parents=True, exist_ok=True)
        with open(carpeta / "consultas.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["archivo", "esperado", "especie", "senia"])
            for nombre, a in animales.items():
                img = dibujar(a, r, angulo=float(r.uniform(-20, 20)), escala=float(r.uniform(0.8, 1.15)),
                              brillo=float(r.uniform(0.9, 1.1)),
                              desplaz=(int(r.integers(-20, 20)), int(r.integers(-15, 15))))
                cv2.imwrite(str(carpeta / f"{nombre}.jpg"), img)
                w.writerow([f"{nombre}.jpg", nombre, "perro", f"mancha {nombre[-1]}"])
            for j in range(2):
                img = dibujar(animal(1000 + semilla + j), r)
                cv2.imwrite(str(carpeta / f"ausente{j}.jpg"), img)
                w.writerow([f"ausente{j}.jpg", "ausente", "perro", "otra"])


if __name__ == "__main__":
    import sys
    generar(Path(sys.argv[1] if len(sys.argv) > 1 else "datos_sinteticos"))
