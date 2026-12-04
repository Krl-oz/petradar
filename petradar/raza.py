"""
Clasificador de razas de PetRadar (pista informativa, no identifica al individuo).

Carga una CNN local: ResNet18 congelada como extractor de embeddings + una
regresión logística propia entrenada sobre Stanford Dogs (120 razas). Si no
está disponible, usa el clasificador clásico HOG + HSV + LBP + PCA y, si
tampoco existe, devuelve "No determinable".

La raza se muestra en la ficha y en el desglose, pero **no altera el puntaje de
coincidencia**: medimos que activarla bajaba la Test Card y rompía casos con
razas ausentes del dataset. Ver `catalogo.buscar()`, donde `f_raza = 1.0`.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import joblib
import numpy as np
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from skimage.feature import hog, local_binary_pattern

RAIZ = Path(__file__).resolve().parent.parent
ARCHIVO = RAIZ / "raza_modelo.joblib"
INFO = RAIZ / "raza_info.json"
CNN_BACKBONE = RAIZ / "raza_cnn_backbone.pt"
CNN_HEAD = RAIZ / "raza_cnn_head.joblib"
CNN_INFO = RAIZ / "raza_cnn_info.json"
FT_ARCHIVO = RAIZ / "raza_cnn_ft.pt"
FT_INFO = RAIZ / "raza_cnn_ft_info.json"
TAM = 64

# Nombres limpios de las 120 razas de Stanford Dogs (índice = etiqueta del dataset).
CLASES = [
    "Chihuahua", "Japanese spaniel", "Maltese", "Pekinese", "Shih-Tzu",
    "Blenheim spaniel", "papillon", "toy terrier", "Rhodesian ridgeback", "Afghan hound",
    "basset", "beagle", "bloodhound", "bluetick", "black-and-tan coonhound",
    "Walker hound", "English foxhound", "redbone", "borzoi", "Irish wolfhound",
    "Italian greyhound", "whippet", "Ibizan hound", "Norwegian elkhound", "otterhound",
    "Saluki", "Scottish deerhound", "Weimaraner", "Staffordshire bullterrier",
    "American Staffordshire terrier", "Bedlington terrier", "Border terrier",
    "Kerry blue terrier", "Irish terrier", "Norfolk terrier", "Norwich terrier",
    "Yorkshire terrier", "wire-haired fox terrier", "Lakeland terrier", "Sealyham terrier",
    "Airedale", "cairn", "Australian terrier", "Dandie Dinmont", "Boston bull",
    "miniature schnauzer", "giant schnauzer", "standard schnauzer", "Scotch terrier",
    "Tibetan terrier", "silky terrier", "soft-coated wheaten terrier",
    "West Highland white terrier", "Lhasa", "flat-coated retriever",
    "curly-coated retriever", "golden retriever", "Labrador retriever",
    "Chesapeake Bay retriever", "German short-haired pointer", "vizsla", "English setter",
    "Irish setter", "Gordon setter", "Brittany spaniel", "clumber", "English springer",
    "Welsh springer spaniel", "cocker spaniel", "Sussex spaniel", "Irish water spaniel",
    "kuvasz", "schipperke", "groenendael", "malinois", "briard", "kelpie", "komondor",
    "Old English sheepdog", "Shetland sheepdog", "collie", "Border collie",
    "Bouvier des Flandres", "Rottweiler", "German shepherd", "Doberman",
    "miniature pinscher", "Greater Swiss Mountain dog", "Bernese mountain dog",
    "Appenzeller", "EntleBucher", "boxer", "bull mastiff", "Tibetan mastiff",
    "French bulldog", "Great Dane", "Saint Bernard", "Eskimo dog", "malamute",
    "Siberian husky", "affenpinscher", "basenji", "pug", "Leonberg", "Newfoundland",
    "Great Pyrenees", "Samoyed", "Pomeranian", "chow", "keeshond", "Brabancon griffon",
    "Pembroke", "Cardigan", "toy poodle", "miniature poodle", "standard poodle",
    "Mexican hairless", "dingo", "dhole", "African hunting dog",
]

CLASIFICADOR = None      # clasificador clásico (HOG + LBP)
CLASIFICADOR_CNN = None  # clasificador sobre embeddings de CNN local
CNN_RED = None
CNN_TRANSFORM = None
ID_TRANSFORM = None   # entrada de la huella CNN de identidad (224x224)
FT_RED = None        # ResNet18 con fine-tuning local
FT_TRANSFORM = None


def vector(imagen: Image.Image) -> np.ndarray:
    """Descriptor clásico de la imagen: HOG + color HSV + LBP + momentos Lab."""
    rgb = imagen.convert("RGB")
    rgb = rgb.resize((TAM, TAM), Image.Resampling.BILINEAR)
    bgr = cv2.cvtColor(np.array(rgb), cv2.COLOR_RGB2BGR)
    gris = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    h = hog(gris, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2),
            block_norm="L2-Hys", feature_vector=True)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [16, 4], [0, 180, 0, 256]).ravel()
    hist = hist / max(hist.sum(), 1e-9)
    lbp = local_binary_pattern(gris, 8, 1, method="uniform")
    lh, _ = np.histogram(lbp, bins=10, range=(0, 10))
    lh = lh / max(lh.sum(), 1e-9)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
    momentos = np.concatenate([lab.mean(axis=0), lab.std(axis=0)]) / 255.0
    return np.concatenate([h, hist, lh, momentos]).astype(np.float32)


def construir():
    return make_pipeline(
        StandardScaler(),
        PCA(n_components=min(200, len(CLASES) * 2)),
        LogisticRegression(max_iter=400, C=2.0, class_weight="balanced"),
    )


def entrenar(vectores: np.ndarray, etiquetas: np.ndarray):
    modelo = construir()
    modelo.fit(vectores, etiquetas)
    return modelo


def guardar(modelo, exactitud: float, usar_clases: list[str] | None = None) -> None:
    joblib.dump(modelo, ARCHIVO)
    INFO.write_text(json.dumps({
        "clases": usar_clases or CLASES,
        "exactitud_validacion": round(float(exactitud), 4),
        "descriptor": "HOG + HSV + LBP + momentos Lab -> PCA -> logistic regression",
    }, indent=2, ensure_ascii=False), encoding="utf-8")


def cargar():
    """Carga el mejor clasificador disponible: primero la CNN local, luego el clásico."""
    global CLASIFICADOR, CLASIFICADOR_CNN, CNN_RED, CNN_TRANSFORM, FT_RED, FT_TRANSFORM, ID_TRANSFORM
    if ARCHIVO.exists():
        CLASIFICADOR = joblib.load(ARCHIVO)
    if CNN_BACKBONE.exists() and CNN_HEAD.exists():
        try:
            import torch
            from torchvision import models, transforms
            estado = torch.load(CNN_BACKBONE, map_location="cpu", weights_only=True)
            red = models.resnet18(weights=None)
            red.fc = torch.nn.Identity()
            red.load_state_dict(estado)
            red.eval()
            CNN_RED = red
            CNN_TRANSFORM = transforms.Compose([
                transforms.Resize((160, 160)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225]),
            ])
            ID_TRANSFORM = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225]),
            ])
            CLASIFICADOR_CNN = joblib.load(CNN_HEAD)
        except Exception as e:
            print(f"[raza] No se pudo cargar la CNN local: {e}", flush=True)
    if FT_ARCHIVO.exists():
        try:
            import torch
            from torch import nn
            from torchvision import models, transforms
            ckpt = torch.load(FT_ARCHIVO, map_location="cpu", weights_only=True)
            red = models.resnet18(weights=None)
            red.fc = nn.Linear(512, 120)
            red.load_state_dict(ckpt["state_dict"])
            red.eval()
            FT_RED = red
            FT_TRANSFORM = transforms.Compose([
                transforms.Resize((128, 128)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225]),
            ])
        except Exception as e:
            print(f"[raza] No se pudo cargar el fine-tuning: {e}", flush=True)
    return FT_RED or CLASIFICADOR_CNN or CLASIFICADOR


def clases() -> list[str]:
    for ruta in (CNN_INFO, INFO, FT_INFO):
        if ruta.exists():
            return json.loads(ruta.read_text(encoding="utf-8")).get("clases", CLASES)
    return CLASES


def probabilidades(imagen: Image.Image) -> np.ndarray | None:
    """Vector de probabilidades por raza, o None si no hay modelo entrenado."""
    try:
        if FT_RED is not None:
            import torch
            tensor = FT_TRANSFORM(imagen.convert("RGB")).unsqueeze(0)
            with torch.no_grad():
                logits = FT_RED(tensor)
            return torch.softmax(logits, dim=1)[0].numpy().astype(np.float32)
        if CLASIFICADOR_CNN is not None:
            import torch
            tensor = CNN_TRANSFORM(imagen.convert("RGB")).unsqueeze(0)
            with torch.no_grad():
                embedding = CNN_RED(tensor).numpy().astype(np.float32)
            return CLASIFICADOR_CNN.predict_proba(embedding)[0].astype(np.float32)
        if CLASIFICADOR is not None:
            return CLASIFICADOR.predict_proba(vector(imagen).reshape(1, -1))[0].astype(np.float32)
    except Exception:
        return None
    return None


def nombre(probs: np.ndarray | None) -> str:
    if probs is None or len(probs) == 0:
        return "No determinable"
    nombres = clases()
    i = int(np.argmax(probs))
    return nombres[i] if i < len(nombres) else "No determinable"


def identidad_disponible() -> bool:
    """True si la ResNet18 local está cargada y puede calcular huellas CNN."""
    return CNN_RED is not None and ID_TRANSFORM is not None


def embedding_identidad(recorte: Image.Image) -> np.ndarray | None:
    """
    Huella CNN del animal: vector de 512 números normalizado (largo 1).

    Se usa la ResNet18 congelada (preentrenada en ImageNet) como extractor de
    características, sin la capa final de clasificación. Se promedia la foto con
    su espejo horizontal para que no importe hacia qué lado mira el animal.
    Dos fotos del mismo animal dan vectores cercanos aunque cambie la luz o la
    pose; la similitud coseno entre ellos es el 9.º descriptor del modelo.
    Devuelve None si PyTorch o los pesos no están disponibles.
    """
    if not identidad_disponible():
        return None
    try:
        import torch
        rgb = recorte.convert("RGB")
        lote = torch.stack([ID_TRANSFORM(rgb),
                            ID_TRANSFORM(rgb.transpose(Image.Transpose.FLIP_LEFT_RIGHT))])
        with torch.no_grad():
            vector_cnn = CNN_RED(lote).mean(dim=0).numpy().astype(np.float32)
        norma = float(np.linalg.norm(vector_cnn))
        return vector_cnn / norma if norma > 0 else None
    except Exception:
        return None


def similitud(a: np.ndarray | None, b: np.ndarray | None) -> float:
    """Similitud blanda entre dos distribuciones de raza (producto escalar)."""
    if a is None or b is None or a.shape != b.shape:
        return 0.0
    return float(np.clip(np.dot(a, b), 0.0, 1.0))
