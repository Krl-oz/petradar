"""
Extractor de características visuales de PetRadar.

El modelo de identidad no usa modelos de IA generativa ni redes neuronales:
los ocho descriptores y el perfil de silueta se calculan con algoritmos clásicos
de visión por computador sobre los píxeles de la foto. La raza se estima aparte
con una CNN local y se muestra solo como pista informativa.

Pasos:
  1. Preprocesamiento: orientar, reducir tamaño, corregir balance de blancos,
     aplicar CLAHE y aislar al animal del fondo con GrabCut (segmentación por
     grafos).
  2. Extracción de ocho descriptores + perfil sobre la zona del animal:
       - Histograma de color HSV            -> distribución global de colores
       - Colores dominantes (k-means en Lab) -> rasgos legibles: color y patrón
       - Textura LBP (Local Binary Patterns) -> tipo de pelaje
       - Forma HOG (Histogram of Oriented Gradients) -> silueta y contornos
       - Puntos clave AKAZE                  -> marcas locales (manchas, collar)
       - Silueta (Momentos de Hu)            -> forma del contorno, invariante
                                                a escala, rotación y posición
       - Mapa espacial de color (4x4 celdas) -> DÓNDE están las manchas; complementa
                                                a la paleta, que ignora la posición
       - Marcas claras (patas/pecho)          -> patas o pecho blancos, aunque el
                                                resto del pelaje sea oscuro

   Si la persona recorta la foto en la interfaz, se usa ese recorte completo como
   máscara (sin GrabCut): así el fondo no contamina ningún descriptor.
  3. Comparación: cada descriptor da una similitud entre 0 y 1, y el puntaje
     final es un promedio ponderado (ver comparar()).

  La seña particular escrita y el contexto (comuna/fecha) se aplican después en
  petradar/contexto.py: son pistas adicionales, no características de la foto.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass, field

import cv2
import numpy as np
from PIL import Image, ImageOps
from skimage.feature import hog, local_binary_pattern

from . import raza as raza_mod

# ---------------------------------------------------------------------------
# Parámetros (todos explicables y ajustables)
# ---------------------------------------------------------------------------
LADO_TRABAJO = 480          # la foto se reduce a este lado máximo (↑ de 320)
MARGEN_GRABCUT = 0.06       # rectángulo inicial: se asume el animal centrado
BINS_HSV = (24, 6, 6)       # tono, saturación, brillo -> 864 casillas (↑ resolución de color)
K_COLORES = 5               # colores dominantes buscados con k-means (↑ de 3)
LBP_PUNTOS, LBP_RADIO = 16, 2
TAM_HOG = 128               # el recorte del animal se lleva a 128x128 para HOG
TAM_PATRON = 4              # mapa espacial de color: 4x4 celdas sobre el recorte
AKAZE_UMBRAL = 0.0008       # sensibilidad del detector AKAZE (más bajo = más puntos)
UMBRAL_CLARO = 200          # valor Lab-L a partir del cual un pelo se considera claro
SEED_GRABCUT = 8            # elegido en ensayo: mayor consistencia entre fotos del mismo animal

# Pesos del puntaje combinado. Se calibran con fotos de ensayo (evaluar.py).
# Hay 8 descriptores: se agrega "claras" (pelaje claro en patas y pecho).
PESOS = {"color": 0.10, "paleta": 0.15, "textura": 0.15, "forma": 0.10,
         "marcas": 0.10, "silueta": 0.20, "patron": 0.10, "claras": 0.05,
         "raza": 0.05}
# La raza se calcula y se muestra, pero entra como factor blando en catalogo.buscar,
# no como feature del modelo de identidad (evita que un error de raza rompa el ranking).
DESCRIPTORES = [d for d in PESOS if d != "raza"]
# 9.º descriptor (opcional): similitud de la huella CNN (ResNet18) del animal.
# No entra en los pesos manuales ni en la grilla de evaluar.py; lo usa el modelo
# entrenado cuando PyTorch está instalado (ver modelo.py y entrenar.py).
DESCRIPTOR_CNN = "cnn"

# Si se entrena un modelo (entrenar.py), la app lo coloca aquí y comparar()
# usa su probabilidad en vez del promedio ponderado. Sin modelo, funciona igual.
MODELO = None

# Paleta de nombres de color en el espacio Lab (L, a, b), escala de OpenCV.
# Se eligen colores de pelaje frecuentes en perros y gatos.
PALETA = {
    "negro":   (30, 128, 128),
    "gris":    (135, 128, 126),
    "blanco":  (235, 128, 130),
    "crema":   (215, 132, 150),
    "dorado":  (175, 138, 175),
    "cafe":    (95, 142, 155),
    "rojizo":  (120, 158, 165),
    "naranja": (160, 155, 185),
}


@dataclass
class Huella:
    """Todas las características extraídas de una foto."""
    hist_color: np.ndarray              # 864 valores, suma 1
    paleta: list[tuple[str, float]]     # [(nombre_color, proporción), ...]
    textura: np.ndarray                 # histograma LBP, suma 1
    forma: np.ndarray                   # vector HOG normalizado
    orb: np.ndarray | None              # descriptores AKAZE (N x 61, uint8)
    silueta: np.ndarray                 # 7 Momentos de Hu (log-transformados)
    patron: np.ndarray                  # 4x4x3 colores medios relativos (mapa de manchas)
    claras: np.ndarray                  # [patas, pecho, global] de pelaje claro relativo
    raza: np.ndarray | None             # probabilidades por raza (modelo clásico)
    perfil: np.ndarray | None            # perfil 1D del contorno (ancho por altura)
    cnn: np.ndarray | None = None       # huella CNN (512 valores, largo 1) o None
    rasgos: dict = field(default_factory=dict)  # resumen legible para personas
    cobertura_mascara: float = 0.0      # % de la foto que se consideró animal

    # --- serialización para guardar en SQLite ---
    def a_dict(self) -> dict:
        return {
            "hist_color": self.hist_color.round(6).tolist(),
            "paleta": self.paleta,
            "textura": self.textura.round(6).tolist(),
            "forma": self.forma.round(5).tolist(),
            "orb": None if self.orb is None else base64.b64encode(self.orb.tobytes()).decode(),
            "orb_cols": 0 if self.orb is None else self.orb.shape[1],
            "silueta": self.silueta.round(8).tolist(),
            "patron": self.patron.round(6).tolist(),
            "claras": self.claras.round(6).tolist(),
            "raza": None if self.raza is None else self.raza.round(5).tolist(),
            "perfil": None if self.perfil is None else self.perfil.round(6).tolist(),
            "cnn": None if self.cnn is None else self.cnn.round(5).tolist(),
            "rasgos": self.rasgos,
            "cobertura_mascara": self.cobertura_mascara,
        }

    @staticmethod
    def desde_dict(d: dict) -> "Huella":
        orb = None
        if d.get("orb"):
            cols = d.get("orb_cols", 32)  # compatibilidad con huellas antiguas (ORB=32)
            orb = np.frombuffer(base64.b64decode(d["orb"]), dtype=np.uint8).reshape(-1, cols)
        silueta = np.array(d["silueta"], dtype=np.float64) if "silueta" in d else np.zeros(7, dtype=np.float64)
        # Huellas guardadas antes del 7.º descriptor no tienen "patron": se deja neutro.
        patron = (np.array(d["patron"], dtype=np.float32) if "patron" in d
                  else np.zeros(TAM_PATRON * TAM_PATRON * 3, dtype=np.float32))
        claras = (np.array(d["claras"], dtype=np.float32) if "claras" in d
                  else np.zeros(3, dtype=np.float32))
        raza = (np.array(d["raza"], dtype=np.float32) if d.get("raza") is not None
                else None)
        perfil = (np.array(d["perfil"], dtype=np.float32) if d.get("perfil") is not None
                  else None)
        return Huella(
            hist_color=np.array(d["hist_color"], dtype=np.float32),
            paleta=[tuple(p) for p in d["paleta"]],
            textura=np.array(d["textura"], dtype=np.float32),
            forma=np.array(d["forma"], dtype=np.float32),
            orb=orb,
            silueta=silueta,
            patron=patron,
            claras=claras,
            raza=raza,
            perfil=perfil,
            cnn=(np.array(d["cnn"], dtype=np.float32) if d.get("cnn") is not None else None),
            rasgos=d.get("rasgos", {}),
            cobertura_mascara=d.get("cobertura_mascara", 0.0),
        )


# ---------------------------------------------------------------------------
# 1. Preprocesamiento
# ---------------------------------------------------------------------------
def normalizar_imagen(imagen: Image.Image, lado_max: int) -> Image.Image:
    """Corrige orientación EXIF, convierte a RGB (fondo blanco si tiene alfa) y reduce tamaño."""
    imagen = ImageOps.exif_transpose(imagen)
    if imagen.mode in ("RGBA", "LA") or (imagen.mode == "P" and "transparency" in imagen.info):
        fondo = Image.new("RGB", imagen.size, (255, 255, 255))
        rgba = imagen.convert("RGBA")
        fondo.paste(rgba, mask=rgba.split()[3])
        imagen = fondo
    else:
        imagen = imagen.convert("RGB")
    imagen.thumbnail((lado_max, lado_max))
    return imagen


def balance_blancos(bgr: np.ndarray) -> np.ndarray:
    """
    Corrección de balance de blancos con el método Gray World.

    Supone que el promedio de color de la escena debería ser gris neutro.
    Escala cada canal para que su promedio coincida con el promedio global.
    Reduce las diferencias de color causadas por iluminación artificial,
    sombras o fotos tomadas en distintos momentos del día.
    """
    promedio = bgr.mean(axis=(0, 1))
    gris = promedio.mean()
    if promedio.min() < 1:
        return bgr
    escala = gris / promedio
    corregido = np.clip(bgr.astype(np.float32) * escala, 0, 255).astype(np.uint8)
    return corregido


def preparar_imagen(imagen: Image.Image) -> np.ndarray:
    """Corrige la orientación EXIF, pasa a RGB y reduce el tamaño. Devuelve BGR."""
    imagen = normalizar_imagen(imagen, LADO_TRABAJO)
    bgr = cv2.cvtColor(np.array(imagen), cv2.COLOR_RGB2BGR)
    bgr = balance_blancos(bgr)
    return bgr


def preparar_gris_clahe(bgr: np.ndarray) -> np.ndarray:
    """
    Convierte a escala de grises y aplica CLAHE (ecualización adaptativa).

    CLAHE divide la imagen en zonas de 8×8 y ecualiza cada una con un tope
    de contraste (clipLimit=2.0). Es mejor que equalizeHist porque no sobre-
    amplifica zonas oscuras grandes (como el fondo) y conserva mejor el
    detalle del pelaje del animal.
    """
    gris = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(gris)


def _limpiar_mascara(mascara: np.ndarray) -> np.ndarray:
    """Cierra huecos y se queda con la región conectada más grande."""
    nucleo = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    resultado = cv2.morphologyEx(mascara, cv2.MORPH_CLOSE, nucleo)
    resultado = cv2.morphologyEx(resultado, cv2.MORPH_OPEN, nucleo)
    n, etiquetas, stats, _ = cv2.connectedComponentsWithStats(resultado)
    if n > 1:
        mayor = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        resultado = np.where(etiquetas == mayor, 255, 0).astype(np.uint8)
    return resultado


def segmentar_animal(bgr: np.ndarray) -> np.ndarray:
    """
    Separa al animal del fondo con GrabCut.

    GrabCut modela el color del fondo y del objeto con mezclas de gaussianas y
    corta la imagen como un grafo. Se le entrega un rectángulo casi del tamaño
    de la foto: lo de fuera se toma como fondo seguro.
    Devuelve una máscara 0/255. Si la segmentación falla (muy chica o casi
    toda la foto), usa una elipse central como respaldo.
    """
    # GrabCut usa el RNG global de OpenCV: fijarlo hace la máscara reproducible
    # y evita que la primera foto de un proceso dé un resultado distinto.
    cv2.setRNGSeed(SEED_GRABCUT)
    alto, ancho = bgr.shape[:2]
    mx, my = int(ancho * MARGEN_GRABCUT), int(alto * MARGEN_GRABCUT)
    rect = (mx, my, ancho - 2 * mx, alto - 2 * my)
    mascara = np.zeros((alto, ancho), np.uint8)
    fondo_mod = np.zeros((1, 65), np.float64)
    objeto_mod = np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(bgr, mascara, rect, fondo_mod, objeto_mod, 4, cv2.GC_INIT_WITH_RECT)
        resultado = np.where((mascara == cv2.GC_FGD) | (mascara == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    except cv2.error:
        resultado = np.zeros((alto, ancho), np.uint8)
    resultado = _limpiar_mascara(resultado)

    cobertura = resultado.mean() / 255
    # Si GrabCut se comió casi toda la foto, imponemos una elipse central que
    # recorta fondo sin perder al animal.
    if 0.78 < cobertura <= 0.92:
        elipse = np.zeros((alto, ancho), np.uint8)
        cv2.ellipse(elipse, (ancho // 2, alto // 2),
                    (int(ancho * 0.45), int(alto * 0.45)), 0, 0, 360, 255, -1)
        candidata = cv2.bitwise_and(resultado, elipse)
        if candidata.mean() / 255 >= 0.08:
            resultado = candidata
    cobertura = resultado.mean() / 255
    if cobertura < 0.08 or cobertura > 0.92:
        resultado = np.zeros((alto, ancho), np.uint8)
        cv2.ellipse(resultado, (ancho // 2, alto // 2), (int(ancho * 0.38), int(alto * 0.42)),
                    0, 0, 360, 255, -1)
    return resultado


# ---------------------------------------------------------------------------
# 2. Descriptores
# ---------------------------------------------------------------------------
def histograma_color(bgr: np.ndarray, mascara: np.ndarray) -> np.ndarray:
    """Histograma 3D en HSV (tono x saturación x brillo), solo dentro del animal."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], mascara, list(BINS_HSV), [0, 180, 0, 256, 0, 256])
    hist = hist.flatten().astype(np.float32)
    return hist / max(hist.sum(), 1e-9)


def colores_dominantes(bgr: np.ndarray, mascara: np.ndarray) -> list[tuple[str, float]]:
    """
    Agrupa los píxeles del animal en K colores con k-means (en Lab, donde la
    distancia se parece a la percepción humana) y nombra cada grupo con el
    color más cercano de PALETA. Devuelve [(nombre, proporción)] ordenado.
    """
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    pixeles = lab[mascara > 0].astype(np.float32)
    if len(pixeles) < K_COLORES * 10:
        return []
    if len(pixeles) > 6000:  # submuestreo fijo para que sea rápido y reproducible
        rng = np.random.default_rng(0)
        pixeles = pixeles[rng.choice(len(pixeles), 6000, replace=False)]
    criterio = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1.0)
    cv2.setRNGSeed(0)
    _, etiquetas, centros = cv2.kmeans(pixeles, K_COLORES, None, criterio, 5, cv2.KMEANS_PP_CENTERS)
    conteo = np.bincount(etiquetas.flatten(), minlength=K_COLORES) / len(etiquetas)

    nombres = list(PALETA)
    refs = np.array(list(PALETA.values()), dtype=np.float32)
    acumulado: dict[str, float] = {}
    for centro, prop in zip(centros, conteo):
        distancias = np.linalg.norm(refs - centro, axis=1)
        nombre = nombres[int(np.argmin(distancias))]
        acumulado[nombre] = acumulado.get(nombre, 0.0) + float(prop)
    return sorted(((n, round(p, 3)) for n, p in acumulado.items()), key=lambda x: -x[1])


def textura_lbp(gris: np.ndarray, mascara: np.ndarray) -> np.ndarray:
    """
    LBP uniforme: cada píxel se compara con 16 vecinos a radio 2 y se codifica
    el patrón (borde, esquina, zona plana...). El histograma de patrones
    describe la textura del pelaje y casi no cambia con la iluminación.
    """
    lbp = local_binary_pattern(gris, LBP_PUNTOS, LBP_RADIO, method="uniform")
    n_bins = LBP_PUNTOS + 2
    hist, _ = np.histogram(lbp[mascara > 0], bins=n_bins, range=(0, n_bins))
    hist = hist.astype(np.float32)
    return hist / max(hist.sum(), 1e-9)


def forma_hog(gris: np.ndarray, mascara: np.ndarray) -> np.ndarray:
    """HOG sobre el recorte del animal: histograma de direcciones de bordes."""
    ys, xs = np.where(mascara > 0)
    if len(xs) == 0:
        recorte = gris
    else:
        recorte = gris[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    recorte = cv2.resize(recorte, (TAM_HOG, TAM_HOG), interpolation=cv2.INTER_AREA)
    vector = hog(recorte, orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2),
                 block_norm="L2-Hys", feature_vector=True).astype(np.float32)
    return vector / max(float(np.linalg.norm(vector)), 1e-9)


def puntos_orb(gris: np.ndarray, mascara: np.ndarray) -> np.ndarray | None:
    """
    AKAZE detecta puntos clave con escalas no lineales y los describe con
    vectores binarios de 61 bytes. Es más robusto que ORB ante cambios de
    escala, rotación y deformaciones leves (como un animal que cambia de
    postura). Las escalas no lineales preservan mejor los bordes, que son
    las marcas que nos interesan (manchas, collar, cambios de color).
    """
    akaze = cv2.AKAZE_create(threshold=AKAZE_UMBRAL)
    _, descriptores = akaze.detectAndCompute(gris, mascara)
    return descriptores


def silueta_hu(mascara: np.ndarray) -> np.ndarray:
    """
    Calcula los 7 Momentos de Hu del contorno del animal.

    Los Momentos de Hu son invariantes a traslación, escala y rotación.
    Capturan la forma global del contorno: si un perro es alargado, rechoncho,
    tiene orejas grandes, etc. Se aplica log(|momento|) para comprimirlos.
    Este descriptor complementa a HOG (que mira bordes internos) porque
    describe la silueta exterior del animal.
    """
    contornos, _ = cv2.findContours(mascara, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contornos:
        return np.zeros(7, dtype=np.float64)
    # Usar el contorno más grande (el animal)
    mayor = max(contornos, key=cv2.contourArea)
    momentos = cv2.moments(mayor)
    hu = cv2.HuMoments(momentos).flatten()
    # Log-transformación: comprime el rango de valores (pueden ser 1e-20 a 1e3)
    hu_log = -np.sign(hu) * np.log10(np.abs(hu) + 1e-30)
    return hu_log


def patron_espacial(bgr: np.ndarray, mascara: np.ndarray) -> np.ndarray:
    """
    7.º descriptor: mapa 4x4 de color medio del animal en espacio Lab.

    La paleta (k-means) dice QUÉ colores tiene, pero no DÓNDE. Dos perros
    marrones con manchas distintas pueden tener la misma paleta; este mapa
    guarda, para cada celda del recorte, el color medio relativo al promedio
    del animal. Al ser relativo, aguanta mejor cambios de iluminación y el
    hecho de que la foto esté más clara o más oscura.

    Devuelve 4*4*3 = 48 valores en [-1, 1] (recortados). Se usa la máscara
    para que el fondo no contamine el promedio de cada celda.
    """
    ys, xs = np.where(mascara > 0)
    if len(xs) == 0:
        return np.zeros(TAM_PATRON * TAM_PATRON * 3, dtype=np.float32)
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    lab = cv2.cvtColor(bgr[y0:y1, x0:x1], cv2.COLOR_BGR2LAB).astype(np.float32)
    dentro = mascara[y0:y1, x0:x1] > 0
    alto, ancho = dentro.shape

    # Celda 4x4 a la que pertenece cada píxel (robusto si el recorte es chico).
    gy = np.minimum((np.arange(alto) * TAM_PATRON) // max(alto, 1), TAM_PATRON - 1)
    gx = np.minimum((np.arange(ancho) * TAM_PATRON) // max(ancho, 1), TAM_PATRON - 1)
    filas = np.repeat(gy[:, None], ancho, axis=1)
    columnas = np.repeat(gx[None, :], alto, axis=0)
    indices = (filas * TAM_PATRON + columnas)[dentro]
    valores = lab[dentro]

    sumas = np.zeros((TAM_PATRON * TAM_PATRON, 3), dtype=np.float32)
    conteos = np.zeros(TAM_PATRON * TAM_PATRON, dtype=np.float32)
    np.add.at(sumas, indices, valores)
    np.add.at(conteos, indices, 1)
    media = valores.mean(axis=0)
    # 64 unidades Lab ~ una diferencia de color claramente visible.
    relativo = (sumas / np.maximum(conteos[:, None], 1) - media) / 64.0
    return np.clip(relativo, -1.0, 1.0).astype(np.float32).flatten()


def marcas_claras(bgr: np.ndarray, mascara: np.ndarray) -> np.ndarray:
    """
    8.º descriptor: pelaje claro en patas y pecho, medido como exceso sobre el
    promedio del animal.

    Un perro negro con patas blancas y otro negro sin ellas tienen paletas y
    mapas de color parecidos si el fondo contamina la máscara. Este descriptor
    mira solo tres zonas: parte baja (patas), parte alta central (pecho) y el
    total. Guarda (zona - total) para que dos animales uniformemente claros no
    se confundan solo por ser claros: lo que importa es el contraste local.
    """
    ys, xs = np.where(mascara > 0)
    if len(xs) == 0:
        return np.zeros(3, dtype=np.float32)
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    lab = cv2.cvtColor(bgr[y0:y1, x0:x1], cv2.COLOR_BGR2LAB)
    dentro = mascara[y0:y1, x0:x1] > 0
    claro = (lab[..., 0] > UMBRAL_CLARO) & dentro
    total = float(claro[dentro].mean()) if dentro.any() else 0.0

    alto, ancho = dentro.shape
    filas = np.arange(alto)[:, None]
    columnas = np.arange(ancho)[None, :]
    patas = dentro & (filas >= int(alto * 0.60))
    pecho = dentro & (filas < int(alto * 0.45)) & \
            (columnas >= int(ancho * 0.25)) & (columnas < int(ancho * 0.75))
    f_patas = float(claro[patas].mean()) if patas.any() else total
    f_pecho = float(claro[pecho].mean()) if pecho.any() else total
    return np.array([f_patas - total, f_pecho - total, total], dtype=np.float32)


def perfil_silueta(mascara: np.ndarray) -> np.ndarray:
    """
    Perfil 1D del animal: ancho relativo en 8 franjas de altura + proporciones.

    Es sensible a la perspectiva (no es un filtro), pero normalizado por la
    altura del recorte sirve como pista débil: un perro alargado y otro
    rechoncho tienen perfiles muy distintos aunque el fondo cambie.
    """
    ys, xs = np.where(mascara > 0)
    if len(xs) == 0:
        return np.zeros(10, dtype=np.float32)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    corte = mascara[y0:y1, x0:x1] > 0
    alto, ancho = corte.shape
    anchos = np.array([corte[i * alto // 8:(i + 1) * alto // 8].sum() / max(alto / 8, 1)
                       for i in range(8)], dtype=np.float32)
    maximo = max(float(anchos.max()), 1.0)
    anchos = anchos / maximo
    compactacion = float(corte.sum()) / max(alto * ancho, 1)
    proporcion = float(ancho / max(alto, 1))
    return np.concatenate([anchos, [min(proporcion / 3.0, 1.0), min(compactacion / 0.8, 1.0)]]).astype(np.float32)


def sim_perfil(a: np.ndarray | None, b: np.ndarray | None) -> float:
    if a is None or b is None or a.shape != b.shape:
        return 0.0
    return float(max(0.0, 1.0 - float(np.abs(a - b).mean()) / 1.5))


def resumir_rasgos(paleta, gris, mascara) -> dict:
    """Traduce los números a rasgos que una persona puede revisar."""
    rasgos = {"color_principal": None, "colores_secundarios": None,
              "patron_pelaje": None, "textura_pelaje": None}
    if paleta:
        rasgos["color_principal"] = paleta[0][0]
        secundarios = [n for n, p in paleta[1:] if p >= 0.12]
        rasgos["colores_secundarios"] = ", ".join(secundarios) or None
        significativos = [p for _, p in paleta if p >= 0.12]
        rasgos["patron_pelaje"] = {0: "sólido", 1: "sólido", 2: "bicolor"}.get(len(significativos), "tricolor")
    # Energía de bordes dentro del animal: pelaje liso vs. con mucho detalle.
    bordes = cv2.Canny(gris, 60, 160)
    densidad = (bordes[mascara > 0] > 0).mean() if (mascara > 0).any() else 0
    rasgos["textura_pelaje"] = "lisa" if densidad < 0.06 else ("media" if densidad < 0.14 else "marcada")
    return rasgos


# ---------------------------------------------------------------------------
# Función principal
# ---------------------------------------------------------------------------
def extraer(imagen: Image.Image, devolver_visual: bool = False, sin_fondo: bool = False):
    """
    Extrae la huella de una foto. Opcionalmente devuelve una imagen explicativa.

    sin_fondo=True se usa cuando la persona ya recortó la foto al animal: la
    imagen completa es la máscara y se omite GrabCut, para que el fondo no
    contamine los descriptores.
    """
    rgb = normalizar_imagen(imagen, LADO_TRABAJO)
    bgr = balance_blancos(cv2.cvtColor(np.array(rgb), cv2.COLOR_RGB2BGR))
    if sin_fondo:
        mascara = np.full(bgr.shape[:2], 255, dtype=np.uint8)
        mascara[:3, :] = mascara[-3:, :] = 0
        mascara[:, :3] = mascara[:, -3:] = 0
    else:
        mascara = segmentar_animal(bgr)
    gris = preparar_gris_clahe(bgr)  # CLAHE en vez de equalizeHist

    paleta = colores_dominantes(bgr, mascara)
    textura = textura_lbp(gris, mascara)
    huella = Huella(
        hist_color=histograma_color(bgr, mascara),
        paleta=paleta,
        textura=textura,
        forma=forma_hog(gris, mascara),
        orb=puntos_orb(gris, mascara),
        silueta=silueta_hu(mascara),
        patron=patron_espacial(bgr, mascara),
        claras=marcas_claras(bgr, mascara),
        raza=raza_mod.probabilidades(imagen),
        perfil=perfil_silueta(mascara),
        cnn=raza_mod.embedding_identidad(recorte_animal(imagen, mascara)),
        rasgos=resumir_rasgos(paleta, gris, mascara),
        cobertura_mascara=round(float(mascara.mean() / 255), 3),
    )
    if huella.raza is not None:
        huella.rasgos["raza_estimada"] = raza_mod.nombre(huella.raza)
    if devolver_visual:
        return huella, imagen_explicativa(bgr, mascara, paleta)
    return huella


def recorte_animal(imagen: Image.Image, mascara: np.ndarray, margen: float = 0.05) -> Image.Image:
    """
    Recorta la foto original al rectángulo que encierra la máscara (con margen).

    La máscara se calculó sobre la foto reducida a LADO_TRABAJO; las coordenadas
    se escalan a la resolución original para que la CNN reciba todo el detalle
    (importa cuando el animal sale chico en la foto).
    """
    original = normalizar_imagen(imagen, max(imagen.size))   # orienta y pasa a RGB, sin reducir
    ys, xs = np.where(mascara > 0)
    if len(xs) == 0:
        return original
    alto, ancho = mascara.shape
    sx, sy = original.width / ancho, original.height / alto
    mx, my = ancho * margen, alto * margen
    return original.crop((int(max(0, xs.min() - mx) * sx), int(max(0, ys.min() - my) * sy),
                          int(min(ancho, xs.max() + 1 + mx) * sx), int(min(alto, ys.max() + 1 + my) * sy)))


def sim_cnn(a: np.ndarray | None, b: np.ndarray | None) -> float:
    """Similitud coseno entre dos huellas CNN (0 a 1). Sin huella, 0."""
    if a is None or b is None or a.shape != b.shape:
        return 0.0
    return float(np.clip(np.dot(a, b), 0.0, 1.0))


def imagen_explicativa(bgr, mascara, paleta) -> Image.Image:
    """Foto con el fondo atenuado + barra con los colores dominantes."""
    atenuado = (bgr * 0.25 + 40).astype(np.uint8)
    vista = np.where(mascara[..., None] > 0, bgr, atenuado)
    contornos, _ = cv2.findContours(mascara, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(vista, contornos, -1, (80, 200, 120), 2)

    ancho = vista.shape[1]
    barra = np.full((28, ancho, 3), 255, np.uint8)
    x = 0
    for i, (nombre, prop) in enumerate(paleta):
        fin = ancho if i == len(paleta) - 1 else min(ancho, x + round(prop * ancho))
        lab = np.uint8([[PALETA[nombre]]])
        color = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)[0, 0].tolist()
        barra[:, x:fin] = color
        x = fin
    salida = np.vstack([vista, barra])
    return Image.fromarray(cv2.cvtColor(salida, cv2.COLOR_BGR2RGB))


# ---------------------------------------------------------------------------
# 3. Comparación
# ---------------------------------------------------------------------------
def sim_histograma(a: np.ndarray, b: np.ndarray) -> float:
    """Intersección de histogramas: suma de mínimos (1 = idénticos)."""
    return float(np.minimum(a, b).sum())


def sim_paleta(a, b) -> float:
    """Proporción de color compartida entre dos paletas nombradas."""
    da, db = dict(a), dict(b)
    return float(sum(min(da.get(n, 0), db.get(n, 0)) for n in set(da) | set(db)))


def sim_coseno(a: np.ndarray, b: np.ndarray) -> float:
    if a.shape != b.shape:
        return 0.0
    return float(max(0.0, min(1.0, np.dot(a, b))))


def _razon_emparejamientos_orb(emparejador, a: np.ndarray, b: np.ndarray) -> float:
    buenos = 0
    for par in emparejador.knnMatch(a, b, k=2):
        if len(par) == 2 and par[0].distance < 0.75 * par[1].distance:
            buenos += 1
    # 15 % de puntos emparejados ya es una coincidencia fuerte en fotos distintas.
    return float(min(1.0, buenos / (0.15 * min(len(a), len(b)))))


def sim_orb(a, b) -> float:
    """
    Fracción simétrica de puntos con pareja confiable. Se usa la prueba de
    razón de Lowe: una pareja vale si es claramente mejor que la segunda opción.
    AKAZE usa descriptores binarios, así que seguimos con NORM_HAMMING.
    """
    if a is None or b is None or len(a) < 8 or len(b) < 8:
        return 0.0
    # Asegurar que ambos descriptores tengan el mismo ancho (compatibilidad ORB↔AKAZE)
    if a.shape[1] != b.shape[1]:
        return 0.0
    emparejador = cv2.BFMatcher(cv2.NORM_HAMMING)
    return 0.5 * (_razon_emparejamientos_orb(emparejador, a, b) + _razon_emparejamientos_orb(emparejador, b, a))


def sim_silueta(a: np.ndarray, b: np.ndarray) -> float:
    """
    Similitud entre dos vectores de Momentos de Hu (log-transformados).

    Se usa la distancia euclidiana normalizada: valores cercanos a 1 indican
    siluetas muy parecidas (ej. dos perros de la misma raza en postura
    similar). Es robusto a escala, rotación y espejo.
    """
    if a.shape != b.shape:
        return 0.0
    dist = float(np.linalg.norm(a - b))
    # Escalar la distancia a [0, 1]: distancias típicas entre animales van de 0 a ~15
    return float(max(0.0, 1.0 - dist / 15.0))


def sim_patron(a: np.ndarray, b: np.ndarray) -> float:
    """
    Similitud entre dos mapas espaciales de color.

    Se compara celda por celda con diferencia media absoluta: 0 de diferencia
    da 1.0 y una diferencia media de 2 (128 unidades Lab) da 0.0. A diferencia
    del coseno, no considera "parecidos" dos mapas planos sin información.
    """
    if a.shape != b.shape:
        return 0.0
    return float(max(0.0, 1.0 - float(np.abs(a - b).mean()) / 2.0))


def sim_claras(a: np.ndarray, b: np.ndarray) -> float:
    """Similitud entre los contrastes de pelaje claro; 1 = mismas marcas."""
    if a.shape != b.shape:
        return 0.0
    return float(max(0.0, 1.0 - float(np.abs(a - b).mean()) / 0.5))


def sim_raza(a: np.ndarray | None, b: np.ndarray | None) -> float:
    """Producto escalar de dos distribuciones de raza (0 a 1)."""
    return raza_mod.similitud(a, b)


def comparar(a: Huella, b: Huella, pesos: dict | None = None) -> dict:
    """Devuelve la similitud por descriptor y el puntaje combinado (0 a 1)."""
    pesos = pesos or PESOS
    total = sum(pesos.get(k, 0) for k in DESCRIPTORES)
    if total <= 0:
        raise ValueError("La suma de los pesos debe ser mayor que cero.")
    partes = {
        "color": sim_histograma(a.hist_color, b.hist_color),
        "paleta": sim_paleta(a.paleta, b.paleta),
        "textura": sim_histograma(a.textura, b.textura),
        "forma": sim_coseno(a.forma, b.forma),
        "marcas": sim_orb(a.orb, b.orb),
        "silueta": sim_silueta(a.silueta, b.silueta),
        "patron": sim_patron(a.patron, b.patron),
        "claras": sim_claras(a.claras, b.claras),
        "raza": sim_raza(a.raza, b.raza),
        "perfil": sim_perfil(a.perfil, b.perfil),
        DESCRIPTOR_CNN: sim_cnn(a.cnn, b.cnn),
    }
    if MODELO is not None:
        partes["puntaje"] = MODELO.probabilidad(partes)
        partes["metodo"] = "modelo"
    else:
        partes["puntaje"] = sum(pesos.get(k, 0) * partes[k] for k in DESCRIPTORES) / total
        partes["metodo"] = "pesos"
    return partes


# ---------------------------------------------------------------------------
# Modelo base (para comparar en el informe)
# ---------------------------------------------------------------------------
def extraer_base(imagen: Image.Image) -> np.ndarray:
    """Modelo base: histograma HSV de TODA la foto, sin aislar al animal."""
    bgr = preparar_imagen(imagen)
    return histograma_color(bgr, None)


def comparar_base(a: np.ndarray, b: np.ndarray) -> float:
    return sim_histograma(a, b)
