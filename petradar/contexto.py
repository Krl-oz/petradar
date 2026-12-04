"""
Seña particular escrita y contexto del avistamiento.

Son pistas que NO salen de la foto, por eso viven fuera de extractor.py:

  * La **seña particular** es un texto libre que escriben tanto la familia
    como quien ve el animal ("collar rojo", "mancha blanca en el hocico").
    Dos señas parecidas refuerzan la coincidencia; dos señas contradictorias
    la penalizan. Si alguna falta, no se aplica nada (factor 1.0).

  * El **contexto** usa comuna y fecha. Un avistamiento plausible ocurre
    cerca del lugar donde se perdió la mascota y después de esa fecha.
    Es un prior, nunca una prueba de identidad.

Ambos devuelven un factor multiplicador entre 0 y 1 que catalogo.buscar()
aplica al puntaje visual. Así la calibración de los descriptores de la foto
sigue siendo independiente de estos datos opcionales.
"""

from __future__ import annotations

import re
import unicodedata
from datetime import datetime
from math import asin, cos, radians, sin, sqrt

# Coordenadas aproximadas (lat, lon) de comunas del catálogo demo y cercanas.
# Si una comuna no está en este diccionario, la distancia se considera neutra.
COMUNAS: dict[str, tuple[float, float]] = {
    "santiago": (-33.4489, -70.6693),
    "ñunoa": (-33.4567, -70.5980),
    "nunoa": (-33.4567, -70.5980),
    "providencia": (-33.4264, -70.6157),
    "maipu": (-33.5170, -70.7436),
    "la florida": (-33.5170, -70.5980),
    "las condes": (-33.4030, -70.5560),
    "macul": (-33.4930, -70.5850),
    "pudahuel": (-33.4660, -70.7480),
    "la reina": (-33.4350, -70.5680),
    "peñalolen": (-33.4940, -70.5600),
    "penalolen": (-33.4940, -70.5600),
    "san miguel": (-33.5010, -70.6470),
    "estacion central": (-33.4480, -70.6800),
    "cerro navia": (-33.4540, -70.7100),
    "quilicura": (-33.3630, -70.6190),
}

COLORES_TEXTO = {
    "negro", "negra", "blanco", "blanca", "gris", "cafe", "café", "cafes",
    "marron", "marrón", "dorado", "dorada", "rojizo", "rojiza", "naranja",
    "crema", "rojo", "roja", "azul", "verde", "amarillo", "amarilla",
}
NEGACIONES = {"sin", "no", "nunca", "con_sin"}
STOPWORDS = NEGACIONES | {"con", "tiene", "lleva", "un", "una", "el", "la", "de", "y", "muy"}


def normalizar(texto: str | None) -> str:
    """Quita tildes y caracteres raros para comparar señas escritas a mano."""
    if not texto:
        return ""
    descompuesto = unicodedata.normalize("NFKD", str(texto))
    ascii_txt = "".join(c for c in descompuesto if not unicodedata.combining(c)).lower()
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", ascii_txt)).strip()


def tokens_senia(texto: str | None) -> tuple[set[str], set[str]]:
    """
    Devuelve (palabras afirmadas, palabras negadas).

    En "perro sin collar, mancha blanca": afirmadas = {perro, mancha, blanca},
    negadas = {collar}. Detectar la negación evita creer que coinciden
    "sin collar" y "collar rojo".
    """
    palabras = normalizar(texto).split()
    negadas = {palabras[i + 1] for i, palabra in enumerate(palabras[:-1]) if palabra in NEGACIONES}
    afirmadas = set(palabras) - negadas - STOPWORDS
    return afirmadas, negadas


def sim_senia(a: str | None, b: str | None) -> float | None:
    """
    Parecido entre dos señas, de 0 a 1. Devuelve None si falta información.

    Combina solapamiento de palabras con solapamiento de colores mencionados.
    Una afirmación que contradice una negación (por ejemplo "collar rojo" vs
    "sin collar") se considera una coincidencia nula.
    """
    if not normalizar(a) or not normalizar(b):
        return None
    ta, na = tokens_senia(a)
    tb, nb = tokens_senia(b)
    if not ta and not tb and not na and not nb:
        return None
    if (ta & nb) or (tb & na):
        return 0.0
    union = ta | tb
    jaccard = len(ta & tb) / len(union) if union else 0.0
    ca, cb = ta & COLORES_TEXTO, tb & COLORES_TEXTO
    if ca and cb:
        jaccard = 0.5 * jaccard + 0.5 * (len(ca & cb) / len(ca | cb))
    return float(max(0.0, min(1.0, jaccard)))


def factor_senia(similitud: float | None) -> float:
    """Traduce el parecido de la seña a un multiplicador (1.0 = no cambia)."""
    if similitud is None:
        return 1.0
    if similitud >= 0.6:
        return 1.0
    # Seña distinta: penalización suave; seña contradictoria: penalización fuerte.
    return float(0.55 + 0.75 * max(0.0, similitud))


def distancia_comunas(a: str | None, b: str | None) -> float | None:
    """Distancia en km entre dos comunas; None si alguna no se conoce."""
    ka, kb = normalizar(a), normalizar(b)
    if not ka or not kb:
        return None
    pa, pb = COMUNAS.get(ka), COMUNAS.get(kb)
    if pa is None or pb is None:
        return None
    lat1, lon1, lat2, lon2 = map(radians, (*pa, *pb))
    dlat, dlon = lat2 - lat1, lon2 - lon1
    h = sin(dlat / 2) ** 2 + cos(lat1) * cos(lat2) * sin(dlon / 2) ** 2
    return float(6371.0 * 2 * asin(sqrt(h)))


def parse_fecha(texto: str | None):
    if not texto:
        return None
    try:
        return datetime.strptime(str(texto).strip(), "%Y-%m-%d %H:%M")
    except ValueError:
        return None


def factor_contexto(comuna_consulta: str | None, fecha_consulta: str | None,
                    comuna_candidato: str | None, fecha_candidato: str | None,
                    tipo_objetivo: str) -> float:
    """
    Factor por distancia y tiempo entre la publicación perdida y el avistamiento.

    tipo_objetivo="perdido" significa que el candidato es la mascota perdida
    y la consulta es el avistamiento; al revés para "visto". Los datos que
    faltan no penalizan (factor neutro 1.0).
    """
    if tipo_objetivo == "perdido":
        perdida = (comuna_candidato, fecha_candidato)
        visto = (comuna_consulta, fecha_consulta)
    else:
        perdida = (comuna_consulta, fecha_consulta)
        visto = (comuna_candidato, fecha_candidato)

    f_tiempo = 1.0
    fecha_p, fecha_v = parse_fecha(perdida[1]), parse_fecha(visto[1])
    if fecha_p is not None and fecha_v is not None:
        dias = (fecha_v - fecha_p).total_seconds() / 86400.0
        if dias < -1:
            f_tiempo = 0.55      # el avistamiento es anterior a la pérdida
        elif dias <= 30:
            f_tiempo = 1.0
        elif dias <= 90:
            f_tiempo = 0.80
        else:
            f_tiempo = 0.60

    f_distancia = 1.0
    distancia = distancia_comunas(perdida[0], visto[0])
    if distancia is not None:
        if distancia <= 5:
            f_distancia = 1.0
        elif distancia <= 15:
            f_distancia = 0.90
        elif distancia <= 40:
            f_distancia = 0.75
        else:
            f_distancia = 0.60
    return float(f_tiempo * f_distancia)
