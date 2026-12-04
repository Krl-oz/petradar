"""
Catálogo de PetRadar en SQLite: publicaciones (mascotas perdidas y animales
vistos), búsqueda de candidatos y registro de avistamientos con ubicación.
"""

from __future__ import annotations

import csv
import json
import os
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from PIL import Image

from . import contexto, extractor, raza as raza_mod

DATA_DIR = Path(os.environ.get("PETRADAR_DATA", Path(__file__).resolve().parent.parent / "datos_app"))
FOTOS_DIR = DATA_DIR / "fotos"
DB_PATH = DATA_DIR / "petradar.sqlite"
TZ = ZoneInfo("America/Santiago")
UMBRAL_INICIAL = 0.55   # se reemplaza por el valor calibrado en evaluar.py
VERSION_EXTRACTOR = "clasico-v8"   # perfil de silueta (pista débil)


@contextmanager
def conexion():
    con = sqlite3.connect(DB_PATH, timeout=30)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")
    try:
        yield con
        con.commit()
    except Exception:
        con.rollback()
        raise
    finally:
        con.close()


def iniciar():
    FOTOS_DIR.mkdir(parents=True, exist_ok=True)
    with conexion() as con:
        con.executescript("""
        CREATE TABLE IF NOT EXISTS publicaciones (
            id TEXT PRIMARY KEY,
            tipo TEXT NOT NULL CHECK (tipo IN ('perdido', 'visto')),
            nombre TEXT NOT NULL,
            especie TEXT NOT NULL CHECK (especie IN ('perro', 'gato')),
            comuna TEXT NOT NULL,
            lugar TEXT NOT NULL,
            fecha_local TEXT NOT NULL,
            contacto TEXT,
            foto TEXT NOT NULL,
            huella_json TEXT NOT NULL,
            version_extractor TEXT NOT NULL,
            creado_utc TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS coincidencias (
            id TEXT PRIMARY KEY,
            publicacion_id TEXT NOT NULL REFERENCES publicaciones(id),
            avistamiento_id TEXT REFERENCES publicaciones(id),
            puntaje REAL NOT NULL,
            estado TEXT NOT NULL,
            creado_utc TEXT NOT NULL
        );
        """)
    # CREATE TABLE IF NOT EXISTS no agrega columnas a una base ya existente.
    with conexion() as con:
        columnas = {fila["name"] for fila in con.execute("PRAGMA table_info(publicaciones)")}
        if "senia" not in columnas:
            con.execute("ALTER TABLE publicaciones ADD COLUMN senia TEXT NOT NULL DEFAULT ''")
        if "huellas_json" not in columnas:
            con.execute("ALTER TABLE publicaciones ADD COLUMN huellas_json TEXT NOT NULL DEFAULT '[]'")
    migrar_huellas()


def faltan_huellas_cnn() -> bool:
    """True si alguna publicación guardada no tiene huella CNN (9.º descriptor)."""
    with conexion() as con:
        filas = con.execute("SELECT huella_json FROM publicaciones").fetchall()
    return any(json.loads(f["huella_json"]).get("cnn") is None for f in filas)


def migrar_huellas(forzar: bool = False) -> int:
    """Recalcula las huellas guardadas con otra versión del extractor."""
    with conexion() as con:
        consulta = "SELECT id, foto FROM publicaciones"
        filas = (con.execute(consulta).fetchall() if forzar else
                 con.execute(consulta + " WHERE version_extractor <> ?",
                             (VERSION_EXTRACTOR,)).fetchall())
    migradas = 0
    for fila in filas:
        ruta = FOTOS_DIR / fila["foto"]
        if not ruta.exists():
            continue
        with Image.open(ruta) as imagen:
            huella = extractor.extraer(imagen)
        with conexion() as con:
            if forzar:
                # Reentrenar no cambia el extractor: se conservan las vistas extra.
                con.execute(
                    "UPDATE publicaciones SET huella_json=?, version_extractor=? WHERE id=?",
                    (json.dumps(huella.a_dict()), VERSION_EXTRACTOR, fila["id"]))
            else:
                # Las vistas extra no se pueden recalcular (solo guardamos su
                # huella). Si cambió el extractor, es más seguro descartarlas
                # que comparar con datos incompatibles.
                con.execute(
                    "UPDATE publicaciones SET huella_json=?, huellas_json='[]', "
                    "version_extractor=? WHERE id=?",
                    (json.dumps(huella.a_dict()), VERSION_EXTRACTOR, fila["id"]))
        migradas += 1
    return migradas


def ahora_local() -> str:
    return datetime.now(TZ).strftime("%Y-%m-%d %H:%M")


def validar_fecha(texto: str) -> str:
    try:
        fecha = datetime.strptime((texto or "").strip(), "%Y-%m-%d %H:%M").replace(tzinfo=TZ)
    except ValueError as e:
        raise ValueError("Usa el formato AAAA-MM-DD HH:MM, por ejemplo 2026-11-28 18:30.") from e
    if fecha > datetime.now(TZ):
        raise ValueError("La fecha no puede estar en el futuro.")
    return fecha.strftime("%Y-%m-%d %H:%M")


def guardar_foto(imagen: Image.Image) -> str:
    foto = extractor.normalizar_imagen(imagen, 900)
    nombre = uuid.uuid4().hex + ".jpg"
    foto.save(FOTOS_DIR / nombre, quality=88)
    return nombre


def publicar(imagen, huella: extractor.Huella, tipo, nombre, especie, comuna, lugar,
             fecha, contacto="", con=None, senia="", vistas=None) -> str:
    if imagen is None:
        raise ValueError("Falta la foto del animal.")
    tipo = (tipo or "").strip().lower()
    especie = (especie or "").strip().lower()
    if tipo not in {"perdido", "visto"}:
        raise ValueError("Indica si la mascota se perdió o si la viste en la calle.")
    if especie not in {"perro", "gato"}:
        raise ValueError("Selecciona perro o gato.")
    if not (comuna or "").strip() or not (lugar or "").strip():
        raise ValueError("Completa la comuna y una referencia del lugar.")
    fecha = validar_fecha(fecha)
    identificador = uuid.uuid4().hex[:10]
    nombre_limpio = (nombre or "").strip()[:80] or "Sin nombre"
    fila = (identificador, tipo, nombre_limpio, especie,
            comuna.strip()[:80], lugar.strip()[:300], fecha, (contacto or "").strip()[:120],
            (senia or "").strip()[:160],
            guardar_foto(imagen), json.dumps(huella.a_dict()),
            json.dumps([v.a_dict() for v in (vistas or [])]), VERSION_EXTRACTOR,
            datetime.now(timezone.utc).isoformat())
    sql = """INSERT INTO publicaciones
             (id, tipo, nombre, especie, comuna, lugar, fecha_local, contacto, senia,
              foto, huella_json, huellas_json, version_extractor, creado_utc)
             VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)"""
    if con is not None:
        con.execute(sql, fila)
    else:
        with conexion() as c:
            c.execute(sql, fila)
    return identificador


def buscar(huella: extractor.Huella | list[extractor.Huella], especie: str,
           tipo_objetivo: str, umbral: float, top: int | None = 3, *,
           senia: str = "", comuna: str = "", fecha: str = "", delta: float = 0.0,
           piso: float = 0.0) -> list[dict]:
    """
    Compara una o varias huellas con cada publicación del tipo y especie pedidos.

    Con varias fotos de consulta (por ejemplo, una de casa y otra de la calle)
    se prueba cada combinación consulta × vista y se conserva la mejor. También
    se guarda en ``consulta`` el índice de la foto que produjo ese mejor puntaje.

    Al puntaje visual se le aplican dos factores opcionales (ver contexto.py):
    la seña particular escrita y la cercanía comuna/fecha. Lo que falte queda
    neutro, así que el buscador funciona igual sin esos datos.
    """
    if top is not None and top <= 0:
        return []
    consultas = list(huella) if isinstance(huella, (list, tuple)) else [huella]
    if not consultas:
        return []
    with conexion() as con:
        filas = con.execute(
            "SELECT * FROM publicaciones WHERE tipo=? AND especie=? AND version_extractor=?",
            (tipo_objetivo, especie, VERSION_EXTRACTOR)).fetchall()
    resultados = []
    for fila in filas:
        vistas = [extractor.Huella.desde_dict(json.loads(fila["huella_json"]))]
        try:
            # `publicar` guarda una lista de objetos; versiones antiguas podían
            # guardar cada huella como texto JSON. Se aceptan ambos formatos.
            for guardada in json.loads(fila["huellas_json"] or "[]"):
                if isinstance(guardada, str):
                    guardada = json.loads(guardada)
                vistas.append(extractor.Huella.desde_dict(guardada))
        except Exception:
            pass
        # Varias fotos: se prueba cada combinación y se conserva la mejor.
        partes = None
        mejor_vista = vistas[0]
        mejor_consulta = 0
        for iq, consulta in enumerate(consultas):
            for vista in vistas:
                candidata = extractor.comparar(consulta, vista)
                if partes is None or candidata["puntaje"] > partes["puntaje"]:
                    partes, mejor_vista, mejor_consulta = candidata, vista, iq
        otra = mejor_vista
        sim_senia = contexto.sim_senia(senia, fila["senia"])
        f_senia = contexto.factor_senia(sim_senia)
        f_contexto = contexto.factor_contexto(
            comuna, fecha, fila["comuna"], fila["fecha_local"], tipo_objetivo)
        # La raza se muestra como pista, pero medimos que cualquier factor
        # basado en ella degrada la coincidencia (6/8 -> 5/8). Se desactiva.
        f_raza = 1.0
        # Perfil de silueta: pista débil (máximo 10% de penalización).
        f_perfil = 0.90 + 0.10 * float(partes.get("perfil", 0.0))
        item = dict(fila)
        item.pop("huella_json")
        item.update(partes)
        item["puntaje_visual"] = partes["puntaje"]
        item["sim_senia"] = sim_senia
        item["factor_senia"] = f_senia
        item["factor_contexto"] = f_contexto
        item["factor_raza"] = f_raza
        item["factor_perfil"] = f_perfil
        item["puntaje"] = partes["puntaje"] * f_senia * f_contexto * f_raza * f_perfil
        item["consulta"] = mejor_consulta
        item["rasgos"] = otra.rasgos
        item["raza_nombre"] = raza_mod.nombre(otra.raza)
        item["raza_conf"] = round(float(otra.raza.max()), 3) if otra.raza is not None else 0.0
        item["sobre_umbral"] = item["puntaje"] >= umbral
        resultados.append(item)
    resultados.sort(key=lambda r: r["puntaje"], reverse=True)
    # Regla de candidato dominante (calibrada en evaluar.py): el primero puede
    # aceptarse aunque esté bajo el umbral si supera el piso y aventaja al 2.º.
    if delta > 0 and resultados:
        primero = resultados[0]
        segundo = resultados[1] if len(resultados) > 1 else None
        if (primero["puntaje"] >= piso and
                (segundo is None or primero["puntaje"] - segundo["puntaje"] >= delta)):
            primero["dominante"] = True
            primero["sobre_umbral"] = True
    return resultados if top is None else resultados[:top]


def registrar_avistamiento(imagen, huella, publicacion_id, puntaje, comuna, lugar, fecha,
                           senia="") -> tuple[str, str]:
    """Guarda el avistamiento (con su ubicación) y lo vincula a la mascota perdida."""
    with conexion() as con:
        perdida = con.execute("SELECT * FROM publicaciones WHERE id=?", (publicacion_id,)).fetchone()
        if perdida is None or perdida["tipo"] != "perdido":
            raise ValueError("La publicación seleccionada ya no está disponible.")
        avistamiento = publicar(imagen, huella, "visto", "Avistamiento de " + perdida["nombre"],
                                perdida["especie"], comuna, lugar, fecha, con=con,
                                senia=senia or perdida["senia"])
        coincidencia = uuid.uuid4().hex[:10]
        con.execute("INSERT INTO coincidencias VALUES (?,?,?,?,?,?)", (
            coincidencia, publicacion_id, avistamiento, float(puntaje),
            "Por verificar por la familia", datetime.now(timezone.utc).isoformat()))
    return avistamiento, coincidencia


def avistamientos_de(publicacion_id: str) -> list[dict]:
    with conexion() as con:
        filas = con.execute("""
            SELECT p.comuna, p.lugar, p.fecha_local, p.senia, c.puntaje, c.estado
            FROM coincidencias c JOIN publicaciones p ON p.id = c.avistamiento_id
            WHERE c.publicacion_id=? ORDER BY p.fecha_local DESC""", (publicacion_id,)).fetchall()
    return [dict(f) for f in filas]


def listar(tipo: str | None = None) -> list[dict]:
    with conexion() as con:
        if tipo:
            filas = con.execute("SELECT * FROM publicaciones WHERE tipo=? ORDER BY creado_utc DESC", (tipo,))
        else:
            filas = con.execute("SELECT * FROM publicaciones ORDER BY creado_utc DESC")
        return [dict(f) for f in filas.fetchall()]


def cargar_catalogo_demo(carpeta: Path) -> int:
    """
    Carga un catálogo inicial desde carpeta/catalogo.csv (columnas: archivo,
    nombre, especie, tipo, comuna, lugar, fecha, contacto). Solo se carga si la
    base está vacía, así la demo en la web parte con datos.
    """
    archivo = carpeta / "catalogo.csv"
    if not archivo.exists():
        return 0
    with conexion() as con:
        if con.execute("SELECT COUNT(*) FROM publicaciones").fetchone()[0]:
            return 0
    cargadas = 0
    with open(archivo, encoding="utf-8") as f:
        for fila in csv.DictReader(f):
            ruta = carpeta / fila["archivo"].strip()
            if not ruta.exists():
                continue
            recortado = fila.get("recortado", "").strip().lower() in {"1", "si", "true"}
            with Image.open(ruta) as imagen:
                publicar(imagen, extractor.extraer(imagen, sin_fondo=recortado),
                         fila.get("tipo") or "perdido", fila["nombre"], fila["especie"],
                         fila["comuna"], fila["lugar"], fila["fecha"],
                         fila.get("contacto") or "", senia=fila.get("senia") or "")
            cargadas += 1
    return cargadas
