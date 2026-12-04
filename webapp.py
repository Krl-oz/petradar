"""
PetRadar · interfaz web propia (FastAPI).

Alternativa a app.py (Gradio): envía la foto original al servidor, sin
conversiones a webp, para que la imagen que analiza el modelo sea exactamente
la misma que se usó al entrenar.

Ejecutar:  python webapp.py     -> http://localhost:7861
"""

from __future__ import annotations

import hashlib
import io
import json
import threading
import uuid
from collections import defaultdict
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from PIL import Image, ImageOps

import entrenar
from petradar import catalogo, extractor, modelo as modelo_mod, raza as raza_mod

RAIZ = Path(__file__).resolve().parent
WEB = RAIZ / "web"

UMBRAL = catalogo.UMBRAL_INICIAL
DELTA = PISO = 0.0
calibracion = RAIZ / "calibracion.json"
if calibracion.exists():
    datos = json.loads(calibracion.read_text(encoding="utf-8"))
    pesos = {k: float(v) for k, v in datos.get("pesos", {}).items() if k in extractor.PESOS}
    if sum(pesos.values()) > 0:
        extractor.PESOS.update(pesos)
    UMBRAL = float(datos.get("umbral", UMBRAL))

def aplicar_modelo():
    """Carga el modelo entrenado y actualiza umbral y regla de aceptación."""
    global MODELO, UMBRAL, DELTA, PISO
    MODELO = modelo_mod.cargar()
    if MODELO is not None:
        extractor.MODELO = MODELO
        UMBRAL = MODELO.umbral
        DELTA = float(MODELO.info.get("delta", 0.0))
        PISO = float(MODELO.info.get("piso", 0.0))


def datos_desactualizados() -> bool:
    """True si cambiaron las fotos o los descriptores disponibles desde el último entrenamiento.

    Por ejemplo, si se instala PyTorch después de entrenar, el modelo se
    reentrena para incorporar la huella CNN como 9.º descriptor.
    """
    return (MODELO is None or MODELO.info.get("datos_firma") != entrenar.firma_datos()
            or MODELO.descriptores != modelo_mod.descriptores_disponibles())


def reentrenar() -> dict:
    """Reentrena con los datos actuales, sincroniza la BD y recarga el modelo."""
    with REENTRENAR_LOCK:
        resultado = entrenar.main()
        aplicar_modelo()
        return resultado


raza_mod.cargar()   # CNN local: raza informativa y huella de identidad (si hay PyTorch)
catalogo.iniciar()
catalogo.cargar_catalogo_demo(RAIZ / "datos" / "catalogo")
aplicar_modelo()
REENTRENAR_LOCK = threading.Lock()
if datos_desactualizados():
    # Primera vez, o cambiaron los datos mientras la app estaba apagada.
    print("[PetRadar Web] Datos cambiados: reentrenando modelo…", flush=True)
    reentrenar()
if MODELO is not None and extractor.DESCRIPTOR_CNN in MODELO.descriptores \
        and catalogo.faltan_huellas_cnn():
    # Publicaciones guardadas antes de la huella CNN: se recalculan una vez.
    print("[PetRadar Web] Calculando huellas CNN de las publicaciones…", flush=True)
    catalogo.migrar_huellas(forzar=True)
SESIONES: dict[str, dict] = {}

app = FastAPI(title="PetRadar", docs_url=None, redoc_url=None)


def imagen_de(archivo: UploadFile) -> Image.Image:
    """Abre los bytes originales: sin recompresión, sin cambio de color."""
    try:
        imagen = Image.open(io.BytesIO(archivo.file.read()))
        imagen.load()
        return imagen
    except Exception as e:
        raise HTTPException(400, f"No se pudo leer la imagen: {e}")


MARGEN_RECORTE = 0.10   # holgura alrededor del rectángulo para que GrabCut vea algo de fondo


def leer_recortes(texto: str, cantidad: int) -> list:
    """Lista de rectángulos {x,y,w,h} (fracciones 0-1) por foto; None si no hay."""
    try:
        datos = json.loads(texto) if texto else []
    except ValueError:
        raise HTTPException(400, "El recorte enviado no es válido.")
    if not isinstance(datos, list):
        datos = []
    return (datos + [None] * cantidad)[:cantidad]


def recortar(imagen: Image.Image, rect, exacto: bool = False) -> Image.Image:
    """
    Recorta la foto al rectángulo que marcó la persona en la vista previa.

    Las coordenadas vienen relativas a la foto ya orientada (como la muestra el
    navegador), por eso se aplica la orientación EXIF antes de recortar. Si no
    es exacto se deja una holgura: GrabCut toma el borde como fondo seguro y
    luego separa al animal dentro del rectángulo.
    """
    if not isinstance(rect, dict):
        return imagen
    try:
        x, y, w, h = (float(rect[k]) for k in ("x", "y", "w", "h"))
    except (KeyError, TypeError, ValueError):
        return imagen
    margen = 0.0 if exacto else MARGEN_RECORTE
    x0, y0 = max(0.0, x - w * margen), max(0.0, y - h * margen)
    x1, y1 = min(1.0, x + w * (1 + margen)), min(1.0, y + h * (1 + margen))
    imagen = ImageOps.exif_transpose(imagen)
    ancho, alto = imagen.size
    caja = (int(x0 * ancho), int(y0 * alto), round(x1 * ancho), round(y1 * alto))
    if caja[2] - caja[0] < 24 or caja[3] - caja[1] < 24:
        return imagen
    return imagen.crop(caja)


def url_foto(nombre: str) -> str:
    return f"/fotos/{nombre}"


def guardar_visual(imagen: Image.Image) -> str:
    nombre = "vis_" + uuid.uuid4().hex + ".png"
    imagen.save(catalogo.FOTOS_DIR / nombre)
    return url_foto(nombre)


def tarjeta(c: dict, baja: bool = False) -> dict:
    """Datos mínimos para la tarjeta de una candidata en la web."""
    return {"id": c["id"], "nombre": c["nombre"], "comuna": c["comuna"],
            "puntaje": c["puntaje"], "foto": url_foto(c["foto"]),
            "raza": c.get("raza_nombre", "—"), "baja_confianza": baja}


def desglose(candidatos: list[dict]) -> list[list]:
    filas = []
    for c in candidatos:
        filas.append([
            c["nombre"], f"{c['puntaje']:.3f}", f"{c.get('puntaje_visual', c['puntaje']):.3f}",
            f"{c['color']:.3f}", f"{c['paleta']:.3f}", f"{c['textura']:.3f}",
            f"{c['forma']:.3f}", f"{c['marcas']:.3f}", f"{c.get('silueta', 0):.3f}",
            f"{c.get('patron', 0):.3f}", f"{c.get('claras', 0):.3f}",
            f"{c.get('cnn', 0):.3f}",
            c.get("raza_nombre", "—"),
            "—" if c.get("sim_senia") is None else f"{c['sim_senia']:.3f}",
            f"{c.get('factor_senia', 1):.2f}", f"{c.get('factor_contexto', 1):.2f}",
            "Sí" if c["sobre_umbral"] else "No",
        ])
    return filas


@app.get("/", response_class=HTMLResponse)
def index():
    return (WEB / "index.html").read_text(encoding="utf-8")


@app.get("/fotos/{nombre}")
def foto(nombre: str):
    ruta = catalogo.FOTOS_DIR / nombre
    if not ruta.exists() or ".." in nombre:
        raise HTTPException(404, "Foto no encontrada")
    return FileResponse(ruta)


@app.get("/api/config")
def config():
    return {"umbral": UMBRAL, "delta": DELTA, "piso": PISO,
            "modelo": bool(MODELO), "metodo": "modelo" if MODELO else "pesos",
            "descriptores": MODELO.descriptores if MODELO else [],
            "desactualizado": datos_desactualizados(),
            "pares": (MODELO.info.get("pares_entrenamiento") if MODELO else 0) or 0,
            "ahora": catalogo.ahora_local()}


@app.post("/api/reentrenar")
def endpoint_reentrenar():
    try:
        resultado = reentrenar()
        return {"ok": True, **resultado}
    except Exception as e:
        raise HTTPException(500, f"No se pudo reentrenar: {e}")


@app.post("/api/buscar")
async def buscar(
    foto: list[UploadFile] = File(...), especie: str = Form("perro"),
    umbral: float = Form(UMBRAL), senia: str = Form(""), comuna: str = Form(""),
    fecha: str = Form(""), sin_fondo: bool = Form(False), recortes: str = Form(""),
):
    imagenes = [imagen_de(f) for f in foto[:4]]
    imagenes = [recortar(img, r, exacto=sin_fondo)
                for img, r in zip(imagenes, leer_recortes(recortes, len(imagenes)))]
    if not imagenes:
        raise HTTPException(400, "Sube al menos una foto del animal.")
    huellas = []
    visual = None
    for i, imagen in enumerate(imagenes):
        huella, vista = extractor.extraer(imagen, devolver_visual=True, sin_fondo=sin_fondo)
        huellas.append(huella)
        visual = vista if i == 0 else visual
    # La regla de candidato dominante está calibrada para el umbral del modelo.
    # Si la persona sube el mínimo, se respeta su decisión y no se rescata a nadie.
    usar_delta = DELTA if umbral <= UMBRAL else 0.0
    todos = catalogo.buscar(huellas, especie, "perdido", umbral, top=None,
                            senia=senia, comuna=comuna, fecha=fecha,
                            delta=usar_delta, piso=PISO)
    candidatos = todos[:3]
    sobre = [c for c in candidatos if c["sobre_umbral"]]
    # Solo se muestran sugerencias de baja confianza cuando no hay ninguna
    # candidata aceptada: evita llenar una búsqueda exitosa con parecidos lejanos.
    sugerencias = [] if sobre else [c for c in candidatos if not c["sobre_umbral"]]
    sid = uuid.uuid4().hex
    # La persona es la que decide: aunque una candidata no alcance el umbral,
    # puede seleccionarla y avisar a la familia si reconoce a su mascota.
    SESIONES[sid] = {"huellas": [h.a_dict() for h in huellas], "candidatos": candidatos,
                     "especie": especie, "imagenes": imagenes}
    if sobre:
        estado = f"Encontramos {len(sobre)} mascota(s) parecida(s). Revisa las candidatas."
    elif candidatos:
        estado = ("No hay coincidencias claras. Si reconoces a tu mascota en las "
                  "sugerencias de baja confianza, puedes avisar a la familia.")
    else:
        estado = f"No hay {especie}s perdidos en el catálogo."
    return {
        "estado": estado, "visual": guardar_visual(visual),
        "galeria": [tarjeta(c) for c in sobre],
        "sugerencias": [tarjeta(c, baja=True) for c in sugerencias],
        "desglose": desglose(candidatos), "sesion": sid,
        "rasgos": huellas[0].rasgos, "ahora": catalogo.ahora_local(),
    }


@app.post("/api/publicar_perdida")
async def publicar_perdida(
    foto: list[UploadFile] = File(...), especie: str = Form("perro"), nombre: str = Form(""),
    comuna: str = Form(""), lugar: str = Form(""), fecha: str = Form(""),
    contacto: str = Form(""), senia: str = Form(""), sin_fondo: bool = Form(False),
    recortes: str = Form(""),
):
    if not nombre.strip() or not comuna.strip() or not lugar.strip() or not fecha.strip():
        raise HTTPException(400, "Completa nombre, comuna, lugar y fecha de la pérdida.")
    if not foto:
        raise HTTPException(400, "Sube al menos una foto.")
    imagenes = [imagen_de(f) for f in foto[:4]]
    imagenes = [recortar(img, r, exacto=sin_fondo)
                for img, r in zip(imagenes, leer_recortes(recortes, len(imagenes)))]
    try:
        fecha = catalogo.validar_fecha(fecha)
    except ValueError as e:
        raise HTTPException(400, str(e))
    huella, visual = extractor.extraer(imagenes[0], devolver_visual=True, sin_fondo=sin_fondo)
    vistas = [extractor.extraer(img, sin_fondo=sin_fondo) for img in imagenes[1:4]]
    ident = catalogo.publicar(imagenes[0], huella, "perdido", nombre, especie, comuna, lugar,
                              fecha, contacto, senia=senia, vistas=vistas)
    vistos = [c for c in catalogo.buscar([huella] + vistas, especie, "visto", UMBRAL, top=None,
                                          senia=senia, comuna=comuna, fecha=fecha,
                                          delta=DELTA, piso=PISO)[:3] if c["sobre_umbral"]]
    return {"identificador": ident, "visual": guardar_visual(visual),
            "fotos": 1 + len(vistas),
            "estado": f"Publicada (código {ident}). "
                      + (f"{len(vistos)} avistamiento(s) parecido(s)." if vistos else "Aún no hay coincidencias."),
            "publicacion": {"nombre": nombre.strip(), "especie": especie, "comuna": comuna.strip(),
                            "lugar": lugar.strip(), "fecha": fecha, "senia": senia.strip(),
                            "contacto": contacto.strip()},
            "coincidencias": len(vistos),
            "galeria": [{"foto": url_foto(c["foto"]), "comuna": c["comuna"],
                         "fecha": c["fecha_local"], "puntaje": c["puntaje"]} for c in vistos]}


@app.post("/api/registrar")
async def registrar(datos: dict):
    sesion = SESIONES.get(datos.get("sesion", ""))
    if not sesion:
        raise HTTPException(400, "Primero busca y elige una mascota.")
    eleccion = next((c for c in sesion["candidatos"] if c["id"] == datos.get("publicacion_id")), None)
    if eleccion is None:
        raise HTTPException(400, "Esa mascota ya no está en la selección.")
    # Con varias fotos de avistamiento se registra la que mejor coincidió.
    indice = int(eleccion.get("consulta", 0))
    huellas = sesion.get("huellas") or [sesion["huella"]]
    imagenes = sesion.get("imagenes") or [sesion["imagen"]]
    indice = min(indice, len(huellas) - 1, len(imagenes) - 1)
    try:
        _, coincidencia = catalogo.registrar_avistamiento(
            imagenes[indice], extractor.Huella.desde_dict(huellas[indice]), datos["publicacion_id"],
            eleccion["puntaje"], datos.get("comuna", ""), datos.get("lugar", ""),
            datos.get("fecha", ""), datos.get("senia", ""))
    except ValueError as e:
        raise HTTPException(400, str(e))
    return {"mensaje": f"Avistamiento registrado (código {coincidencia}). La familia verá el lugar y la fecha."}


@app.get("/api/catalogo")
def ver_catalogo(q: str = "", especie: str = "", comuna: str = ""):
    perdidos = catalogo.listar("perdido")
    vistos = catalogo.listar("visto")
    def coincide(fila):
        texto = (q or "").strip().lower()
        return ((not texto or texto in (fila.get("nombre") or "").lower() or
                 texto in (fila.get("lugar") or "").lower()) and
                (not especie or fila.get("especie") == especie) and
                (not comuna or comuna.lower() in (fila.get("comuna") or "").lower()))
    perdidos = [p for p in perdidos if coincide(p)]
    vistos = [v for v in vistos if coincide(v)]
    filas = []
    for p in perdidos:
        for a in catalogo.avistamientos_de(p["id"]):
            filas.append([p["nombre"], a["comuna"], a["lugar"], a["fecha_local"],
                          a.get("senia") or "—", a["puntaje"], a["estado"]])
    return {
        "resumen": f"{len(perdidos)} mascotas perdidas y {len(vistos)} avistamientos",
        "perdidos": [{"id": p["id"], "foto": url_foto(p["foto"]), "nombre": p["nombre"],
                      "comuna": p["comuna"], "fecha": p["fecha_local"]} for p in perdidos],
        "vistos": [{"id": v["id"], "foto": url_foto(v["foto"]), "comuna": v["comuna"],
                    "fecha": v["fecha_local"]} for v in vistos],
        "vinculados": filas,
    }


@app.get("/api/duplicados")
def duplicados():
    """Publicaciones que comparten exactamente la misma foto (por hash MD5)."""
    with catalogo.conexion() as con:
        filas = con.execute(
            "SELECT id, nombre, tipo, especie, foto, creado_utc FROM publicaciones").fetchall()
    grupos = defaultdict(list)
    for fila in filas:
        ruta = catalogo.FOTOS_DIR / fila["foto"]
        try:
            clave = hashlib.md5(ruta.read_bytes()).hexdigest()
        except OSError:
            clave = fila["foto"]
        grupos[clave].append({
            "id": fila["id"], "nombre": fila["nombre"], "tipo": fila["tipo"],
            "especie": fila["especie"], "foto": url_foto(fila["foto"]),
            "creado": fila["creado_utc"][:16].replace("T", " "),
        })
    return [g for g in grupos.values() if len(g) > 1]


@app.delete("/api/publicacion/{identificador}")
def eliminar_publicacion(identificador: str):
    """Borra una publicación, sus vínculos y su foto si nadie más la usa."""
    with catalogo.conexion() as con:
        fila = con.execute("SELECT foto, nombre FROM publicaciones WHERE id=?",
                           (identificador,)).fetchone()
        if fila is None:
            raise HTTPException(404, "La publicación no existe.")
        con.execute("DELETE FROM coincidencias WHERE publicacion_id=? OR avistamiento_id=?",
                    (identificador, identificador))
        con.execute("DELETE FROM publicaciones WHERE id=?", (identificador,))
        usos = con.execute("SELECT COUNT(*) FROM publicaciones WHERE foto=?",
                           (fila["foto"],)).fetchone()[0]
    if usos == 0:
        (catalogo.FOTOS_DIR / fila["foto"]).unlink(missing_ok=True)
    for sid, sesion in list(SESIONES.items()):
        if any(c["id"] == identificador for c in sesion.get("candidatos", [])):
            sesion["candidatos"] = [c for c in sesion["candidatos"] if c["id"] != identificador]
            sesion.pop("elegido", None)
    return {"ok": True, "mensaje": f"Publicación «{fila['nombre']}» eliminada."}


@app.get("/api/metricas")
def metricas():
    """Métricas del modelo y del clasificador de razas para el panel web."""
    filas = {}
    ruta = RAIZ / "resultados_modelo.md"
    if ruta.exists():
        for linea in ruta.read_text(encoding="utf-8").splitlines():
            if not linea.startswith("|") or "---" in linea:
                continue
            celdas = [c.strip() for c in linea.strip().strip("|").split("|")]
            if len(celdas) == 3 and celdas[0] not in ("Métrica", "Foto"):
                filas[celdas[0]] = {"base": celdas[1], "modelo": celdas[2]}
    raza_info = {}
    ruta_raza = RAIZ / "raza_cnn_info.json"
    if ruta_raza.exists():
        raza_info = json.loads(ruta_raza.read_text(encoding="utf-8"))
    return {"test_card": filas,
            "raza": {"exactitud": raza_info.get("exactitud_validacion"),
                     "clases": len(raza_info.get("clases", []))},
            "umbral": UMBRAL, "modelo": MODELO is not None}


if __name__ == "__main__":
    import uvicorn
    print(f"[PetRadar Web] modelo={'sí' if MODELO else 'no'} | umbral={UMBRAL:.3f}", flush=True)
    uvicorn.run(app, host="0.0.0.0", port=int(__import__("os").environ.get("PORT", "7861")))
