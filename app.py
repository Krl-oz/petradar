"""
PetRadar · prototipo web.

Ejecutar:  python app.py
Corre igual en el computador, en Google Colab o en Hugging Face Spaces (CPU
gratuita): ya no se necesita GPU porque la extracción es algorítmica.
"""

import json
import os
from pathlib import Path

import gradio as gr
from PIL import Image as PILImage

from petradar import catalogo, extractor, modelo as modelo_mod, raza as raza_mod

RAIZ = Path(__file__).resolve().parent

# Si evaluar.py ya calibró pesos y umbral con fotos de ensayo, se usan aquí.
UMBRAL = catalogo.UMBRAL_INICIAL
DELTA = 0.0   # separación mínima del candidato dominante (evaluar.py)
PISO = 0.0    # piso del candidato dominante (evaluar.py)
calibracion = RAIZ / "calibracion.json"
if calibracion.exists():
    datos = json.loads(calibracion.read_text(encoding="utf-8"))
    pesos_validos = {k: float(v) for k, v in datos.get("pesos", {}).items() if k in extractor.PESOS}
    if sum(pesos_validos.values()) > 0:
        extractor.PESOS.update(pesos_validos)
    UMBRAL = float(datos.get("umbral", UMBRAL))
    DELTA = float(datos.get("delta", DELTA))
    PISO = float(datos.get("piso", PISO))

# Si entrenamos un modelo, se usa automáticamente en lugar de los pesos fijos.
raza_mod.cargar()
MODELO = modelo_mod.cargar()
if MODELO is not None:
    extractor.MODELO = MODELO
    UMBRAL = MODELO.umbral
    DELTA = float(MODELO.info.get("delta", DELTA))
    PISO = float(MODELO.info.get("piso", PISO))

catalogo.iniciar()
catalogo.cargar_catalogo_demo(RAIZ / "datos" / "catalogo")
if MODELO is not None and extractor.DESCRIPTOR_CNN in MODELO.descriptores \
        and catalogo.faltan_huellas_cnn():
    catalogo.migrar_huellas(forzar=True)   # publicaciones guardadas antes de la huella CNN
LOG_PATH = catalogo.DATA_DIR / "umbrales.log"

ETIQUETAS = {"color_principal": "Color principal", "colores_secundarios": "Colores secundarios",
             "patron_pelaje": "Patrón del pelaje", "textura_pelaje": "Textura del pelaje",
             "raza_estimada": "Raza estimada (CNN local)"}


def registrar_log_umbrales(flujo: str, especie: str, umbral: float, candidatos: list[dict]) -> str:
    hora = catalogo.ahora_local()
    pesos_txt = ", ".join(f"{k}={v:.2f}" for k, v in extractor.PESOS.items())
    lineas = [f"[{hora}] {flujo} | especie={especie} | umbral={umbral:.3f} | "
              f"delta={DELTA:.3f} piso={PISO:.3f} | pesos: {pesos_txt}"]
    if not candidatos:
        lineas.append("  (sin candidatos en el catálogo para esta especie)")
    else:
        for i, c in enumerate(candidatos, 1):
            dif = c["puntaje"] - umbral
            marca = "SOBRE_UMBRAL" if c["sobre_umbral"] else "bajo_umbral"
            nombre = c.get("nombre") or c.get("comuna") or c["id"]
            lineas.append(
                f"  #{i} {nombre} ({c['id']}) -> puntaje={c['puntaje']:.4f} "
                f"({dif:+.4f}, {marca}) | "
                f"color={c['color']:.3f} paleta={c['paleta']:.3f} textura={c['textura']:.3f} "
                f"forma={c['forma']:.3f} marcas={c['marcas']:.3f} silueta={c.get('silueta', 0):.3f} "
                f"patron={c.get('patron', 0):.3f} claras={c.get('claras', 0):.3f} "
                f"| visual={c.get('puntaje_visual', c['puntaje']):.3f} "
                f"senia={c.get('factor_senia', 1):.2f} ctx={c.get('factor_contexto', 1):.2f}"
            )
    bloque = "\n".join(lineas)
    print(bloque, flush=True)
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(bloque + "\n\n")
    return bloque


def leer_log_umbrales() -> tuple[str, str]:
    if not LOG_PATH.exists():
        aviso = "Todavía no hay búsquedas registradas. Sube una foto y presiona Buscar para ver los puntajes y el umbral."
        return aviso, aviso
    bloques = [b.strip() for b in LOG_PATH.read_text(encoding="utf-8").split("\n\n") if b.strip()]
    texto = "\n\n".join(reversed(bloques[-12:]))
    return texto, texto


def imagen_de_editor(valor):
    """Acepta tanto un PIL (llamadas internas/pruebas) como el dict de gr.ImageEditor."""
    if isinstance(valor, dict):
        valor = valor.get("composite") or valor.get("background") or valor.get("image")
    if valor is not None and not hasattr(valor, "size"):
        valor = PILImage.fromarray(valor)
    return valor


def tabla_rasgos(rasgos):
    return [[etiqueta, rasgos.get(clave) or "No determinable"] for clave, etiqueta in ETIQUETAS.items()]


def ruta_foto(fila):
    return str(catalogo.FOTOS_DIR / fila["foto"])


def fmt(x):
    return f"{x:.2f}"


# ---------------------------------------------------------------------------
# Flujo 1: vi un animal en la calle
# ---------------------------------------------------------------------------
def buscar_familia(imagen, especie, umbral, senia="", comuna="", fecha="", sin_fondo=False):
    imagen = imagen_de_editor(imagen)
    if imagen is None:
        raise gr.Error("Sube una foto del animal que viste.")
    if especie not in {"perro", "gato"}:
        raise gr.Error("Indica si es perro o gato.")
    huella, visual = extractor.extraer(imagen, devolver_visual=True, sin_fondo=sin_fondo)
    todos = catalogo.buscar(huella, especie, "perdido", umbral, top=None,
                            senia=senia, comuna=comuna, fecha=fecha,
                            delta=DELTA, piso=PISO)
    registrar_log_umbrales("Vi animal -> buscando perdidas", especie, umbral, todos)
    candidatos = todos[:3]
    sobre = [c for c in candidatos if c["sobre_umbral"]]

    galeria = [(ruta_foto(c), f"{c['nombre']} · {c['comuna']} · {fmt(c['puntaje'])}") for c in sobre]
    desglose = [[c["nombre"], fmt(c["puntaje"]), fmt(c.get("puntaje_visual", c["puntaje"])),
                 fmt(c["color"]), fmt(c["paleta"]), fmt(c["textura"]), fmt(c["forma"]),
                 fmt(c["marcas"]), fmt(c.get("silueta", 0)), fmt(c.get("patron", 0)),
                 fmt(c.get("claras", 0)), c.get("raza_nombre", "—"),
                 "—" if c.get("sim_senia") is None else fmt(c["sim_senia"]),
                 fmt(c.get("factor_senia", 1)), fmt(c.get("factor_contexto", 1)),
                 "Sí" if c["sobre_umbral"] else "No"] for c in candidatos]
    if sobre:
        estado = (f"Encontramos {len(sobre)} mascota(s) perdida(s) parecida(s). "
                  "Toca una foto para ver sus datos y registrar dónde la viste.")
    elif candidatos:
        estado = ("Ninguna mascota perdida supera el umbral de parecido. "
                  "Puedes publicar el avistamiento para que la familia lo encuentre después.")
    else:
        estado = f"Todavía no hay {especie}s perdidos en el catálogo. Publica el avistamiento."

    sesion = {"huella": huella.a_dict(), "candidatos": sobre, "especie": especie,
              "senia": (senia or "").strip()}
    return (visual, tabla_rasgos(huella.rasgos), estado, galeria, desglose, sesion,
            gr.update(visible=bool(sobre)), gr.update(visible=False),
            gr.update(visible=not sobre), catalogo.ahora_local(), catalogo.ahora_local(), "", "")


def elegir_candidato(sesion, evt: gr.SelectData):
    candidatos = (sesion or {}).get("candidatos", [])
    if not isinstance(evt.index, int) or evt.index < 0 or evt.index >= len(candidatos):
        return gr.update(visible=False), None, "", [], sesion, ""
    c = candidatos[evt.index]
    sesion["elegido"] = c["id"]
    sesion["puntaje"] = c["puntaje"]
    info = "\n".join([
        f"{c['nombre']} · {c['especie']}",
        f"Se perdió en: {c['comuna']}, {c['lugar']}",
        f"Fecha: {c['fecha_local']}",
        f"Contacto: {c['contacto'] or 'No indicado'}",
        f"Parecido con tu foto: {fmt(c['puntaje'])}",
    ])
    return gr.update(visible=True), ruta_foto(c), info, tabla_rasgos(c["rasgos"]), sesion, ""


def mostrar_publicar_visto(sesion):
    if not sesion or "huella" not in sesion:
        raise gr.Error("Primero analiza la foto.")
    return gr.update(visible=False), gr.update(visible=True), ""


def registrar(imagen, sesion, comuna, lugar, fecha, senia=""):
    imagen = imagen_de_editor(imagen)
    if not sesion or "elegido" not in sesion:
        raise gr.Error("Primero elige una de las mascotas encontradas.")
    if imagen is None:
        raise gr.Error("Sube una foto del animal que viste.")
    huella = extractor.Huella.desde_dict(sesion["huella"])
    try:
        _, coincidencia = catalogo.registrar_avistamiento(
            imagen, huella, sesion["elegido"], sesion["puntaje"], comuna, lugar, fecha,
            senia=senia or sesion.get("senia", ""))
    except ValueError as e:
        raise gr.Error(str(e))
    return (f"Avistamiento registrado (código {coincidencia}). La familia verá el lugar y la fecha "
            "en la ficha de su mascota. El parecido es una pista: ellos confirman si es el mismo animal.")


def publicar_visto(imagen, sesion, comuna, lugar, fecha, contacto, senia=""):
    imagen = imagen_de_editor(imagen)
    if not sesion or "huella" not in sesion:
        raise gr.Error("Primero analiza la foto.")
    if imagen is None:
        raise gr.Error("Sube una foto del animal que viste.")
    try:
        identificador = catalogo.publicar(imagen, extractor.Huella.desde_dict(sesion["huella"]),
                                          "visto", "Animal visto", sesion["especie"],
                                          comuna, lugar, fecha, contacto,
                                          senia=senia or sesion.get("senia", ""))
    except ValueError as e:
        raise gr.Error(str(e))
    return f"Avistamiento publicado (código {identificador}). Aparecerá cuando alguien busque a su mascota."


def limpiar_calle():
    return (None, [], "", [], [], {}, gr.update(visible=False), gr.update(visible=False),
            gr.update(visible=False), "", "", "", "")


# ---------------------------------------------------------------------------
# Flujo 2: perdí a mi mascota
# ---------------------------------------------------------------------------
def publicar_perdida(imagen, especie, nombre, comuna, lugar, fecha, contacto, umbral,
                     senia="", sin_fondo=False):
    imagen = imagen_de_editor(imagen)
    if imagen is None:
        raise gr.Error("Sube una foto clara de tu mascota.")
    if especie not in {"perro", "gato"}:
        raise gr.Error("Indica si es perro o gato.")
    if not (comuna or "").strip() or not (lugar or "").strip():
        raise gr.Error("Completa la comuna y una referencia del lugar.")
    try:
        fecha_validada = catalogo.validar_fecha(fecha)
    except ValueError as e:
        raise gr.Error(str(e))
    huella, visual = extractor.extraer(imagen, devolver_visual=True, sin_fondo=sin_fondo)
    try:
        identificador = catalogo.publicar(imagen, huella, "perdido", nombre, especie,
                                          comuna, lugar, fecha_validada, contacto, senia=senia)
    except ValueError as e:
        raise gr.Error(str(e))
    todos_vistos = catalogo.buscar(huella, especie, "visto", umbral, top=None,
                                   senia=senia, comuna=comuna, fecha=fecha_validada,
                                   delta=DELTA, piso=PISO)
    registrar_log_umbrales("Perdí mascota -> buscando avistamientos", especie, umbral, todos_vistos)
    vistos = [c for c in todos_vistos[:3] if c["sobre_umbral"]]
    galeria = [(ruta_foto(c), f"{c['comuna']} · {c['fecha_local']} · {fmt(c['puntaje'])}") for c in vistos]
    estado = f"Publicada (código {identificador})."
    estado += (f" Ya hay {len(vistos)} avistamiento(s) parecido(s): revísalos abajo."
               if vistos else " Cuando alguien registre un avistamiento parecido, aparecerá en la pestaña Catálogo.")
    return visual, tabla_rasgos(huella.rasgos), estado, galeria


# ---------------------------------------------------------------------------
# Catálogo
# ---------------------------------------------------------------------------
def ver_catalogo():
    perdidos = catalogo.listar("perdido")
    vistos = catalogo.listar("visto")
    filas = []
    for p in perdidos:
        for a in catalogo.avistamientos_de(p["id"]):
            filas.append([p["nombre"], a["comuna"], a["lugar"], a["fecha_local"],
                          a.get("senia") or "—", fmt(a["puntaje"]), a["estado"]])
    resumen = f"{len(perdidos)} mascotas perdidas y {len(vistos)} avistamientos en el catálogo."
    return (resumen,
            [(ruta_foto(p), f"{p['nombre']} ({p['especie']}) · {p['comuna']} · {p['fecha_local']}") for p in perdidos],
            [(ruta_foto(v), f"{v['especie']} · {v['comuna']} · {v['fecha_local']}") for v in vistos],
            filas)


# ---------------------------------------------------------------------------
# Interfaz
# ---------------------------------------------------------------------------
CSS = """
.gradio-container { max-width: 1100px !important; margin: auto; }
#cabecera { padding: 28px 4px 8px; }
#cabecera h1 { font-size: clamp(28px, 4.5vw, 44px); line-height: 1.08; margin: 0 0 10px;
               letter-spacing: -0.02em; max-width: 18ch; }
#cabecera p { font-size: 17px; line-height: 1.55; max-width: 60ch; margin: 0; opacity: .85; }
#marca { display: inline-flex; align-items: center; gap: 10px; font-weight: 700; font-size: 18px;
         margin-bottom: 18px; }
#marca svg { flex: none; }
#estado textarea { font-size: 15px !important; }
#candidatas .grid-container { grid-template-columns: repeat(3, minmax(0, 1fr)) !important; }
#candidatas .thumbnail-item { aspect-ratio: 1 / 1; height: auto !important; }
"""

RADAR_SVG = """<svg width="34" height="34" viewBox="0 0 34 34" aria-hidden="true">
<circle cx="17" cy="17" r="15" fill="none" stroke="#e8a317" stroke-width="2"/>
<circle cx="17" cy="17" r="9" fill="none" stroke="#e8a317" stroke-width="2" opacity=".6"/>
<path d="M17 17 L29 9" stroke="#e8a317" stroke-width="2.5" stroke-linecap="round"/>
<circle cx="23" cy="12.5" r="2.6" fill="#e8a317"/></svg>"""

tema = gr.themes.Base(
    primary_hue=gr.themes.colors.amber, neutral_hue=gr.themes.colors.slate,
    font=[gr.themes.GoogleFont("Atkinson Hyperlegible"), "system-ui", "sans-serif"],
    radius_size=gr.themes.sizes.radius_md,
).set(button_primary_background_fill="#1d2b45", button_primary_background_fill_hover="#2c3e60",
      button_primary_text_color="#ffffff", button_primary_background_fill_dark="#e8a317",
      button_primary_text_color_dark="#1d2b45")

with gr.Blocks(title="PetRadar", theme=tema, css=CSS, analytics_enabled=False) as demo:
    gr.HTML(f"""<header id="cabecera">
      <div id="marca">{RADAR_SVG} PetRadar</div>
      <h1>Tu foto de un animal en la calle puede ser la pista que una familia espera.</h1>
      <p>Sube la foto y la comparamos con las mascotas perdidas del catálogo. Si alguna se parece,
      registras dónde y cuándo la viste.</p></header>""")

    with gr.Tab("Vi un animal en la calle"):
        sesion = gr.State({})
        with gr.Row():
            with gr.Column(scale=5):
                foto_calle = gr.Image(type="pil", format="png", sources=["upload", "webcam"],
                                      height=330, label="Foto del animal")
                gr.Markdown("Funciona mejor con un solo animal, de cerca y con buena luz. "
                            "**El modelo aprende a comparar automáticamente; si aun así el "
                            "fondo confunde, sube la foto ya recortada al animal y marca la "
                            "casilla de abajo.**")
            with gr.Column(scale=4):
                especie_calle = gr.Radio(["perro", "gato"], value="perro", label="Es un")
                sin_fondo_calle = gr.Checkbox(
                    label="Ya recorté la foto al animal (omitir GrabCut)", value=False)
                senia_calle = gr.Textbox(label="Seña particular (opcional)",
                                         placeholder="Ej.: collar rojo, mancha blanca en el hocico")
                with gr.Row():
                    comuna_calle = gr.Textbox(label="Comuna donde lo viste (opcional)",
                                              placeholder="Ej.: Ñuñoa")
                    fecha_calle = gr.Textbox(label="Cuándo lo viste", value=catalogo.ahora_local,
                                             info="AAAA-MM-DD HH:MM")
                buscar_btn = gr.Button("Buscar en mascotas perdidas", variant="primary", size="lg")
                estado_calle = gr.Textbox(label="Resultado", interactive=False, lines=3, elem_id="estado")
                with gr.Accordion("Ajustar sensibilidad", open=False):
                    umbral = gr.Slider(0, 1, value=UMBRAL, step=0.01, label="Parecido mínimo",
                                       info="Más bajo muestra más candidatos, pero con más falsas alarmas.")

        with gr.Group(visible=False) as grupo_resultados:
            gr.Markdown("### Mascotas perdidas parecidas\nToca una foto para ver sus datos.")
            galeria = gr.Gallery(columns=3, rows=1, height=240, object_fit="contain", allow_preview=False,
                                 preview=False, label="Candidatas", elem_id="candidatas")
            ninguna_btn = gr.Button("Ninguna coincide · publicar avistamiento igual", variant="secondary")
        with gr.Group(visible=False) as grupo_detalle:
            with gr.Row():
                detalle_foto = gr.Image(interactive=False, height=260, label="Foto publicada por la familia")
                with gr.Column():
                    detalle_info = gr.Textbox(interactive=False, lines=5, label="Datos de la publicación")
                    detalle_rasgos = gr.Dataframe(headers=["Rasgo", "Valor"], interactive=False,
                                                  label="Rasgos de la mascota perdida")
            gr.Markdown("### ¿Dónde y cuándo la viste?")
            with gr.Row():
                comuna_av = gr.Textbox(label="Comuna", placeholder="Ej.: Ñuñoa")
                fecha_av = gr.Textbox(label="Fecha y hora", info="AAAA-MM-DD HH:MM, hora de Chile")
            lugar_av = gr.Textbox(label="Lugar o referencia", placeholder="Ej.: Plaza Ñuñoa, esquina Irarrázaval")
            senia_av = gr.Textbox(label="Seña particular (opcional)",
                                  placeholder="Ej.: collar rojo, mancha blanca en el hocico")
            registrar_btn = gr.Button("Registrar avistamiento", variant="primary")
            estado_registro = gr.Textbox(interactive=False, lines=2, show_label=False)
        with gr.Group(visible=False) as grupo_publicar_visto:
            gr.Markdown("### Publicar el avistamiento\nQueda guardado para cuando su familia lo busque.")
            with gr.Row():
                comuna_v = gr.Textbox(label="Comuna")
                fecha_v = gr.Textbox(label="Fecha y hora", info="AAAA-MM-DD HH:MM, hora de Chile")
            lugar_v = gr.Textbox(label="Lugar o referencia")
            contacto_v = gr.Textbox(label="Tu contacto (opcional)", placeholder="Para la demo usa uno ficticio")
            senia_v = gr.Textbox(label="Seña particular (opcional)",
                                 placeholder="Ej.: collar rojo, mancha blanca en el hocico")
            publicar_visto_btn = gr.Button("Publicar avistamiento", variant="primary")
            estado_visto = gr.Textbox(interactive=False, lines=2, show_label=False)

        with gr.Accordion("Cómo comparó el algoritmo", open=False):
            gr.Markdown(
                "El animal se separa del fondo con **GrabCut** (contorno verde). Sobre esa zona se miden "
                "ocho descriptores: **color** (histograma HSV), **paleta** (colores dominantes con k-means), "
                "**textura** del pelaje (LBP), **forma** (HOG), **marcas** locales (puntos AKAZE), "
                "**silueta** (Momentos de Hu), **patrón espacial** (mapa 4x4 de color, para saber "
                "dónde están las manchas) y **marcas claras** (pelaje blanco en patas y pecho). "
                "Cada uno da un parecido de 0 a 1 y el puntaje es su promedio "
                "ponderado. Después se aplican dos pistas opcionales: la **seña particular** escrita "
                "y el **contexto** (comuna y fecha); si se contradicen, bajan el puntaje. "
                "Además, si el primero aventaja claramente al segundo y supera un piso mínimo, "
                "se acepta como candidato dominante aunque no llegue al umbral global.")
            with gr.Row():
                visual_calle = gr.Image(interactive=False, height=300, label="Lo que analizó el algoritmo")
                rasgos_calle = gr.Dataframe(headers=["Rasgo", "Valor"], interactive=False,
                                            label="Rasgos extraídos de tu foto")
            desglose = gr.Dataframe(headers=["Mascota", "Puntaje", "Visual", "Color", "Paleta",
                                             "Textura", "Forma", "Marcas", "Silueta", "Patrón",
                                             "Claritas", "Raza", "Seña", "F. seña", "F. ctx", "Sobre umbral"],
                                    interactive=False, label="Desglose de los 3 más parecidos")

        with gr.Accordion("Log de umbrales y puntajes", open=True):
            log_calle = gr.Textbox(
                label="Registro en vivo (también en consola y datos_app/umbrales.log)",
                interactive=False, lines=8, max_lines=16)

    with gr.Tab("Perdí a mi mascota"):
        with gr.Row():
            with gr.Column(scale=5):
                foto_perdida = gr.Image(type="pil", format="png", sources=["upload", "webcam"],
                                        height=330, label="Foto reciente de tu mascota")
            with gr.Column(scale=4):
                especie_p = gr.Radio(["perro", "gato"], value="perro", label="Es un")
                sin_fondo_p = gr.Checkbox(
                    label="Ya recorté la foto al animal (omitir GrabCut)", value=False)
                nombre_p = gr.Textbox(label="Nombre", placeholder="Ej.: Luna")
                with gr.Row():
                    comuna_p = gr.Textbox(label="Comuna donde se perdió")
                    fecha_p = gr.Textbox(label="Cuándo", value=catalogo.ahora_local,
                                         info="AAAA-MM-DD HH:MM")
                lugar_p = gr.Textbox(label="Lugar o referencia")
                senia_p = gr.Textbox(label="Seña particular (opcional)",
                                     placeholder="Ej.: collar rojo, mancha blanca en el hocico")
                contacto_p = gr.Textbox(label="Contacto", placeholder="Para la demo usa uno ficticio")
                publicar_p_btn = gr.Button("Publicar mascota perdida", variant="primary", size="lg")
                estado_p = gr.Textbox(label="Resultado", interactive=False, lines=3)
        with gr.Row():
            visual_p = gr.Image(interactive=False, height=260, label="Lo que analizó el algoritmo")
            rasgos_p = gr.Dataframe(headers=["Rasgo", "Valor"], interactive=False, label="Rasgos extraídos")
        vistos_p = gr.Gallery(columns=3, height=240, label="Avistamientos parecidos ya registrados")
        with gr.Accordion("Log de umbrales y puntajes", open=True):
            log_perdida = gr.Textbox(
                label="Registro en vivo (también en consola y datos_app/umbrales.log)",
                interactive=False, lines=6, max_lines=14)

    with gr.Tab("Catálogo"):
        resumen = gr.Markdown()
        refrescar = gr.Button("Actualizar")
        with gr.Row():
            cat_perdidos = gr.Gallery(columns=3, height=300, label="Mascotas perdidas")
            cat_vistos = gr.Gallery(columns=3, height=300, label="Avistamientos")
        tabla_av = gr.Dataframe(headers=["Mascota", "Comuna", "Lugar", "Fecha", "Seña",
                                         "Parecido", "Estado"],
                                interactive=False, label="Avistamientos vinculados a mascotas perdidas")

    salidas_busqueda = [visual_calle, rasgos_calle, estado_calle, galeria, desglose, sesion,
                        grupo_resultados, grupo_detalle, grupo_publicar_visto, fecha_av, fecha_v,
                        estado_registro, estado_visto]
    salidas_catalogo = [resumen, cat_perdidos, cat_vistos, tabla_av]

    buscar_btn.click(buscar_familia, [foto_calle, especie_calle, umbral, senia_calle,
                                      comuna_calle, fecha_calle, sin_fondo_calle],
                     salidas_busqueda).then(leer_log_umbrales, None, [log_calle, log_perdida])
    foto_calle.change(limpiar_calle, None, salidas_busqueda)
    galeria.select(elegir_candidato, sesion,
                   [grupo_detalle, detalle_foto, detalle_info, detalle_rasgos, sesion, estado_registro])
    ninguna_btn.click(mostrar_publicar_visto, sesion, [grupo_detalle, grupo_publicar_visto, estado_visto])
    registrar_btn.click(registrar, [foto_calle, sesion, comuna_av, lugar_av, fecha_av, senia_av],
                        estado_registro).then(ver_catalogo, None, salidas_catalogo)
    publicar_visto_btn.click(publicar_visto, [foto_calle, sesion, comuna_v, lugar_v, fecha_v,
                                              contacto_v, senia_v],
                             estado_visto).then(ver_catalogo, None, salidas_catalogo)
    publicar_p_btn.click(publicar_perdida,
                         [foto_perdida, especie_p, nombre_p, comuna_p, lugar_p, fecha_p,
                          contacto_p, umbral, senia_p, sin_fondo_p],
                         [visual_p, rasgos_p, estado_p, vistos_p]).then(
        ver_catalogo, None, salidas_catalogo).then(leer_log_umbrales, None, [log_calle, log_perdida])
    refrescar.click(ver_catalogo, None, salidas_catalogo).then(leer_log_umbrales, None, [log_calle, log_perdida])
    demo.load(ver_catalogo, None, salidas_catalogo).then(leer_log_umbrales, None, [log_calle, log_perdida])

if __name__ == "__main__":
    en_colab = Path("/content").exists()
    print(f"[PetRadar] Umbral activo={UMBRAL:.3f} | Pesos={extractor.PESOS} | Log={LOG_PATH}", flush=True)
    demo.queue(max_size=16).launch(share=en_colab, server_name=os.environ.get("HOST", "0.0.0.0"),
                                   server_port=int(os.environ.get("PORT", "7860")),
                                   allowed_paths=[str(catalogo.FOTOS_DIR)])
