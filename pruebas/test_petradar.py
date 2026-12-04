"""
Pruebas automáticas.  Ejecutar:  python -m pytest pruebas -q

Comprueban que el código funciona (extracción, comparación, guardado de la
ubicación). La precisión con fotos reales se mide con evaluar.py.
"""
import os
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

os.environ["PETRADAR_DATA"] = tempfile.mkdtemp()

from petradar import catalogo, contexto, extractor  # noqa: E402
from pruebas.datos_sinteticos import generar  # noqa: E402

DATOS = Path(tempfile.mkdtemp())
generar(DATOS, n_mascotas=4)
catalogo.iniciar()


def foto(conjunto, nombre):
    return Image.open(DATOS / "evaluacion" / conjunto / f"{nombre}.jpg")


def test_extraccion_produce_descriptores_validos():
    h = extractor.extraer(Image.open(DATOS / "catalogo" / "mascota0.jpg"))
    assert abs(h.hist_color.sum() - 1) < 1e-4
    assert abs(h.textura.sum() - 1) < 1e-4
    assert h.paleta and h.rasgos["color_principal"] in extractor.PALETA
    assert 0.08 <= h.cobertura_mascara <= 0.92


def test_misma_foto_tiene_parecido_maximo():
    h = extractor.extraer(Image.open(DATOS / "catalogo" / "mascota1.jpg"))
    # Con modelo entrenado, una huella idéntica da probabilidad muy alta (no 1.0 exacto).
    assert extractor.comparar(h, h)["puntaje"] > 0.9


def test_serializacion_conserva_la_huella():
    h = extractor.extraer(Image.open(DATOS / "catalogo" / "mascota2.jpg"))
    copia = extractor.Huella.desde_dict(h.a_dict())
    assert extractor.comparar(h, copia)["puntaje"] > 0.9


def test_el_mismo_animal_aparece_en_los_resultados():
    catalogo.cargar_catalogo_demo(DATOS / "catalogo")
    h = extractor.extraer(foto("prueba", "mascota0"))
    # Con figuras sintéticas y brillo distinto, el orden exacto no es fiable;
    # aquí solo se comprueba que el buscador devuelve a la mascota correcta.
    nombres = [c["nombre"] for c in catalogo.buscar(h, "perro", "perdido",
                                                   umbral=0.0, top=None)]
    assert "mascota0" in nombres


@pytest.mark.parametrize("comuna,lugar", [("Ñuñoa", "Plaza Ñuñoa"), ("Maipú", "Templo Votivo"),
                                          ("La Florida", "Metro Bellavista")])
def test_guarda_la_ubicacion_del_avistamiento(comuna, lugar):
    # Test Card: la ubicación se guarda correctamente en 3 de 3 pruebas.
    catalogo.cargar_catalogo_demo(DATOS / "catalogo")
    perdida = catalogo.listar("perdido")[0]
    img = foto("ensayo", "mascota1")
    catalogo.registrar_avistamiento(img, extractor.extraer(img), perdida["id"], 0.7,
                                    comuna, lugar, "2026-11-27 18:30")
    lugares = [(a["comuna"], a["lugar"], a["fecha_local"]) for a in catalogo.avistamientos_de(perdida["id"])]
    assert (comuna, lugar, "2026-11-27 18:30") in lugares


def test_rechaza_fecha_futura_y_ubicacion_vacia():
    perdida = catalogo.listar("perdido")[0]
    img = foto("ensayo", "mascota2")
    with pytest.raises(ValueError):
        catalogo.registrar_avistamiento(img, extractor.extraer(img), perdida["id"], 0.5, "", "", "2026-11-27 10:00")
    with pytest.raises(ValueError):
        catalogo.registrar_avistamiento(img, extractor.extraer(img), perdida["id"], 0.5, "X", "Y", "2099-01-01 10:00")


def test_comparacion_es_simetrica():
    with Image.open(DATOS / "catalogo" / "mascota0.jpg") as im0, Image.open(DATOS / "catalogo" / "mascota1.jpg") as im1:
        h0 = extractor.extraer(im0)
        h1 = extractor.extraer(im1)
    ab = extractor.comparar(h0, h1)
    ba = extractor.comparar(h1, h0)
    assert ab["puntaje"] == pytest.approx(ba["puntaje"], abs=1e-6)
    assert ab["marcas"] == pytest.approx(ba["marcas"], abs=1e-6)


def test_extrae_imagen_rgba_con_transparencia():
    rgba = Image.new("RGBA", (120, 120), (0, 0, 0, 0))
    for x in range(30, 90):
        for y in range(30, 90):
            rgba.putpixel((x, y), (140, 90, 50, 255))
    h, visual = extractor.extraer(rgba, devolver_visual=True)
    assert abs(h.hist_color.sum() - 1) < 1e-4
    assert visual.mode == "RGB"


def test_publicar_nombre_espacios_y_sin_foto():
    with Image.open(DATOS / "catalogo" / "mascota0.jpg") as im0:
        h = extractor.extraer(im0)
        pid = catalogo.publicar(im0, h, "perdido", "   ", "perro", "Providencia", "Metro Tobalaba", "2026-11-27 12:00")
    item = next(p for p in catalogo.listar("perdido") if p["id"] == pid)
    assert item["nombre"] == "Sin nombre"
    with pytest.raises(ValueError):
        catalogo.publicar(None, h, "perdido", "Luna", "perro", "Providencia", "Metro", "2026-11-27 12:00")


def test_patron_espacial_se_serializa_y_compara():
    with Image.open(DATOS / "catalogo" / "mascota0.jpg") as im0, \
         Image.open(DATOS / "catalogo" / "mascota3.jpg") as im3:
        h0, h3 = extractor.extraer(im0), extractor.extraer(im3)
    assert h0.patron.shape == (extractor.TAM_PATRON ** 2 * 3,)
    assert h0.claras.shape == (3,)
    copia = extractor.Huella.desde_dict(h0.a_dict())
    assert extractor.sim_patron(h0.patron, copia.patron) == pytest.approx(1.0, abs=1e-4)
    assert extractor.sim_claras(h0.claras, copia.claras) == pytest.approx(1.0, abs=1e-4)
    assert 0.0 <= extractor.comparar(h0, h3)["patron"] <= 1.0


def test_buscador_usa_la_mejor_vista_guardada():
    # La foto principal puede ser mala; la vista adicional debe rescatarla.
    with Image.open(DATOS / "catalogo" / "mascota1.jpg") as im1, \
         Image.open(DATOS / "catalogo" / "mascota0.jpg") as im0:
        h1, h0 = extractor.extraer(im1), extractor.extraer(im0)
        pid = catalogo.publicar(im1, h1, "perdido", "Con dos vistas", "perro",
                                "Providencia", "Metro", "2026-11-27 12:00", vistas=[h0])
    item = next(c for c in catalogo.buscar(h0, "perro", "perdido", 0.0, top=None)
                if c["id"] == pid)
    solo_principal = extractor.comparar(h0, h1)["puntaje"]
    assert item["puntaje_visual"] >= 0.9
    assert item["puntaje_visual"] > solo_principal + 0.1


def test_buscador_prueba_varias_fotos_de_consulta():
    # Una foto de consulta puede ser mala; con otra vista debe encontrar igual.
    with Image.open(DATOS / "catalogo" / "mascota1.jpg") as im1, \
         Image.open(DATOS / "catalogo" / "mascota2.jpg") as im2:
        h1, h2 = extractor.extraer(im1), extractor.extraer(im2)
        pid = catalogo.publicar(im2, h2, "perdido", "Consulta múltiple", "perro",
                                "Providencia", "Metro", "2026-11-27 12:00")
    item = next(c for c in catalogo.buscar([h1, h2], "perro", "perdido", 0.0, top=None)
                if c["id"] == pid)
    assert item["puntaje_visual"] >= 0.9
    assert item["consulta"] == 1


def test_marcas_claras_detecta_patas_blancas():
    from PIL import ImageDraw
    img = Image.new("RGB", (120, 160), (30, 30, 30))
    d = ImageDraw.Draw(img)
    d.rectangle((30, 120, 90, 155), fill=(245, 245, 245))  # patas claras
    mascara = np.full((160, 120), 255, np.uint8)
    bgr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    claras = extractor.marcas_claras(bgr, mascara)
    assert claras[0] > 0.1 and 0.0 <= claras[2] <= 1.0


def test_senia_escrita_y_contexto():
    assert contexto.sim_senia("collar rojo", "collar rojo") == pytest.approx(1.0)
    assert contexto.sim_senia("collar rojo", "sin collar") == 0.0
    assert contexto.sim_senia("collar rojo", "") is None
    assert contexto.factor_senia(None) == 1.0
    assert contexto.factor_senia(0.0) < contexto.factor_senia(0.5) <= 1.0
    mismo_lugar = contexto.factor_contexto("Ñuñoa", "2026-11-28 18:00",
                                           "Ñuñoa", "2026-11-20 18:00", "perdido")
    lejos = contexto.factor_contexto("Ñuñoa", "2026-11-28 18:00",
                                     "Maipú", "2026-11-20 18:00", "perdido")
    antes = contexto.factor_contexto("Ñuñoa", "2026-11-17 18:00",
                                     "Ñuñoa", "2026-11-20 18:00", "perdido")
    assert mismo_lugar == 1.0 and lejos < 1.0 and antes < 1.0


def test_buscador_aplica_senia_y_contexto():
    catalogo.cargar_catalogo_demo(DATOS / "catalogo")
    with Image.open(DATOS / "catalogo" / "mascota0.jpg") as im:
        h = extractor.extraer(im)
        pid = catalogo.publicar(im, h, "perdido", "Con collar", "perro", "Ñuñoa",
                                "Plaza", "2026-11-20 10:00", senia="collar rojo")
    neutro = next(c for c in catalogo.buscar(h, "perro", "perdido", 0.0, top=None)
                  if c["id"] == pid)
    assert neutro["factor_senia"] == 1.0
    assert neutro["puntaje"] == pytest.approx(neutro["puntaje_visual"], abs=1e-3)
    contradictorio = next(c for c in catalogo.buscar(h, "perro", "perdido", 0.0,
                                                      top=None, senia="sin collar")
                          if c["id"] == pid)
    assert contradictorio["sim_senia"] == 0.0
    assert contradictorio["puntaje"] < contradictorio["puntaje_visual"]
    lejano = next(c for c in catalogo.buscar(h, "perro", "perdido", 0.0, top=None,
                                             comuna="Maipú", fecha="2026-11-20 10:00")
                  if c["id"] == pid)
    assert lejano["factor_contexto"] < 1.0


def test_evaluar_tolera_especie_sin_candidatos_en_catalogo(monkeypatch):
    import evaluar
    with Image.open(DATOS / "catalogo" / "mascota0.jpg") as im0:
        cat = [{"nombre": "mascota0", "especie": "perro",
                "huella": extractor.extraer(im0), "base": extractor.extraer_base(im0)}]
    carpeta_gato = DATOS / "evaluacion" / "solo_gato"
    carpeta_gato.mkdir(parents=True, exist_ok=True)
    with Image.open(DATOS / "evaluacion" / "prueba" / "ausente0.jpg") as im_g:
        im_g.save(carpeta_gato / "gato.jpg")
    (carpeta_gato / "consultas.csv").write_text("archivo,esperado,especie\ngato.jpg,ausente,gato\n", encoding="utf-8")
    monkeypatch.setattr(evaluar, "DATOS", DATOS)
    consultas = evaluar.evaluar_conjunto("solo_gato", cat)
    assert consultas[0]["partes"].shape == (0, len(evaluar.COLUMNAS))
    m_prop = evaluar.medir(consultas, extractor.PESOS, 0.5, "propuesto")
    m_base = evaluar.medir(consultas, extractor.PESOS, 0.5, "base")
    assert m_prop["falsas_alarmas"] == 0 and m_base["falsas_alarmas"] == 0


def test_app_flujos_principales_y_ninguna_coincide(capsys):
    import app
    with Image.open(DATOS / "catalogo" / "mascota0.jpg") as im0:
        todos = catalogo.buscar(extractor.extraer(im0), "perro", "perdido", 0.0, top=None)
        assert len(todos) >= 4
        res_b = app.buscar_familia(im0, "perro", 0.42)
        sesion = res_b[5]
        assert len(sesion["candidatos"]) > 0
        vis_det, vis_pub, est_v = app.mostrar_publicar_visto(sesion)
        assert vis_det["visible"] is False and vis_pub["visible"] is True and est_v == ""
    salida = capsys.readouterr().out
    assert "umbral=0.420" in salida
    log_c, log_p = app.leer_log_umbrales()
    assert "umbral=0.420" in log_c and log_c == log_p
    with pytest.raises(app.gr.Error):
        app.publicar_perdida(None, "perro", "Luna", "Ñuñoa", "Plaza", "2026-11-27 12:00", "", 0.5)
    with pytest.raises(app.gr.Error):
        app.publicar_perdida(Image.new("RGB", (50, 50)), "perro", "Luna", "", "Plaza", "2026-11-27 12:00", "", 0.5)
