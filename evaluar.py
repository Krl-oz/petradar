"""
Evaluación de PetRadar según la Test Card.

Estructura de datos esperada:

  datos/catalogo/catalogo.csv        archivo,nombre,especie,tipo,comuna,lugar,fecha,contacto
  datos/evaluacion/ensayo/consultas.csv   archivo,esperado,especie
  datos/evaluacion/prueba/consultas.csv   archivo,esperado,especie

'esperado' es el nombre de la mascota del catálogo que aparece en la foto, o
'ausente' si el animal no está en el catálogo.

Pasos:
  1. Con las fotos de ENSAYO se eligen los pesos y el umbral.
  2. Con las fotos de PRUEBA (nunca vistas en el paso 1) se mide el resultado.
  3. Se compara con el modelo base (solo histograma de color, sin segmentar).

Uso:  python evaluar.py            (calibra pesos y umbral)
      python evaluar.py --pesos-fijos   (solo calibra el umbral)
"""

import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np
from PIL import Image

from petradar import extractor, raza as raza_mod

RAIZ = Path(__file__).resolve().parent
DATOS = RAIZ / "datos"
DESCRIPTORES = extractor.DESCRIPTORES
# Columnas guardadas por par: los 8 clásicos + la huella CNN (0 si no hay PyTorch).
COLUMNAS = DESCRIPTORES + [extractor.DESCRIPTOR_CNN]


def leer_csv(ruta):
    with open(ruta, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def cargar_catalogo():
    carpeta = DATOS / "catalogo"
    catalogo = []
    for fila in leer_csv(carpeta / "catalogo.csv"):
        if (fila.get("tipo") or "perdido").strip().lower() != "perdido":
            continue
        recortado = fila.get("recortado", "").strip().lower() in {"1", "si", "true"}
        with Image.open(carpeta / fila["archivo"].strip()) as img:
            huella = extractor.extraer(img, sin_fondo=recortado)
            catalogo.append({"nombre": fila["nombre"].strip(), "especie": fila["especie"].strip().lower(),
                             "huella": huella, "raza": huella.raza,
                             "base": extractor.extraer_base(img)})
    return catalogo


def evaluar_conjunto(nombre, catalogo):
    """Calcula, para cada foto de consulta, el parecido con cada mascota del catálogo."""
    carpeta = DATOS / "evaluacion" / nombre
    consultas = []
    for fila in leer_csv(carpeta / "consultas.csv"):
        recortado = fila.get("recortado", "").strip().lower() in {"1", "si", "true"}
        with Image.open(carpeta / fila["archivo"].strip()) as img:
            huella, base = extractor.extraer(img, sin_fondo=recortado), extractor.extraer_base(img)
        raza = huella.raza
        especie = fila["especie"].strip().lower()
        candidatos = [c for c in catalogo if c["especie"] == especie]
        if candidatos:
            partes = np.array([[extractor.comparar(huella, c["huella"])[d] for d in COLUMNAS]
                               for c in candidatos], dtype=np.float32)
            base_arr = np.array([extractor.comparar_base(base, c["base"]) for c in candidatos], dtype=np.float32)
        else:
            partes = np.empty((0, len(COLUMNAS)), dtype=np.float32)
            base_arr = np.empty(0, dtype=np.float32)
        consultas.append({
            "archivo": fila["archivo"].strip(), "esperado": fila["esperado"].strip(),
            "nombres": [c["nombre"] for c in candidatos],
            "partes": partes,
            "base": base_arr,
            "raza": raza,
        })
    return consultas


def puntajes_modelo(consulta, modelo):
    """Probabilidad del modelo entrenado para cada candidato de la consulta."""
    if len(consulta["base"]) == 0:
        return np.empty(0, dtype=np.float32)
    return np.array([modelo.probabilidad(dict(zip(COLUMNAS, fila)))
                     for fila in consulta["partes"]], dtype=np.float32)


def puntajes(consulta, pesos, modelo):
    if len(consulta["base"]) == 0:
        return np.empty(0, dtype=np.float32)
    if modelo == "base":
        return consulta["base"]
    if extractor.MODELO is not None:
        return puntajes_modelo(consulta, extractor.MODELO)
    w = np.array([pesos[d] for d in DESCRIPTORES], dtype=np.float32)
    total = float(w.sum())
    if total <= 0:
        raise ValueError("La suma de los pesos debe ser mayor que cero.")
    return consulta["partes"][:, :len(DESCRIPTORES)] @ w / total


def medir(consultas, pesos, umbral, modelo, delta=0.0, piso=0.0):
    """
    Métricas de la Test Card.

    Con delta=0 se usa solo el umbral calibrado. Si delta>0 se acepta además un
    candidato dominante: el primero supera un piso y aventaja al segundo por
    delta. Esa regla se calibra con ensayo (ver calibrar_delta).
    """
    top1 = top3 = top3_umbral = presentes = falsas = ausentes = 0
    detalle = []
    for q in consultas:
        s = puntajes(q, pesos, modelo)
        orden = np.argsort(-s)
        ranking = [q["nombres"][i] for i in orden]
        mejor = float(s[orden[0]]) if len(s) else 0.0
        segundo = float(s[orden[1]]) if len(s) > 1 else 0.0
        dominante = len(s) > 0 and mejor >= piso and (mejor - segundo) >= delta
        mejor_nombre = ranking[0] if ranking else "-"
        if q["esperado"] == "ausente":
            ausentes += 1
            falsa = mejor >= umbral or dominante
            falsas += falsa
            detalle.append([q["archivo"], "ausente", mejor_nombre, f"{mejor:.3f}",
                            "falsa alarma" if falsa else "ok"])
        else:
            presentes += 1
            pos = ranking.index(q["esperado"]) + 1 if q["esperado"] in ranking else 99
            puntaje_correcto = float(s[q["nombres"].index(q["esperado"])]) if pos < 99 else 0.0
            sobre = puntaje_correcto >= umbral or (pos == 1 and dominante)
            top1 += pos == 1
            top3 += pos <= 3
            top3_umbral += pos <= 3 and sobre
            detalle.append([q["archivo"], q["esperado"], mejor_nombre, f"{mejor:.3f}",
                            f"posición {pos}" if pos < 99 else "no está"])
    return {"presentes": presentes, "top1": top1, "top3": top3, "top3_sobre_umbral": top3_umbral,
            "ausentes": ausentes, "falsas_alarmas": falsas, "detalle": detalle}


def _resumen(consultas, pesos, modelo):
    """
    Precalcula lo que no depende del umbral. La búsqueda de pesos prueba miles
    de combinaciones y cientos de umbrales: recalcular el ranking en cada paso
    era innecesariamente lento (y ahora hay 7 descriptores).
    """
    correctos, ausentes, top3 = [], [], []
    top1 = presentes = n_ausentes = 0
    for q in consultas:
        s = puntajes(q, pesos, modelo)
        if len(s) == 0:
            continue
        orden = np.argsort(-s)
        ranking = [q["nombres"][i] for i in orden]
        mejor = float(s[orden[0]])
        if q["esperado"] == "ausente":
            n_ausentes += 1
            ausentes.append(mejor)
        else:
            presentes += 1
            pos = ranking.index(q["esperado"]) + 1 if q["esperado"] in ranking else 99
            top1 += pos == 1
            top3.append(pos <= 3)
            correctos.append(float(s[q["nombres"].index(q["esperado"])]) if pos < 99 else 0.0)
    return {"correctos": np.array(correctos, dtype=np.float32),
            "ausentes": np.array(ausentes, dtype=np.float32),
            "top3": np.array(top3, dtype=bool),
            "top1": top1, "presentes": presentes, "n_ausentes": n_ausentes}


def _valor_umbral(u, r):
    """Prioriza cero falsas alarmas; penaliza severamente cualquier falsa alarma."""
    aciertos = int(np.count_nonzero(r["correctos"] >= u))
    falsas = int(np.count_nonzero(r["ausentes"] >= u))
    return aciertos + 2 * (r["n_ausentes"] - falsas) - (10 if falsas > 0 else 0)


def _rango_desde_resumen(r):
    mejores, mejor_valor = [], -1
    for u in np.round(np.arange(0.0, 1.001, 0.005), 3):
        valor = _valor_umbral(u, r)
        if valor > mejor_valor:
            mejores, mejor_valor = [float(u)], valor
        elif valor == mejor_valor:
            mejores.append(float(u))
    # Margen entre el peor acierto y la mejor falsa alarma: más margen = más robusto.
    margen = 0.0
    if len(r["correctos"]) and len(r["ausentes"]):
        margen = float(r["correctos"].min() - r["ausentes"].max())
    return float(np.median(mejores)), float(mejores[-1] - mejores[0]), margen


def _rango_umbral(consultas, pesos, modelo):
    return _rango_desde_resumen(_resumen(consultas, pesos, modelo))


def calibrar_umbral(consultas, pesos, modelo):
    """Umbral que maximiza aciertos sobre el umbral + ausentes sin falsa alarma."""
    umbral, _, _ = _rango_umbral(consultas, pesos, modelo)
    return umbral


def calibrar_pesos(consultas):
    """Búsqueda en grilla (pasos de 0,1) de los pesos que más aciertos y margen dan en ensayo."""
    mejor, mejor_valor = dict(extractor.PESOS), (-1, -1, -1, -1.0, -1.0)
    pasos = np.round(np.arange(0, 1.01, 0.1), 1)
    for combo in itertools.product(pasos, repeat=len(DESCRIPTORES)):
        if abs(sum(combo) - 1) > 1e-6:
            continue
        # Descartar combinaciones con un solo descriptor dominante (>= 0.8) para evitar sobreajuste
        if max(combo) >= 0.8:
            continue
        pesos = {d: float(w) for d, w in zip(DESCRIPTORES, combo)}
        r = _resumen(consultas, pesos, "propuesto")
        u, _, margen = _rango_desde_resumen(r)
        sin_falsas = 1 if np.count_nonzero(r["ausentes"] >= u) == 0 else 0
        sobre_umbral = int(np.count_nonzero(r["top3"] & (r["correctos"] >= u)))
        # El margen separa al peor acierto de la mejor falsa alarma y evita
        # elegir pesos que solo "memorizan" las fotos de ensayo.
        valor = (sin_falsas, sobre_umbral, r["top1"], round(margen, 4),
                 -round(float(max(combo)), 4))
        if valor > mejor_valor:
            mejor, mejor_valor = pesos, valor
    return mejor


def calibrar_delta(consultas, pesos, umbral, modelo="propuesto") -> float:
    """
    Separación mínima entre 1.º y 2.º para aceptar un candidato dominante.

    Se calcula solo con fotos de ensayo: se toma el mayor gap observado en
    animales ausentes y se le suma un margen pequeño, sin pasar el menor gap
    de un animal correcto que quedó en primer lugar. Así la regla no inventa
    falsas alarmas y rescata parecidos claros que están bajo el umbral global.
    """
    gaps_correctos, gaps_ausentes = [], []
    for q in consultas:
        s = puntajes(q, pesos, modelo)
        if len(s) < 2:
            continue
        orden = np.argsort(-s)
        gap = float(s[orden[0]] - s[orden[1]])
        if q["esperado"] == "ausente":
            gaps_ausentes.append(gap)
        elif q["nombres"][int(orden[0])] == q["esperado"]:
            gaps_correctos.append(gap)
    peor_ausente = max(gaps_ausentes, default=0.0)
    mejor_correcto = min(gaps_correctos, default=peor_ausente + 0.01)
    margen = min(0.01, max(0.0, (mejor_correcto - peor_ausente) / 2))
    return round(peor_ausente + margen, 3)


def veredicto(m):
    # Criterios de la Test Card: >= 6/8 en el top 3, 0/2 falsas alarmas.
    minimo = int(np.ceil(0.75 * m["presentes"]))
    ok = m["top3_sobre_umbral"] >= minimo and m["falsas_alarmas"] == 0
    return ("CUMPLE" if ok else "NO CUMPLE"), minimo


def main():
    global DATOS
    raza_mod.cargar()
    parser = argparse.ArgumentParser()
    parser.add_argument("--datos", default=str(DATOS), help="carpeta con catalogo/ y evaluacion/")
    parser.add_argument("--pesos-fijos", action="store_true", help="no buscar pesos, usar los del extractor")
    args = parser.parse_args()
    DATOS = Path(args.datos)

    print("Extrayendo características del catálogo...")
    catalogo = cargar_catalogo()
    if not catalogo:
        raise SystemExit("El catálogo está vacío. Agrega fotos según datos/LEEME.md o prueba con datos "
                         "sintéticos: python pruebas/datos_sinteticos.py /tmp/sint && "
                         "python evaluar.py --datos /tmp/sint")
    ensayo = evaluar_conjunto("ensayo", catalogo)
    prueba = evaluar_conjunto("prueba", catalogo)
    if not ensayo or not prueba:
        raise SystemExit("Faltan fotos en datos/evaluacion/ensayo o datos/evaluacion/prueba. "
                         "Revisa datos/LEEME.md.")

    pesos = dict(extractor.PESOS) if args.pesos_fijos else calibrar_pesos(ensayo)
    umbral = calibrar_umbral(ensayo, pesos, "propuesto")
    umbral_base = calibrar_umbral(ensayo, pesos, "base")
    # Regla de candidato dominante, calibrada igual para ambos modelos.
    delta = calibrar_delta(ensayo, pesos, umbral, "propuesto")
    delta_base = calibrar_delta(ensayo, pesos, umbral_base, "base")
    piso, piso_base = 0.9 * umbral, 0.9 * umbral_base

    propuesto = medir(prueba, pesos, umbral, "propuesto", delta=delta, piso=piso)
    base = medir(prueba, pesos, umbral_base, "base", delta=delta_base, piso=piso_base)

    lineas = ["# Resultados de la evaluación", "",
              f"Catálogo: {len(catalogo)} mascotas. Ensayo: {len(ensayo)} fotos. Prueba: {len(prueba)} fotos.", "",
              f"Pesos calibrados en ensayo: {pesos}", "",
              f"Umbral calibrado en ensayo: propuesto {umbral:.3f} · base {umbral_base:.3f}", "",
              f"Regla de candidato dominante (calibrada en ensayo): separación mínima {delta:.3f} "
              f"y piso {piso:.3f} · base {delta_base:.3f}/{piso_base:.3f}. Se acepta al primero si "
              "supera el umbral **o** si aventaja al segundo por la separación mínima y supera el piso.", "",
              "## Fotos de prueba", "",
              "| Métrica | Modelo base (histograma de color) | PetRadar (8 descriptores + GrabCut) |",
              "|---|---|---|"]
    for clave, texto in [("top1", "Correcto en 1.er lugar"), ("top3", "Correcto entre los 3 primeros"),
                         ("top3_sobre_umbral", "Correcto entre los 3 primeros y sobre el umbral")]:
        lineas.append(f"| {texto} | {base[clave]}/{base['presentes']} | {propuesto[clave]}/{propuesto['presentes']} |")
    lineas.append(f"| Falsas alarmas en animales ausentes | {base['falsas_alarmas']}/{base['ausentes']} | "
                  f"{propuesto['falsas_alarmas']}/{propuesto['ausentes']} |")
    v, minimo = veredicto(propuesto)
    vb, _ = veredicto(base)
    lineas += ["", f"Test Card (mínimo {minimo}/{propuesto['presentes']} y 0 falsas alarmas): "
               f"PetRadar **{v}** · modelo base **{vb}**", "",
               "Nota: la seña particular y el contexto (comuna/fecha) no están en los CSV de "
               "evaluación, así que no intervienen en esta tabla; la app los aplica cuando la "
               "persona los ingresa.", "",
               "## Detalle por foto (PetRadar)", "",
               "| Foto | Esperado | 1.er candidato | Mejor puntaje | Resultado |", "|---|---|---|---|---|"]
    lineas += ["| " + " | ".join(map(str, d)) + " |" for d in propuesto["detalle"]]

    (RAIZ / "resultados_evaluacion.md").write_text("\n".join(lineas), encoding="utf-8")
    (RAIZ / "calibracion.json").write_text(
        json.dumps({"pesos": pesos, "umbral": umbral, "delta": delta, "piso": piso}, indent=2),
                                           encoding="utf-8")
    print("\n".join(lineas))
    print("\nGuardado: resultados_evaluacion.md y calibracion.json (la app usa este umbral y pesos).")


if __name__ == "__main__":
    main()
