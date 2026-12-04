"""
Entrena el modelo de coincidencia de PetRadar.

Uso:  python entrenar.py

Construye pares de fotos de ENSAYO:
  * mismo animal -> etiqueta 1 (la foto de ensayo con su foto del catálogo)
  * animal distinto -> etiqueta 0 (esa misma foto contra todas las demás)

Entrena una regresión logística sobre los 8 descriptores, calibra el umbral y
la regla de candidato dominante CON ENSAYO, y mide el resultado en PRUEBA (fotos
nunca vistas en el entrenamiento). Guarda modelo.joblib, modelo_info.json y
resultados_modelo.md. La app carga el modelo automáticamente al arrancar.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

import evaluar
from petradar import catalogo as catalogo_mod, extractor, modelo as modelo_mod, raza as raza_mod

RAIZ = Path(__file__).resolve().parent


def firma_datos() -> str:
    """Huella de los archivos que intervienen en el entrenamiento.

    Si cambia (nueva foto de ensayo, nuevo archivo en el catálogo, edición de un
    CSV), la app sabe que el modelo quedó desactualizado y puede reentrenarse.
    """
    rutas = [RAIZ / "datos" / "catalogo" / "catalogo.csv",
             RAIZ / "datos" / "evaluacion" / "ensayo" / "consultas.csv"]
    for carpeta in ["datos/catalogo", "datos/evaluacion/ensayo"]:
        for archivo in (RAIZ / carpeta).iterdir():
            if archivo.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                rutas.append(archivo)
    h = hashlib.sha256()
    for ruta in sorted(set(rutas)):
        if not ruta.exists():
            continue
        est = ruta.stat()
        h.update(str(ruta.relative_to(RAIZ)).encode("utf-8"))
        h.update(str(est.st_mtime_ns).encode())
        h.update(str(est.st_size).encode())
    return h.hexdigest()


def construir_pares(consultas):
    pares, etiquetas = [], []
    for q in consultas:
        if len(q["partes"]) == 0:
            continue
        partes = [dict(zip(evaluar.COLUMNAS, fila)) for fila in q["partes"]]
        if q["esperado"] == "ausente":
            for p in partes:
                pares.append(p)
                etiquetas.append(0)
            continue
        if q["esperado"] not in q["nombres"]:
            continue
        indice = q["nombres"].index(q["esperado"])
        for i, p in enumerate(partes):
            pares.append(p)
            etiquetas.append(1 if i == indice else 0)
    return pares, etiquetas


def main():
    raza_mod.cargar()
    print("Extrayendo características del catálogo...")
    catalogo = evaluar.cargar_catalogo()
    if not catalogo:
        raise SystemExit("El catálogo está vacío. Revisa datos/LEEME.md.")
    ensayo = evaluar.evaluar_conjunto("ensayo", catalogo)
    prueba = evaluar.evaluar_conjunto("prueba", catalogo)
    pares, etiquetas = construir_pares(ensayo)
    if len(set(etiquetas)) < 2:
        raise SystemExit("El ensayo necesita pares de animales iguales y distintos.")

    descriptores = modelo_mod.descriptores_disponibles()
    print(f"Entrenando con {len(pares)} pares "
          f"({etiquetas.count(1)} iguales, {etiquetas.count(0)} distintos) · "
          f"descriptores: {', '.join(descriptores)}")
    pipeline = modelo_mod.entrenar(pares, etiquetas, descriptores)
    envuelto = modelo_mod.Modelo(pipeline, info={"descriptores": descriptores})

    # Calibración y evaluación con el modelo activo.
    extractor.MODELO = envuelto
    resumen = evaluar._resumen(ensayo, {}, "propuesto")
    # Calibración de la regla de decisión, usando SOLO fotos de ensayo:
    #   umbral  -> por encima del peor animal ausente;
    #   delta   -> sobre la mayor separación vista en un ausente + margen;
    #   piso    -> justo bajo el peor acierto, para rescatar casos dudosos
    #              cuando el primero aventaja claramente al segundo.
    gaps_ausentes = []
    for q in ensayo:
        s = evaluar.puntajes(q, {}, "propuesto")
        if len(s) < 2:
            continue
        orden = np.argsort(-s)
        gap = float(s[orden[0]] - s[orden[1]])
        if q["esperado"] == "ausente":
            gaps_ausentes.append(gap)
    umbral = (round(float(resumen["ausentes"].max()) + 0.005, 3)
              if len(resumen["ausentes"]) else 0.5)
    delta = round(max(gaps_ausentes) + 0.035, 3) if gaps_ausentes else 0.0
    piso = (round(float(resumen["correctos"].min()) - 0.01, 3)
            if len(resumen["correctos"]) else 0.0)
    envuelto.umbral = umbral

    propuesto = evaluar.medir(prueba, {}, umbral, "propuesto", delta=delta, piso=piso)
    base = evaluar.medir(prueba, {}, umbral, "base")
    modelo_mod.guardar(pipeline, umbral, {
        "delta": delta, "piso": piso,
        "datos_firma": firma_datos(),
        "pares_entrenamiento": len(pares), "pares_iguales": etiquetas.count(1),
        "pares_distintos": etiquetas.count(0),
    }, descriptores=descriptores)
    # La app usa las huellas guardadas en SQLite: se recalculan para que sean
    # exactamente las mismas que vio el modelo durante el entrenamiento.
    catalogo_mod.iniciar()
    recalculadas = catalogo_mod.migrar_huellas(forzar=True)
    print(f"Huellas sincronizadas en la base: {recalculadas}")

    lineas = ["# Resultados del modelo entrenado", "",
              f"Pares de ensayo: {len(pares)} ({etiquetas.count(1)} mismo animal, "
              f"{etiquetas.count(0)} distinto).", "",
              f"Descriptores del modelo: {', '.join(descriptores)}", "",
              f"Umbral del modelo: {umbral:.3f} · separación mínima {delta:.3f} · piso {piso:.3f}", "",
              "Coeficientes aprendidos (estandarizados): "
              + ", ".join(f"{k}={v:+.3f}" for k, v in envuelto.pesos_aprendidos().items()), "",
              "## Fotos de prueba (nunca vistas en el entrenamiento)", "",
              "| Métrica | Modelo base | Modelo entrenado |", "|---|---|---|"]
    for clave, texto in [("top1", "Correcto en 1.er lugar"),
                         ("top3", "Correcto entre los 3 primeros"),
                         ("top3_sobre_umbral", "Correcto entre los 3 primeros y aceptado")]:
        lineas.append(f"| {texto} | {base[clave]}/{base['presentes']} | "
                      f"{propuesto[clave]}/{propuesto['presentes']} |")
    lineas.append(f"| Falsas alarmas | {base['falsas_alarmas']}/{base['ausentes']} | "
                  f"{propuesto['falsas_alarmas']}/{propuesto['ausentes']} |")
    lineas += ["", "## Detalle por foto (modelo entrenado)", "",
               "| Foto | Esperado | 1.er candidato | Mejor probabilidad | Resultado |",
               "|---|---|---|---|---|"]
    lineas += ["| " + " | ".join(map(str, d)) + " |" for d in propuesto["detalle"]]
    (RAIZ / "resultados_modelo.md").write_text("\n".join(lineas), encoding="utf-8")
    print("\n".join(lineas[:18]))
    print("\nGuardado: modelo.joblib, modelo_info.json y resultados_modelo.md")
    return {"umbral": umbral, "delta": delta, "piso": piso,
            "pares": len(pares), "top1": propuesto["top1"],
            "presentes": propuesto["presentes"],
            "falsas_alarmas": propuesto["falsas_alarmas"]}


if __name__ == "__main__":
    main()
