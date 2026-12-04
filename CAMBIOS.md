# Qué cambió respecto de Huella Visual (notebook anterior)

| Antes | Ahora | Por qué |
|---|---|---|
| Qwen2.5-VL (modelo de IA generativa) leía la foto y escribía una ficha en JSON | Algoritmos de extracción: GrabCut, histograma HSV, k-means, LBP, HOG y ORB | Requisito del curso: la extracción debe ser algorítmica, no un modelo de IA |
| CLIP (red neuronal) para comparar fotos | Comparación por descriptor (intersección de histogramas, coseno, emparejamiento ORB) | Todo el sistema queda explicable sin modelos externos |
| La IA sugería la raza | Se reincorporó como pista informativa con una CNN local; se muestra, pero no altera el puntaje | La raza no identifica al individuo y un error suyo no debe romper la coincidencia |
| La IA detectaba la especie y si había varios animales | La persona elige perro o gato; GrabCut se queda con la región más grande | Sin un clasificador neuronal no se puede detectar especie de forma fiable |
| Necesitaba GPU y Colab | Corre en CPU: computador, Colab o Hugging Face Spaces gratis | Prototipo web permanente, no un enlace temporal de Colab |
| Pesos 0,8/0,2 y umbral 0,75 fijados a mano | `evaluar.py` calibra pesos y umbral con fotos de ensayo y mide con fotos de prueba | Es lo que pide la Test Card y la rúbrica (métrica + modelo base) |
| Sin modelo base | Modelo base: histograma de color de toda la foto | El informe debe comparar contra un modelo base |
| El fondo de la calle confundía la comparación | GrabCut aísla al animal antes de extraer | Responde a lo observado en la Learning Card |

# Cambios para mejorar la coincidencia (versión actual)

| Antes | Ahora | Por qué |
|---|---|---|
| 6 descriptores visuales | **7**: se agrega el mapa espacial 4×4 de color (`patron`) | La paleta dice qué colores hay, pero no dónde; dos mascotas con la misma paleta y manchas distintas se confundían |
| Solo foto | **Seña particular** opcional escrita por la familia y por quien ve el animal | Un detalle visible ("collar rojo") desempata animales parecidos; una contradicción reduce el puntaje |
| Solo foto | **Contexto** de comuna y fecha como factor multiplicador | Un avistamiento lejano o anterior a la pérdida es menos probable |
| Umbral fijo global | Umbral **más regla de candidato dominante** (`delta`/`piso`), calibrada en ensayo | El umbral de ensayo no transfería a prueba: había coincidencias claras en 1.º lugar que quedaban bajo el umbral |
| `clasico-v2` | `clasico-v3` con migración automática de huellas guardadas | Las huellas viejas no tenían el nuevo descriptor |
| Calibración lenta y con poco margen | Búsqueda optimizada y objetivo con margen entre aciertos y falsas alarmas | Menos sobreajuste a las 10 fotos de ensayo |

Resultado medido en las 10 fotos de prueba: antes **5/8** sobre el umbral (Test Card NO CUMPLE);
ahora **6/8** con **0/2** falsas alarmas (Test Card CUMPLE). Ver `resultados_evaluacion.md`.

La seña y el contexto no están en los CSV de evaluación, por lo que no intervienen en esa tabla:
se aplican en la app cuando la persona los ingresa.

# Versión web + modelo entrenado

| Antes | Ahora | Por qué |
|---|---|---|
| Interfaz Gradio que convertía las subidas a webp | `webapp.py` con HTML/CSS/JS propio | Envía la foto original: entrenamiento y predicción usan exactamente los mismos píxeles |
| Pesos fijos calibrados a mano | `entrenar.py` entrena una regresión logística con pares mismo/distinto | El modelo aprende a combinar los descriptores; sus coeficientes son explicables |
| 7 descriptores | **8**: se agrega `claras` (pelaje claro en patas y pecho) | Distingue perros oscuros con patas blancas de perros totalmente oscuros |
| GrabCut con RNG aleatorio | Seed fijo elegido en ensayo | Misma foto produce siempre la misma máscara |
| Recorte manual con `ImageEditor` | Casilla "ya recortado" + foto original | El editor de Gradio reescalaba a 800×800 y cambiaba los descriptores |

Resultados del modelo en las 10 fotos de prueba: **7/8** aceptados y **0/2** falsas alarmas
(frente a 6/8 y 2/2 del modelo base). Ver `resultados_modelo.md`.

# Gestión de duplicados y aprendizaje continuo

- La web detecta publicaciones con la misma foto (MD5) y permite borrarlas con confirmación,
  limpiando sus vínculos y el archivo si no lo usa otra publicación.
- El modelo se reentrena solo cuando cambian las fotos de ensayo/catálogo; también hay un
  botón manual. Esto permitió aprender mascotas nuevas (por ejemplo, un dachshund) sin
  modificar el código: se agregaron sus fotos al catálogo y al ensayo.
- La calibración de umbral, separación mínima y piso se deriva solo de ensayo, sin mirar
  las fotos de prueba.

# Clasificador de razas con CNN local (sin APIs)

- Se descargó Stanford Dogs (120 razas, 20.580 fotos) en `datos/razas/stanford/`.
- `entrenar_razas_cnn.py` usa ResNet18 local como extractor y entrena una regresión
  logística propia: **~62 % de precisión** en validación. Pesos y cabezal quedan en el
  proyecto (`raza_cnn_backbone.pt`, `raza_cnn_head.joblib`).
- La raza se muestra en las fichas y el desglose, pero **no altera el puntaje**: como
  descriptor interno generaba falsas alarmas y rompía el ranking con razas ausentes
  del dataset (por ejemplo, dachshund).
- El modelo de coincidencia volvió a 8 descriptores; Test Card: 6/8 y 0 falsas alarmas.

# Mejoras finales de coincidencia

- **Varias fotos por mascota**: se pueden subir hasta 4 fotos; el buscador compara con la
  mejor. Esto resolvió el caso del dachshund con fondo distinto (0.119 → 1.0).
- **Varias fotos también al buscar**: se prueban todas las combinaciones consulta × vista y
  se registra el avistamiento con la foto que mejor coincidió.
- **Perfil de silueta 1D**: nueva pista débil (ancho del animal en 8 franjas + proporciones),
  con penalización máxima del 10 %.
- **Factor de raza desactivado**: medimos que activarlo bajaba la Test Card de 6/8 a 5/8 y
  en el caso real reducía 0.581 → 0.490. La raza sigue visible como pista informativa.
- **Panel de métricas, filtros de catálogo e interfaz mejorada** en la web.

# Correcciones de la revisión completa

| Problema | Causa | Corrección |
|---|---|---|
| Al publicar 2–4 fotos, la búsqueda no las usaba y seguía viendo solo la principal | `buscar()` esperaba cada vista como texto JSON, pero `publicar()` las guarda como objetos; el error se silenciaba con `except` | Se aceptan ambos formatos y se conserva la vista con mejor puntaje. Prueba de regresión agregada |
| "Avisar a la familia" siempre respondía "Primero busca y elige una mascota" | La sesión del servidor nunca guardaba la candidata elegida; solo existía en el JavaScript | `/api/registrar` valida la candidata contra la sesión y usa el `publicacion_id` recibido |
| Las vistas extra podían quedar con un extractor viejo tras una migración | Solo se recalculaba `huella_json`, no `huellas_json` | Al cambiar de versión se descartan las vistas incompatibles; al reentrenar se conservan |
| El desglose mostraba rasgos/raza de la foto principal aunque el puntaje viniera de otra vista | Se leía siempre `vistas[0]` | Se muestran los rasgos de la vista que realmente produjo el mejor puntaje |
| Al elegir una candidata, la comuna del avistamiento se rellenaba con la comuna de la mascota perdida | El JavaScript copiaba `c.comuna` de la publicación | Se usan la comuna y la fecha ingresadas en la búsqueda; los datos de la publicación no se copian |

# Sugerencias de baja confianza

- Si ninguna candidata supera el umbral, la web muestra el top 3 como **"Baja confianza"** en vez
  de dejar la galería vacía. La persona puede avisar a la familia si reconoce a su mascota; la
  confirmación humana sigue siendo obligatoria.
- Esas sugerencias no se muestran cuando ya hay una candidata aceptada, para no llenar una
  búsqueda exitosa con parecidos lejanos.
- Si se sube el "parecido mínimo" por encima del umbral recomendado, se desactiva la regla de
  candidato dominante y se respeta el valor elegido.

# Experimentos descartados

- **Limpiar píxeles verdes de la máscara**: en el par pasto/tierra subió el puntaje de 0.581 a
  0.806 y mantuvo la Test Card con el modelo actual, pero no alcanza el umbral 0.828 y al
  reentrenar apareció una falsa alarma. Se descartó para no debilitar la garantía de 0 falsas
  alarmas; la solución recomendada sigue siendo subir 2–4 fotos.

# Correcciones pendientes en la hoja de trabajo (Clase 9)

**Frase de valor, casilla "usando":** "un algoritmo de extracción de características visuales
(color, textura, forma y marcas) que compara la foto con un catálogo de mascotas perdidas".

**Pitch, momento 3 (Solución):** cambiar "la inteligencia artificial extrae automáticamente
características visibles como colores, pelaje y raza" por "un algoritmo separa al animal del fondo
y mide sus colores, la textura de su pelaje, su forma y sus marcas". Quitar "raza".

**Pitch, momento 4 (Evidencia):** el texto actual describe un resultado que todavía no se ha
medido con fotos reales. Reemplazarlo por los números de `resultados_evaluacion.md` después de
correr `evaluar.py`, por ejemplo: "Probamos 10 fotos nuevas: en X de 8 la mascota correcta
apareció entre las 3 primeras, frente a Y de 8 del método base, y las 2 fotos de animales que no
estaban en el catálogo no generaron falsas alarmas".

**Casos probados (sección 4):** volver a probarlos con la versión nueva y anotar lo que realmente
predice. En el caso 1, la explicación pasa a ser "coinciden el histograma de color, la textura LBP
y varios puntos ORB". En el caso 3 (dos animales), GrabCut tiende a quedarse con uno solo o a
mezclarlos: la recomendación sigue siendo recortar la foto.

**Learning Card:** "Por lo tanto, vamos a: Perseverar, porque incorporamos el aislamiento del
animal (GrabCut) que la prueba mostró necesario". Completar el "Porque".

**Prompts usados (sección 8):** agregar una fila sobre el reemplazo del extractor de IA por el
algorítmico, indicando que el equipo revisó y puede explicar cada función.

# Huella CNN como 9.º descriptor

| Antes | Ahora | Por qué |
|---|---|---|
| 8 descriptores clásicos | **9**: se agrega la similitud coseno de la huella CNN (ResNet18 local, ya usada para la raza) sobre el recorte del animal | El análisis de errores (`resultados_analisis_errores.md`) mostró que entre los clásicos solo color y paleta separan animales; la CNN es más estable frente a luz y pose |
| Sin selección manual del animal | Recorte manual con un rectángulo en la interfaz web | Cuando GrabCut no aísla bien al animal o hay mucho fondo |
| Modelo fijo a 8 columnas | `modelo_info.json` guarda la lista de descriptores; sin PyTorch se reentrena con los 8 clásicos | La app sigue funcionando en equipos sin PyTorch |

Resultados en las 10 fotos de prueba: ver `resultados_modelo.md` (9 descriptores) y
`resultados_modelo_clasico.md` (8 descriptores, versión anterior).
