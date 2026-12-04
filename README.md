---
title: PetRadar
emoji: 🐾
colorFrom: yellow
colorTo: blue
sdk: gradio
sdk_version: 5.49.1
app_file: app.py
pinned: false
---

# PetRadar

Identificación de mascotas extraviadas mediante **extracción visual de características**.
Proyecto Capstone · Samsung Innovation Campus Chile 2026 · Inteligencia Artificial.

Equipo: Felipe Paimilla, Bastian Vega, Abraham Zapata, Carlos Concha, Debora Caceres, Carolina Pino.

## El problema

Quien ve un perro o gato que parece perdido no sabe si alguien lo está buscando, y tendría
que revisar publicaciones en muchos grupos y redes. Quien perdió a su mascota necesita pistas
concretas: una foto, un lugar y una fecha. PetRadar compara la foto de un avistamiento con un
catálogo de mascotas perdidas, muestra las más parecidas y guarda dónde y cuándo se vio al animal.

## Cómo funciona

Ocho características se calculan con algoritmos clásicos de visión por computador (OpenCV y
scikit-image), explicables línea a línea en [`petradar/extractor.py`](petradar/extractor.py).
La novena es una **huella CNN**: una ResNet18 local, sin entrenar con nuestras mascotas,
convierte el recorte del animal en un vector de 512 números y se compara por similitud coseno.
La decisión final la toma un modelo de **regresión logística** entrenado con pares de fotos
(`petradar/modelo.py`), liviano y explicable: sus coeficientes indican qué descriptores pesa
más. Sin PyTorch instalado, la app funciona con los 8 descriptores clásicos. La raza se estima
con la misma CNN y se muestra solo como pista informativa (ver más abajo).

```
foto(s) ─► preprocesamiento ─► GrabCut ─► 8 descriptores + perfil ─► modelo entrenado ─► top 3
                                     └─► CNN de raza (informativa)
           (orientar,          (separa     color HSV          parecido 0-1
            reducir)            animal      paleta k-means     por descriptor,
                                y fondo)    textura LBP        probabilidad 0-1
                                            forma HOG
                                            marcas AKAZE
                                            silueta Hu
                                            mapa espacial 4x4
                                            marcas claras
                                            perfil de silueta
```

Si hay varias fotos de la misma mascota (al publicarla o al buscarla), se prueba cada
combinación y se conserva **la mejor vista**. Así una foto de casa y otra de la calle no se
penalizan por tener fondos distintos.

| Paso | Algoritmo | Qué captura | Cómo se compara |
|---|---|---|---|
| Aislar al animal | GrabCut (OpenCV) | Quita el fondo de la calle, que confundía al prototipo anterior | — |
| Color | Histograma HSV 24×6×6 | Distribución de colores del pelaje | Intersección de histogramas |
| Paleta | k-means (k=5) en espacio Lab | Colores dominantes con nombre: "café", "blanco"... | Proporción de color compartida |
| Textura | LBP uniforme (16 vecinos, radio 2) | Tipo de pelaje; casi no cambia con la luz | Intersección de histogramas |
| Forma | HOG sobre el recorte del animal | Silueta y orientación de bordes | Similitud coseno |
| Marcas | Puntos AKAZE + prueba de razón de Lowe | Detalles locales: manchas, collar | Fracción de puntos emparejados |
| Silueta | 7 Momentos de Hu del contorno | Forma global, invariante a escala y giro | Distancia euclidiana normalizada |
| **Patrón espacial (7.º)** | Mapa 4×4 de color medio relativo (Lab) | **Dónde** están las manchas; la paleta solo dice qué colores hay | Diferencia media absoluta |
| **Marcas claras (8.º)** | Exceso de pelaje claro en patas y pecho sobre el promedio | Patas o pecho blancos en un animal oscuro | Diferencia media absoluta |
| **Huella CNN (9.º)** | ResNet18 local (ImageNet) sobre el recorte del animal, promediada con su espejo | Apariencia general, más estable que el color frente a luz y pose | Similitud coseno |
| **Perfil de silueta** | Ancho del animal en 8 franjas de altura + proporciones | Perro alargado, rechoncho, de patas cortas | Diferencia media; pista débil (máx. 10 %) |
| **Raza (informativa)** | CNN local (ResNet18 + regresión logística propia) | Probabilidad de cada raza; no identifica al individuo | Se muestra, no altera el puntaje |

La especie (perro o gato) la indica la persona: filtra el catálogo antes de comparar.
Los pesos de los ocho descriptores, el umbral y la regla de aceptación se calibran con
fotos de ensayo (`evaluar.py`).

**Dos pistas adicionales que no salen de la foto** (`petradar/contexto.py`), ambas opcionales:

| Pista | Cómo se usa | Cuándo ayuda |
|---|---|---|
| Seña particular escrita | Se comparan las palabras y los colores mencionados; "sin collar" contradice "collar rojo" | Dos animales muy parecidos con un detalle distinto |
| Comuna y fecha | Factor por distancia entre comunas y por días entre pérdida y avistamiento | Evitar candidatos lejanos o de antes de la pérdida |

Si alguna falta, su factor es neutro (1.0). Si contradice, reduce el puntaje. Además, si el
primer candidato aventaja claramente al segundo y supera un piso mínimo, se acepta como
**candidato dominante** aunque no llegue al umbral global (regla calibrada en ensayo).

**Modelo base** para comparar en el informe: un histograma de color de toda la foto, sin
aislar al animal y sin los otros descriptores.

## Estructura

```
webapp.py + web/        Interfaz web propia (recomendada) -> http://localhost:7860
app.py                  Prototipo web alternativo (Gradio) -> http://localhost:7860
entrenar.py             Entrena el modelo de coincidencia con pares de fotos
petradar/modelo.py      Regresión logística entrenada + carga/guardado
evaluar.py              Evaluación de la Test Card y comparación con el modelo base
petradar/extractor.py   Extracción de características y comparación (8 descriptores + perfil)
petradar/contexto.py    Seña escrita y contexto comuna/fecha -> factores de ajuste
petradar/catalogo.py    Base de datos SQLite: publicaciones, búsqueda, avistamientos
petradar/raza.py        CNN local de razas (ResNet18 + regresión logística)
entrenar_razas_cnn.py   Entrena el clasificador de razas con Stanford Dogs
experimentos/           Análisis de errores del modelo
datos/                  Fotos del catálogo y de evaluación (ver datos/LEEME.md)
pruebas/                Pruebas automáticas y generador de datos sintéticos
diseno_referencia/      Maqueta HTML/CSS usada como referencia para la web
resultados_*.md         Métricas generadas por evaluar.py y entrenar.py
```

El repositorio trae **todo lo necesario** para usar y reentrenar el proyecto sin descargar
nada aparte (salvo las librerías de Python):

- Modelos entrenados: `modelo.joblib`, `raza_cnn_backbone.pt`, `raza_cnn_head.joblib`.
- `datos/catalogo/` y `datos/evaluacion/`: fotos del catálogo, de ensayo y de prueba.
- `datos/razas/stanford/`: el dataset Stanford Dogs (20.580 fotos, ~780 MB) partido en
  14 archivos parquet de menos de 70 MB para respetar el límite de GitHub, más la caché
  `embeddings_cnn.npz`. Los scripts de entrenamiento leen todos los `*.parquet` en orden.
- `datos_app/`: la base SQLite con las publicaciones y avistamientos de la demo y sus fotos.

Por el dataset de razas, clonar tarda unos minutos (~900 MB en total).

## Ejecutar en el computador

Requiere Python 3.10 o superior.

```bash
pip install -r requirements.txt
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu   # huella CNN (recomendado)
python entrenar.py      # una vez: entrena el modelo con las fotos de ensayo
python webapp.py        # interfaz web recomendada
```

Abre **http://localhost:7860**. Si quieres usar la versión Gradio, ejecuta `python app.py`
en otra terminal (usa el puerto 7860; cambia `PORT=7861` para la web si la necesitas junto).

La web envía la foto original sin recompresiones: evita el desajuste de colores que tenía
Gradio al convertir subidas a webp. Tiene vista previa, tarjetas de candidatas, desglose,
registro de avistamientos y catálogo. La casilla "ya recortado" permite saltarse GrabCut
cuando subes una foto recortada al animal.

**Varias fotos (recomendado):**
- Al **publicar una mascota perdida** puedes subir hasta 4 fotos (la principal y otros ángulos
  o fondos). El buscador compara cada avistamiento contra la vista más parecida.
- Al **buscar un avistamiento** también puedes subir hasta 4 fotos. El sistema prueba todas
  las combinaciones y usa la que mejor coincide; al registrar el avistamiento guarda esa foto.
- Si el animal se ve distinto por el fondo, la luz o la pose, dos o tres fotos mejoran mucho
  el resultado. En la prueba real del dachshund, una sola foto con fondo de pasto contra una
  publicación con fondo de tierra daba 0.119; con las dos vistas subió a 1.0.
- Si ninguna candidata supera el umbral, se muestran las 3 más parecidas como **baja confianza**
  para que la persona decida; solo se registra el avistamiento si reconoce a su mascota.

## Modelo entrenado

`entrenar.py` construye pares de fotos de **ensayo**: mismo animal (etiqueta 1) y animal
distinto (etiqueta 0). Entrena una regresión logística sobre los 8 descriptores y guarda:

- `modelo.joblib`: el modelo entrenado.
- `modelo_info.json`: umbral, regla de aceptación y coeficientes aprendidos.
- `resultados_modelo.md`: métricas en las fotos de **prueba**, nunca vistas en el entrenamiento.

La app carga el modelo automáticamente. Si no existe, usa los pesos calibrados por
`evaluar.py`, así que el proyecto sigue funcionando sin entrenar.

### Clasificador de razas (CNN local, sin APIs)

`entrenar_razas_cnn.py` entrena un clasificador con los parquet de **Stanford Dogs**
(120 razas, 20.580 fotos) guardados en `datos/razas/stanford/`:

1. Descarga los pesos de ResNet18 una vez y los guarda en `raza_cnn_backbone.pt`.
2. Extrae embeddings de 512 dimensiones por foto (cacheados en `embeddings_cnn.npz`).
3. Entrena una regresión logística propia encima (`raza_cnn_head.joblib`).
4. Precisión en validación: **~62 % en 120 razas**, sin servicios externos.

La raza estimada se calcula con la CNN y se muestra como "Raza estimada" en las fichas y
en el desglose. **No modifica el puntaje**: al probarla como descriptor interno, sus errores
(en razas no presentes en Stanford Dogs, como el dachshund) degradaban el ranking. Queda
como pista informativa para la persona, mientras el modelo de identidad usa los otros
8 descriptores. Si falta el modelo de razas, la app sigue funcionando igual. Para
reentrenar: `python entrenar_razas_cnn.py` y luego `python entrenar.py`.

**Reentrenamiento automático:** `modelo_info.json` guarda una firma de los archivos de
catálogo y ensayo. Si agregas o editas una foto de ensayo, la web detecta el cambio y
reentrena al arrancar. También puedes forzarlo con el botón *Reentrenar con las fotos
actuales* en la pestaña Catálogo, o con `POST /api/reentrenar`. Después de entrenar se
recalculan las huellas guardadas en SQLite para que coincidan con el modelo.

**Cómo enseñarle una mascota nueva:** guarda una foto suya en `datos/catalogo/` y su
fila en `catalogo.csv`; guarda otra foto (otro día o ángulo) en
`datos/evaluacion/ensayo/` y su fila en `consultas.csv` con `esperado` = el nombre.
Al reiniciar o pulsar *Reentrenar*, el modelo aprende a reconocerla. Dentro de la app
puedes publicar la mascota perdida desde *Perdí a mi mascota*, y en *Catálogo* verás
sus avistamientos vinculados.

**Duplicados:** la pestaña Catálogo muestra un panel con las publicaciones que
comparten exactamente la misma foto (comparada por hash MD5). Cada tarjeta tiene un
botón *Eliminar* con confirmación; al borrar se limpian sus avistamientos vinculados
y se elimina el archivo de foto si ninguna otra publicación lo usa. Endpoint:
`DELETE /api/publicacion/{id}` y `GET /api/duplicados`.

## Ejecutar en Google Colab

```python
!git clone https://github.com/USUARIO/petradar.git   # reemplazar USUARIO por la cuenta del equipo
%cd petradar
!pip install -q -r requirements.txt
!python app.py
```

En Colab se crea un enlace público temporal. No se necesita GPU.

## Publicar en la web (Hugging Face Spaces, gratis)

1. Crear una cuenta en https://huggingface.co y luego **New Space**: SDK **Gradio**, hardware **CPU basic (free)**.
2. Subir todos los archivos de este repositorio (o conectar el repositorio de GitHub). El
   encabezado de este README ya configura el Space.
3. Esperar a que termine la construcción. La app queda en `https://huggingface.co/spaces/USUARIO/petradar`.

El catálogo de `datos/catalogo/` se carga cada vez que el Space arranca. Los avistamientos que
se registran en la web se pierden si el Space se reinicia (el almacenamiento gratuito no es
permanente), lo que es suficiente para la demo.

## Evaluar (Test Card)

1. Poner las fotos como indica [`datos/LEEME.md`](datos/LEEME.md): 8 mascotas en el catálogo,
   fotos de ensayo para calibrar y 10 fotos de prueba nuevas (8 presentes y 2 ausentes).
2. Ejecutar:

```bash
python evaluar.py
```

Genera `resultados_evaluacion.md` (tabla para el informe, comparando con el modelo base) y
`calibracion.json` (pesos, umbral, `delta` y `piso` que usa la app). Criterio de éxito: el animal
correcto aparece entre los 3 primeros y es aceptado en al menos 6 de 8 casos, y las 2 fotos
ausentes no generan falsas alarmas. Se acepta un caso si supera el umbral **o** si es candidato
dominante (separación ≥ `delta` sobre el piso). `delta` se calcula en ensayo como el mayor
"gap" de los animales ausentes más un margen de seguridad; el piso es el 90 % del umbral.

Para probar que todo corre sin fotos reales:

```bash
python pruebas/datos_sinteticos.py /tmp/sint
python evaluar.py --datos /tmp/sint
python -m pytest pruebas -q
```

Los datos sintéticos solo comprueban el código; **no miden la precisión con mascotas reales**.

## Limitaciones

- Una mascota por foto. Si hay dos animales, hay que recortar antes de subir.
- GrabCut asume que el animal está aproximadamente al centro; si falla, se usa una elipse central.
- Animales de color uniforme y parecido (por ejemplo, dos perros negros) son difíciles de
  distinguir solo con características visuales.
- La iluminación fuerte cambia el color; la textura LBP y la ecualización lo compensan en parte.
- Con una sola foto y un fondo muy distinto, el puntaje visual puede bajar (0.5–0.7). La regla
  de candidato dominante lo rescata si el primero aventaja claramente al segundo; si no,
  conviene subir 2–4 fotos de la mascota o bajar el parecido mínimo.
- El parecido es una pista, no una identificación: la familia confirma si es su mascota.

## Próximos pasos

- Recorte manual del animal en la interfaz cuando GrabCut no lo aísla bien.
- Mapa de avistamientos y aviso a la familia cuando se registra uno nuevo.
- Ampliar el conjunto de evaluación con más mascotas y condiciones de luz.
- Medir con más pares reales de fondo distinto (casa vs. calle) para seguir ajustando el umbral.
