# Análisis de errores (experimento exploratorio)

Generado por `experimentos/analisis_errores.py`. No modifica la app ni el modelo.

Catálogo: 10 mascotas. Consultas: 13 de ensayo y 10 de prueba.

## 1. ¿Cuánto separa cada descriptor?

Parecido medio (0 a 1) entre cada foto de ensayo/prueba y cada mascota del catálogo de su especie.
Si los dos promedios son casi iguales, el descriptor no ayuda a distinguir animales.

| Descriptor | Mismo animal | Animal distinto | Diferencia |
|---|---|---|---|
| color | 0.493 | 0.169 | +0.324 |
| paleta | 0.714 | 0.546 | +0.168 |
| textura | 0.909 | 0.879 | +0.030 |
| forma | 0.799 | 0.779 | +0.020 |
| marcas | 0.219 | 0.137 | +0.082 |
| silueta | 0.125 | 0.185 | -0.060 |
| patron | 0.879 | 0.829 | +0.050 |
| claras | 0.923 | 0.826 | +0.097 |
| cnn | 0.867 | 0.668 | +0.199 |

Pares: 19 mismo animal y 141 distinto.

## 2. Posición del animal correcto: modelo actual vs. similitud CNN

El modelo actual se entrenó con ensayo, así que sus filas de ensayo no son una medición limpia.
La similitud CNN no se entrena con estos datos.

| Conjunto | Foto | Esperado | Modelo actual: posición (1.º) | CNN: posición (1.º) |
|---|---|---|---|---|
| ensayo | abraham2.jpg | abraham | 1 (abraham) | 1 (abraham) |
| ensayo | bastian2.jpg | bastian | 1 (bastian) | 1 (bastian) |
| ensayo | bruno2.png | bruno | 1 (bruno) | 1 (bruno) |
| ensayo | juan2.jpg | juan | 2 (bruno) | 1 (juan) |
| ensayo | luna2.jpg | luna | 1 (luna) | 1 (luna) |
| ensayo | manolo2.png | manolo | 1 (manolo) | 1 (manolo) |
| ensayo | maxi2.jpg | maxi | 1 (maxi) | 1 (maxi) |
| ensayo | michi2.jpg | michi | 1 (michi) | 1 (michi) |
| ensayo | juanka_patio.png | juanka | 3 (juan) | 1 (juanka) |
| ensayo | juanka_reja.png | juanka | 1 (juanka) | 1 (juanka) |
| ensayo | mimi_avistamiento.png | mimi | 1 (mimi) | 1 (mimi) |
| prueba | abraham3.jpg | abraham | 1 (abraham) | 1 (abraham) |
| prueba | bastian3.jpg | bastian | 1 (bastian) | 1 (bastian) |
| prueba | bruno3.png | bruno | 1 (bruno) | 1 (bruno) |
| prueba | juan3.jpg | juan | 1 (juan) | 1 (juan) |
| prueba | luna3.jpg | luna | 1 (luna) | 1 (luna) |
| prueba | manolo3.jpg | manolo | 2 (bastian) | 2 (juanka) |
| prueba | maxi3.jpg | maxi | 3 (juan) | 1 (maxi) |
| prueba | michi3.png | michi | 1 (michi) | 1 (michi) |

| Conjunto | Modelo actual en 1.er lugar | CNN en 1.er lugar |
|---|---|---|
| ensayo | 9/11 | 11/11 |
| prueba | 6/8 | 7/8 |

## 3. Regresión logística clásica, solo CNN e híbrida

Mismo protocolo para las tres: se entrenan con los pares de ensayo; el umbral es la mayor
probabilidad de un animal ausente de ensayo + 0.01; se mide en prueba. Este protocolo es más
simple que el de `entrenar.py` (no usa la regla de candidato dominante), así que sus números
solo se comparan entre sí, no con `resultados_modelo.md`.

| Variante | Umbral | Correcto en 1.er lugar | Correcto y aceptado | Falsas alarmas |
|---|---|---|---|---|
| clasica | 0.833 | 6/8 | 6/8 | 0/2 |
| cnn | 0.724 | 7/8 | 7/8 | 0/2 |
| hibrida | 0.135 | 7/8 | 7/8 | 0/2 |

Pares de entrenamiento (ensayo): 92 (11 mismo animal, 81 distinto).

