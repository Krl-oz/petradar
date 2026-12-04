# Resultados del modelo entrenado

Pares de ensayo: 92 (11 mismo animal, 81 distinto).

Umbral del modelo: 0.828 · separación mínima 0.190 · piso 0.498

Coeficientes aprendidos (estandarizados): color=+1.249, paleta=+1.194, textura=-0.152, forma=-0.354, marcas=+0.688, silueta=+0.066, patron=+0.925, claras=-0.179

## Fotos de prueba (nunca vistas en el entrenamiento)

| Métrica | Modelo base | Modelo entrenado |
|---|---|---|
| Correcto en 1.er lugar | 6/8 | 6/8 |
| Correcto entre los 3 primeros | 7/8 | 8/8 |
| Correcto entre los 3 primeros y aceptado | 6/8 | 6/8 |
| Falsas alarmas | 2/2 | 0/2 |

## Detalle por foto (modelo entrenado)

| Foto | Esperado | 1.er candidato | Mejor probabilidad | Resultado |
|---|---|---|---|---|
| abraham3.jpg | abraham | abraham | 0.998 | posición 1 |
| bastian3.jpg | bastian | bastian | 0.974 | posición 1 |
| bruno3.png | bruno | bruno | 1.000 | posición 1 |
| juan3.jpg | juan | juan | 0.999 | posición 1 |
| luna3.jpg | luna | luna | 0.998 | posición 1 |
| manolo3.jpg | manolo | bastian | 0.791 | posición 2 |
| maxi3.jpg | maxi | juan | 0.929 | posición 3 |
| michi3.png | michi | michi | 0.975 | posición 1 |
| carlo2.jpg | ausente | juanka | 0.295 | ok |
| josefina2.jpeg | ausente | bastian | 0.638 | ok |