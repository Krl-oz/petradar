# Resultados del modelo entrenado

Pares de ensayo: 92 (11 mismo animal, 81 distinto).

Descriptores del modelo: color, paleta, textura, forma, marcas, silueta, patron, claras, cnn

Umbral del modelo: 0.138 · separación mínima 0.150 · piso 0.792

Coeficientes aprendidos (estandarizados): color=+0.679, paleta=+1.082, textura=-0.226, forma=-0.438, marcas=+0.519, silueta=+0.210, patron=+0.614, claras=+0.223, cnn=+2.478

## Fotos de prueba (nunca vistas en el entrenamiento)

| Métrica | Modelo base | Modelo entrenado |
|---|---|---|
| Correcto en 1.er lugar | 6/8 | 7/8 |
| Correcto entre los 3 primeros | 7/8 | 8/8 |
| Correcto entre los 3 primeros y aceptado | 7/8 | 8/8 |
| Falsas alarmas | 2/2 | 0/2 |

## Detalle por foto (modelo entrenado)

| Foto | Esperado | 1.er candidato | Mejor probabilidad | Resultado |
|---|---|---|---|---|
| abraham3.jpg | abraham | abraham | 1.000 | posición 1 |
| bastian3.jpg | bastian | bastian | 0.987 | posición 1 |
| bruno3.png | bruno | bruno | 1.000 | posición 1 |
| juan3.jpg | juan | juan | 0.996 | posición 1 |
| luna3.jpg | luna | luna | 0.999 | posición 1 |
| manolo3.jpg | manolo | bastian | 0.649 | posición 2 |
| maxi3.jpg | maxi | maxi | 0.952 | posición 1 |
| michi3.png | michi | michi | 0.995 | posición 1 |
| carlo2.jpg | ausente | juanka | 0.113 | ok |
| josefina2.jpeg | ausente | bruno | 0.014 | ok |