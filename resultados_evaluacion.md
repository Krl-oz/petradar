# Resultados de la evaluación

Catálogo: 10 mascotas. Ensayo: 13 fotos. Prueba: 10 fotos.

Pesos calibrados en ensayo: {'color': 0.2, 'paleta': 0.0, 'textura': 0.0, 'forma': 0.0, 'marcas': 0.2, 'silueta': 0.1, 'patron': 0.4, 'claras': 0.1}

Umbral calibrado en ensayo: propuesto 0.560 · base 0.280

Regla de candidato dominante (calibrada en ensayo): separación mínima 0.027 y piso 0.504 · base 0.087/0.252. Se acepta al primero si supera el umbral **o** si aventaja al segundo por la separación mínima y supera el piso.

## Fotos de prueba

| Métrica | Modelo base (histograma de color) | PetRadar (8 descriptores + GrabCut) |
|---|---|---|
| Correcto en 1.er lugar | 6/8 | 5/8 |
| Correcto entre los 3 primeros | 7/8 | 7/8 |
| Correcto entre los 3 primeros y sobre el umbral | 7/8 | 6/8 |
| Falsas alarmas en animales ausentes | 2/2 | 1/2 |

Test Card (mínimo 6/8 y 0 falsas alarmas): PetRadar **NO CUMPLE** · modelo base **NO CUMPLE**

Nota: la seña particular y el contexto (comuna/fecha) no están en los CSV de evaluación, así que no intervienen en esta tabla; la app los aplica cuando la persona los ingresa.

## Detalle por foto (PetRadar)

| Foto | Esperado | 1.er candidato | Mejor puntaje | Resultado |
|---|---|---|---|---|
| abraham3.jpg | abraham | abraham | 0.659 | posición 1 |
| bastian3.jpg | bastian | bastian | 0.581 | posición 1 |
| bruno3.png | bruno | bruno | 0.719 | posición 1 |
| juan3.jpg | juan | bruno | 0.748 | posición 2 |
| luna3.jpg | luna | luna | 0.690 | posición 1 |
| manolo3.jpg | manolo | bastian | 0.604 | posición 2 |
| maxi3.jpg | maxi | juan | 0.639 | posición 4 |
| michi3.png | michi | michi | 0.637 | posición 1 |
| carlo2.jpg | ausente | bastian | 0.545 | falsa alarma |
| josefina2.jpeg | ausente | bastian | 0.500 | ok |