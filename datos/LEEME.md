# Datos para la demo y la evaluación

Usen fotos que tengan permiso para compartir (mascotas propias, de familiares o de amigos)
y contactos ficticios en la demo.

## catalogo/  (las 8 mascotas "perdidas")
Una foto por mascota y una fila en `catalogo.csv`:

```
archivo,nombre,especie,tipo,comuna,lugar,fecha,contacto,senia
luna.jpg,Luna,perro,perdido,Ñuñoa,Plaza Ñuñoa,2026-11-20 18:00,+56 9 0000 0001,collar rojo
```

La columna `senia` es opcional: una seña breve y visible ("collar rojo", "mancha en el ojo").
Si se deja vacía, el algoritmo no la usa y solo compara la foto.

La app carga este catálogo automáticamente la primera vez que se abre.

## evaluacion/ensayo/  (para calibrar el umbral y los pesos)
Fotos DISTINTAS a las del catálogo: misma mascota, otro día, otra postura o fondo.
Al menos 1 por mascota + 2 de animales que no están en el catálogo.

```
archivo,esperado,especie,senia
luna_2.jpg,Luna,perro,collar rojo
gato_vecino.jpg,ausente,gato,
```

`senia` es opcional y se registra tal como la escribiría una persona; se normaliza (sin
tildes ni mayúsculas) antes de compararla.

## evaluacion/prueba/  (la prueba de la Test Card)
Otras 10 fotos nuevas, que no se usaron en ensayo: 8 de las mascotas del catálogo
y 2 de animales ausentes. Mismo formato de `consultas.csv`.

No muevan fotos de prueba a ensayo después de ver los resultados: eso infla la métrica.
