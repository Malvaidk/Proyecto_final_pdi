

### 1. ROI automático

El programa busca un cambio en la densidad de bordes horizontales para estimar dónde empieza la zona de interés. El ROI resultante abarca todo el ancho de la imagen desde esa altura hasta la parte inferior, y descarta parte del fondo superior.

Para estimarlo se usan:

- Escala de grises.
- Filtro de mediana de `5×5`.
- CLAHE con `clipLimit=2.0` y rejilla de `8×8`.
- Gradiente morfológico con elemento elíptico de `3×3`.
- Suavizado gaussiano de `15×15`.
- Umbral automático de Otsu.

La altura del corte se adapta a la imagen. Si el detector no encuentra un cambio claro, utiliza un corte de respaldo del 25% de la altura.

### 2. Preparación en escala de grises

La imagen se convierte a escala de grises y se aplica la máscara del ROI. A partir de aquí se crean dos ramas de procesamiento que se combinan más adelante.

### 3. Rama de textura: gradiente morfológico

1. **Mediana `5×5`:** reduce ruido pequeño conservando mejor los bordes que un suavizado más fuerte.
2. **CLAHE (`clipLimit=2.0`, rejilla `8×8`):** mejora el contraste local, útil cuando hay sombras o zonas oscuras.
3. **Gradiente morfológico, elemento elíptico `3×3`:** calcula la diferencia entre dilatación y erosión; resalta cambios y bordes de la textura.
4. **Gaussiano `15×15`:** suaviza el mapa de gradiente para formar zonas más continuas.
5. **Otsu:** determina automáticamente el umbral que separa valores bajos y altos del mapa.
6. **Cierre morfológico, elipse `15×15`:** une pequeños cortes en las zonas detectadas.
7. **Apertura morfológica, elipse `9×9`:** elimina detalles pequeños que quedan aislados.

El resultado es una máscara de las zonas con textura o variación local.

### 4. Rama de detalles claros y oscuros

Esta rama parte de la imagen en escala de grises dentro del ROI:

1. **Corrección gamma (`γ=0.8`):** aclara las zonas oscuras y ayuda a recuperar detalles en sombra.
2. **Filtro bilateral (`d=9`, `sigmaColor=75`, `sigmaSpace=75`):** reduce ruido procurando conservar los bordes.
3. **Top-hat y black-hat, elemento elíptico `35×35`:**
   - Top-hat resalta detalles claros más pequeños que el elemento estructurante.
   - Black-hat resalta detalles oscuros más pequeños que el elemento estructurante.
4. **Otsu por separado:** crea una máscara binaria para cada resultado.
5. **OR lógico:** combina las máscaras de top-hat y black-hat para conservar detalles claros u oscuros.
6. **Apertura `5×5`:** quita puntos pequeños de la máscara.
7. **Cierre `21×21`:** rellena huecos chicos y une detalles cercanos.

### 5. Máscara automática de color

En paralelo, el programa analiza el color original en HSV, solo dentro del ROI. Busca el tono dominante entre píxeles saturados (`S≥80`, `V≥25`) y considera una banda de `±8` unidades de tono.

La banda se excluye de la máscara únicamente si los píxeles muy saturados (`S≥95`, `V≥25`) ocupan entre el 5% y el 30% del ROI. Así, la regla se aplica según el contenido de cada imagen y no según su nombre.

Es una heurística de color, no una clasificación semántica: si los residuos tienen el mismo tono dominante que el fondo, algunos también podrían excluirse.

### 6. Combinación de máscaras

1. Se combina con **AND lógico** la máscara de detalles claros/oscuros y la máscara de gradiente, que ya incluye la máscara automática de color.
2. Se aplica un **cierre morfológico elíptico de `9×9`** para unir pequeñas separaciones.
3. Se vuelve a aplicar el ROI para mantener el resultado dentro de la zona de interés.

El AND conserva los píxeles que coinciden en ambas ramas, reduciendo detecciones que aparecen solo en una de ellas.

### 7. Relleno y filtro de regiones

1. `findContours` con `RETR_EXTERNAL` obtiene los contornos exteriores.
2. `drawContours` con `FILLED` rellena las regiones delimitadas. Después, se vuelve a limitar el relleno al ROI.
3. `connectedComponentsWithStats` etiqueta regiones con conectividad de 8 vecinos.
4. Se eliminan componentes menores al área mínima: `1500 × escala_x × escala_y` píxeles en la imagen de trabajo.

El relleno ayuda a cubrir huecos cerrados dentro de una región. No puede rellenar zonas abiertas hacia el exterior de la máscara.

### 8. Resultado

La máscara se escala al tamaño original y se aplica a la imagen a color. El porcentaje de cobertura se calcula como el área segmentada dividida entre el área del ROI.

## Resumen del flujo

```text
Imagen → ROI automático → escala de grises
                         ├─ mediana → CLAHE → gradiente → Gaussiano → Otsu
                         │  → cierre → apertura ───────────────┐
                         └─ gamma → bilateral → top-hat/black-hat → Otsu
                            → OR → apertura → cierre ──────────┤
Color HSV → máscara automática ────────────────────────────────┘
                           AND → cierre → ROI
                           → relleno de contornos
                           → componentes y filtro de área
                           → imagen segmentada
```
