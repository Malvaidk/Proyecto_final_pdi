from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon


CARPETA_IMAGENES = Path(__file__).resolve().parent / "Imagenes"
EXTENSIONES_IMAGEN = {".jpg", ".jpeg", ".png", ".bmp"}
RUTAS_IMAGENES = sorted(
    ruta
    for ruta in CARPETA_IMAGENES.glob("*")
    if ruta.suffix.lower() in EXTENSIONES_IMAGEN
)
IMAGENES = [cv2.imread(str(ruta)) for ruta in RUTAS_IMAGENES]
NOMBRES_IMAGENES = [ruta.name for ruta in RUTAS_IMAGENES]
NOMBRES_PASOS = [
    "Original + ROI",
    "Escala de grises + ROI",
    "Mediana (5x5)",
    "Corrección gamma (0.8)",
    "Filtro bilateral",
    "CLAHE (clipLimit=2)",
    "Top-hat + Otsu",
    "Bottom-hat + Otsu",
    "Candidato Top/Bottom-hat",
    "Candidato gradiente",
    "Intersección antes del postproceso",
    "Relleno de huecos",
    "Componentes finales",
]


def crear_mascara_roi(forma, vertices_roi):
    alto, ancho = forma
    mascara = np.full((alto, ancho), 255, dtype=np.uint8)
    if vertices_roi is None:
        return mascara

    mascara.fill(0)
    vertices = np.round(vertices_roi).astype(np.int32)
    cv2.fillPoly(mascara, [vertices], 255)
    return mascara


def detectar_roi_automatico(imagen_bgr):
    alto_original, ancho_original = imagen_bgr.shape[:2]
    escala = min(1.0, 800 / max(alto_original, ancho_original))
    ancho = max(1, round(ancho_original * escala))
    alto = max(1, round(alto_original * escala))
    imagen = cv2.resize(imagen_bgr, (ancho, alto))
    gris = cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY)
    mediana = cv2.medianBlur(gris, 5)
    contraste = cv2.createCLAHE(
        clipLimit=2.0, tileGridSize=(8, 8)
    ).apply(mediana)
    gradiente = cv2.morphologyEx(
        contraste,
        cv2.MORPH_GRADIENT,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
    )
    gradiente = cv2.GaussianBlur(gradiente, (15, 15), 0)
    _, bordes = cv2.threshold(
        gradiente, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    densidad = np.mean(bordes > 0, axis=1).astype(np.float32)
    ventana = max(9, round(0.06 * alto))
    if ventana % 2 == 0:
        ventana += 1
    perfil = cv2.blur(densidad[:, None], (1, ventana)).ravel()
    margen = max(3, round(0.04 * alto))
    inicio = round(0.15 * alto)
    fin = min(round(0.65 * alto), alto - margen - 1)

    if fin <= inicio:
        fraccion_superior = 0.25
    else:
        filas = np.arange(inicio, fin)
        aumento = (
            perfil[np.minimum(filas + margen, alto - 1)]
            - perfil[np.maximum(filas - margen, 0)]
        )
        indice = int(np.argmax(aumento))
        if aumento[indice] < 0.05:
            fraccion_superior = 0.25
        else:
            fraccion_superior = (filas[indice] - margen) / alto
            fraccion_superior = float(
                np.clip(fraccion_superior, 0.18, 0.50)
            )
            if fraccion_superior >= 0.38:
                fraccion_superior = max(
                    0.18, fraccion_superior - 0.05
                )

    y_superior = round(fraccion_superior * alto_original)
    return np.array(
        [
            [0, y_superior],
            [ancho_original - 1, y_superior],
            [ancho_original - 1, alto_original - 1],
            [0, alto_original - 1],
        ],
        dtype=np.float32,
    )


def rellenar_y_filtrar(
    mascara, area_minima, mascara_roi=None
):
    contornos, _ = cv2.findContours(
        mascara.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    relleno = np.zeros_like(mascara)
    cv2.drawContours(
        relleno, contornos, -1, 255, thickness=cv2.FILLED
    )
    if mascara_roi is not None:
        relleno = cv2.bitwise_and(relleno, mascara_roi)

    cantidad, etiquetas, estadisticas, _ = cv2.connectedComponentsWithStats(
        relleno, connectivity=8
    )
    salida = np.zeros_like(relleno)
    if cantidad <= 1:
        return relleno, salida, [], area_minima

    umbral = area_minima
    componentes = []
    for indice in range(1, cantidad):
        x, y, ancho, alto, area = estadisticas[indice]
        if area < umbral:
            continue
        salida[etiquetas == indice] = 255
        componentes.append((x, y, ancho, alto, area))
    return relleno, salida, componentes, umbral


def crear_mascara_color(imagen_bgr, mascara_roi):
    hsv = cv2.cvtColor(imagen_bgr, cv2.COLOR_BGR2HSV)
    mascara = np.full(hsv.shape[:2], 255, dtype=np.uint8)
    dentro_roi = mascara_roi > 0
    validos = (
        dentro_roi
        & (hsv[:, :, 1] >= 80)
        & (hsv[:, :, 2] >= 25)
    )
    if not np.any(validos):
        return mascara

    histograma = np.bincount(
        hsv[:, :, 0][validos], minlength=180
    )
    radio_tono = 8
    densidad_tono = sum(
        (np.roll(histograma, desplazamiento)
         for desplazamiento in range(-radio_tono, radio_tono + 1)),
        np.zeros_like(histograma),
    )
    tono_dominante = int(np.argmax(densidad_tono))
    tonos = hsv[:, :, 0].astype(np.int16)
    distancia_tono = np.minimum(
        (tonos - tono_dominante) % 180,
        (tono_dominante - tonos) % 180,
    )
    color_dominante = (
        dentro_roi
        & (distancia_tono <= radio_tono)
        & (hsv[:, :, 1] >= 95)
        & (hsv[:, :, 2] >= 25)
    )
    proporcion = np.count_nonzero(color_dominante) / np.count_nonzero(
        dentro_roi
    )
    if 0.05 <= proporcion <= 0.30:
        mascara[color_dominante] = 0

    return mascara


def segmentar_basura(imagen_bgr, vertices_roi=None):
    alto_original, ancho_original = imagen_bgr.shape[:2]
    if vertices_roi is None:
        vertices_roi = detectar_roi_automatico(imagen_bgr)

    escala = min(1.0, 800 / max(alto_original, ancho_original))
    ancho = max(1, round(ancho_original * escala))
    alto = max(1, round(alto_original * escala))
    escala_x = ancho / ancho_original
    escala_y = alto / alto_original
    imagen = cv2.resize(imagen_bgr, (ancho, alto))

    vertices_reducidos = None
    if vertices_roi is not None:
        vertices_reducidos = np.asarray(vertices_roi, dtype=np.float32) * (
            escala_x,
            escala_y,
        )
    mascara_roi = crear_mascara_roi((alto, ancho), vertices_reducidos)

    gris = cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY)
    gris_roi = cv2.bitwise_and(gris, gris, mask=mascara_roi)

    mediana = cv2.medianBlur(gris_roi, 5)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    contraste = clahe.apply(mediana)
    kernel_gradiente = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (3, 3)
    )
    gradiente = cv2.morphologyEx(
        contraste, cv2.MORPH_GRADIENT, kernel_gradiente
    )
    gradiente_suavizado = cv2.GaussianBlur(gradiente, (15, 15), 0)
    _, gradiente_binario = cv2.threshold(
        gradiente_suavizado,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU,
    )
    gradiente_binario = cv2.morphologyEx(
        gradiente_binario,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)),
    )
    gradiente_binario = cv2.morphologyEx(
        gradiente_binario,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)),
    )
    gradiente_binario = cv2.bitwise_and(gradiente_binario, mascara_roi)

    gamma = np.uint8(255 * (gris_roi.astype(np.float32) / 255) ** 0.8)
    bilateral = cv2.bilateralFilter(
        gamma, d=9, sigmaColor=75, sigmaSpace=75
    )
    kernel_ext = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (35, 35))
    tophat = cv2.morphologyEx(bilateral, cv2.MORPH_TOPHAT, kernel_ext)
    bottomhat = cv2.morphologyEx(bilateral, cv2.MORPH_BLACKHAT, kernel_ext)
    _, tophat_binario = cv2.threshold(
        tophat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    _, bottomhat_binario = cv2.threshold(
        bottomhat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    candidato_tophat = cv2.bitwise_or(tophat_binario, bottomhat_binario)
    candidato_tophat = cv2.bitwise_and(candidato_tophat, mascara_roi)
    candidato_tophat = cv2.morphologyEx(
        candidato_tophat, cv2.MORPH_OPEN, np.ones((5, 5), dtype=np.uint8)
    )
    candidato_tophat = cv2.morphologyEx(
        candidato_tophat, cv2.MORPH_CLOSE, np.ones((21, 21), dtype=np.uint8)
    )
    candidato_tophat = cv2.bitwise_and(candidato_tophat, mascara_roi)

    mascara_color = crear_mascara_color(imagen, mascara_roi)
    candidato_gradiente = cv2.bitwise_and(
        gradiente_binario, mascara_color
    )
    combinada = cv2.bitwise_and(candidato_tophat, candidato_gradiente)
    combinada = cv2.morphologyEx(
        combinada,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)),
    )
    combinada = cv2.bitwise_and(combinada, mascara_roi)

    area_minima = round(1500 * escala_x * escala_y)
    mascara_rellena, mascara_final, componentes, umbral_area = (
        rellenar_y_filtrar(
            combinada, area_minima, mascara_roi
        )
    )
    area_roi = cv2.countNonZero(mascara_roi)
    cobertura = 100 * cv2.countNonZero(mascara_final) / area_roi
    mascara_original = cv2.resize(
        mascara_final,
        (ancho_original, alto_original),
        interpolation=cv2.INTER_NEAREST,
    )
    imagen_segmentada = cv2.bitwise_and(
        imagen_bgr, imagen_bgr, mask=mascara_original
    )

    return {
        "Original + ROI": cv2.cvtColor(imagen_bgr, cv2.COLOR_BGR2RGB),
        "Escala de grises + ROI": gris_roi,
        "Mediana (5x5)": mediana,
        "Corrección gamma (0.8)": gamma,
        "Filtro bilateral": bilateral,
        "CLAHE (clipLimit=2)": contraste,
        "Top-hat + Otsu": tophat_binario,
        "Bottom-hat + Otsu": bottomhat_binario,
        "Candidato Top/Bottom-hat": candidato_tophat,
        "Candidato gradiente": candidato_gradiente,
        "Intersección antes del postproceso": combinada,
        "Relleno de huecos": mascara_rellena,
        "Componentes finales": mascara_final,
        "Componentes": componentes,
        "Regiones": len(componentes),
        "Cobertura": cobertura,
        "Área mínima": area_minima,
        "Umbral de área": umbral_area,
        "Resultado": cv2.cvtColor(imagen_segmentada, cv2.COLOR_BGR2RGB),
    }


def mostrar_secuencia(indice):
    imagen = IMAGENES[indice]
    nombre = NOMBRES_IMAGENES[indice]
    vertices_roi = detectar_roi_automatico(imagen)
    resultados = segmentar_basura(imagen, vertices_roi)

    fig_pasos, ejes_pasos = plt.subplots(
        4, 4, num="2. Secuencia de operaciones", figsize=(18, 13)
    )
    fig_pasos.subplots_adjust(wspace=0.12, hspace=0.32, top=0.9)
    fig_pasos.suptitle(
        f"{nombre} — secuencia de operaciones con ROI automático"
    )
    for eje, titulo in zip(ejes_pasos.flat, NOMBRES_PASOS):
        eje.set_title(titulo, fontsize=9)
        eje.set_axis_off()
        eje.imshow(
            resultados[titulo],
            cmap="gray" if resultados[titulo].ndim == 2 else None,
            vmin=0 if resultados[titulo].ndim == 2 else None,
            vmax=255 if resultados[titulo].ndim == 2 else None,
        )
    for eje in ejes_pasos.flat[len(NOMBRES_PASOS):]:
        eje.set_axis_off()

    imagen_original_roi = ejes_pasos.flat[0]
    imagen_original_roi.add_patch(
        Polygon(
            vertices_roi,
            closed=True,
            fill=False,
            edgecolor="yellow",
            linewidth=2,
        )
    )
    fig_pasos.suptitle(
        f"{nombre} — ROI automático; {resultados['Regiones']} regiones, "
        f"{resultados['Cobertura']:.1f}% del ROI. "
        "Cierra esta ventana para ver el resultado."
    )
    plt.show(block=True)

    imagen_rgb = cv2.cvtColor(imagen, cv2.COLOR_BGR2RGB)
    fig_resultado, ejes_resultado = plt.subplots(
        1, 2, num="3. Original y segmentada", figsize=(14, 6)
    )
    fig_resultado.subplots_adjust(wspace=0.08, top=0.86)
    fig_resultado.suptitle(nombre)
    ejes_resultado[0].imshow(imagen_rgb)
    ejes_resultado[0].set_title("Original")
    ejes_resultado[0].set_axis_off()
    ejes_resultado[1].imshow(resultados["Resultado"])
    ejes_resultado[1].set_title(
        f"Segmentada — {resultados['Regiones']} regiones; "
        f"{resultados['Cobertura']:.1f}% del ROI"
    )
    ejes_resultado[1].set_axis_off()
    plt.show(block=True)


def main():
    columnas = 4
    filas = (len(IMAGENES) + columnas - 1) // columnas
    fig_galeria, ejes_galeria = plt.subplots(
        filas,
        columnas,
        num="1. Selecciona una imagen",
        figsize=(14, 8),
        squeeze=False,
    )
    fig_galeria.suptitle("Haz clic en la imagen que quieras segmentar")
    fig_galeria.subplots_adjust(hspace=0.25, wspace=0.12, top=0.9)
    eje_a_indice = {}
    for indice, (eje, imagen, nombre) in enumerate(
        zip(ejes_galeria.flat, IMAGENES, NOMBRES_IMAGENES)
    ):
        eje.imshow(cv2.cvtColor(imagen, cv2.COLOR_BGR2RGB))
        eje.set_title(nombre)
        eje.set_axis_off()
        eje_a_indice[eje] = indice
    for eje in ejes_galeria.flat[len(IMAGENES):]:
        eje.set_axis_off()

    seleccion = {"indice": None}

    def seleccionar_imagen(evento):
        if evento.inaxes in eje_a_indice:
            seleccion["indice"] = eje_a_indice[evento.inaxes]
            plt.close(fig_galeria)

    fig_galeria.canvas.mpl_connect("button_press_event", seleccionar_imagen)
    plt.show(block=True)

    if seleccion["indice"] is not None:
        mostrar_secuencia(seleccion["indice"])


if __name__ == "__main__":
    main()
