"""
pdi_pipeline.py
Detección de tiraderos clandestinos de residuos sólidos mediante PDI clásico.
Equipo 3 - 4BM2 - Procesamiento Digital de Imágenes (ESCOM-IPN)

Cadena de procesamiento (cada etapa corresponde a un tema/práctica del curso):

  Etapa 1  Adquisición y normalización          -> redimensionado, escala de grises
  Etapa 2  Operaciones punto a punto            -> histograma, CLAHE, corrección gamma
  Etapa 3  Análisis espacial                    -> filtro de mediana / bilateral, Sobel, Canny,
                                                   densidad de bordes, desviación estándar local,
                                                   coherencia de orientación (tensor de estructura)
  Etapa 4  Análisis frecuencial                 -> FFT 2D, filtro gaussiano pasa-banda,
                                                   energía local de la banda media
  Etapa 5  Color (si la imagen es a color)      -> HSV (variación de matiz, objetos claros) e
                                                   índice de vegetación ExG para descartar pasto
  Etapa 6  Fusión de rasgos + umbralización     -> mapa de "probabilidad de basura" + Otsu
  Etapa 7  Análisis morfológico                 -> apertura, cierre, relleno de huecos
  Etapa 8  Componentes conexas y descriptores   -> área, circularidad, solidez, aspecto,
                                                   posición y textura GLCM por región
  Etapa 9  Resultados y métricas                -> máscara, contorno, % de ocupación,
                                                   IoU / Dice contra máscara de referencia

Todas las funciones devuelven arreglos de NumPy para poder mostrarse en la GUI.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict

import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops


# --------------------------------------------------------------------------------------
# Parámetros
# --------------------------------------------------------------------------------------
@dataclass
class Parametros:
    ancho_trabajo: int = 800          # ancho al que se normalizan todas las imágenes
    clahe_clip: float = 2.0           # límite de contraste de CLAHE
    clahe_grid: int = 8               # tamaño de la rejilla de CLAHE
    gamma: float = 1.0                # corrección gamma (1.0 = sin cambio)
    filtro_ruido: str = "mediana"     # "mediana", "bilateral", "gaussiano" o "ninguno"
    k_ruido: int = 5                  # tamaño del kernel del filtro de ruido
    canny_bajo: int = 60              # umbral bajo de Canny (histéresis)
    canny_alto: int = 150             # umbral alto de Canny (histéresis)
    ventana_textura: int = 21         # ventana para densidad de bordes / std local / energía
    d_bajo: float = 6.0               # pasa-banda: frecuencia de corte inferior (quita iluminación)
    d_alto: float = 40.0              # pasa-banda: frecuencia de corte superior (quita grano fino)
    sigma_coherencia: float = 6.0     # suavizado del tensor de estructura
    peso_bordes: float = 0.30         # pesos de la fusión de rasgos de textura
    peso_frecuencia: float = 0.45
    peso_std: float = 0.25
    peso_color: float = 0.40          # peso del rasgo de color (solo imágenes a color)
    usar_color: bool = True           # usar rasgo de color cuando la imagen sea a color
    usar_prior_suelo: bool = True     # dar más peso a la parte baja de la foto (vista de calle)
    suelo_inicio: float = 0.30        # fracción de altura donde empieza a contar el suelo
    ajuste_otsu: float = 1.10         # multiplica el umbral de Otsu (>1 más estricto)
    k_apertura: int = 9               # elemento estructurante (elipse) para la apertura
    k_cierre: int = 21                # elemento estructurante (elipse) para el cierre
    area_min_pct: float = 1.0         # área mínima de una región, % de la imagen
    aspecto_max: float = 8.0          # descarta franjas muy alargadas (postes, bordes)
    solidez_min: float = 0.0          # filtro opcional de solidez

    def a_dict(self) -> dict:
        return asdict(self)


@dataclass
class Resultado:
    etapas: dict = field(default_factory=dict)     # nombre -> imagen (uint8)
    regiones: list = field(default_factory=list)   # descriptores por región aceptada
    descartadas: list = field(default_factory=list)
    porcentaje_area: float = 0.0
    umbral_otsu: float = 0.0
    es_color: bool = False
    mascara: np.ndarray | None = None
    superpuesta: np.ndarray | None = None
    histograma_antes: np.ndarray | None = None
    histograma_despues: np.ndarray | None = None
    metricas: dict | None = None


# --------------------------------------------------------------------------------------
# Utilidades
# --------------------------------------------------------------------------------------
def a_uint8(x: np.ndarray) -> np.ndarray:
    """Normaliza cualquier arreglo al rango 0-255 (para visualizar)."""
    x = x.astype(np.float32)
    mn, mx = float(x.min()), float(x.max())
    if mx - mn < 1e-9:
        return np.zeros(x.shape, np.uint8)
    return ((x - mn) / (mx - mn) * 255).astype(np.uint8)


def normalizar01(x: np.ndarray) -> np.ndarray:
    """Normalización robusta a [0,1] con percentiles 1 y 99 (evita que un píxel extremo domine)."""
    x = x.astype(np.float32)
    lo, hi = np.percentile(x, 1), np.percentile(x, 99)
    if hi - lo < 1e-9:
        return np.zeros_like(x)
    return np.clip((x - lo) / (hi - lo), 0, 1)


def kernel_impar(k: int) -> int:
    k = max(1, int(k))
    return k if k % 2 == 1 else k + 1


def es_imagen_a_color(bgr: np.ndarray, umbral: float = 6.0) -> bool:
    """Una foto en blanco y negro guardada como RGB tiene B≈G≈R. Se mide la diferencia media."""
    b, g, r = [c.astype(np.int16) for c in cv2.split(bgr)]
    dif = (np.abs(b - g) + np.abs(g - r) + np.abs(b - r)).mean() / 3
    return dif > umbral


# --------------------------------------------------------------------------------------
# Etapa 1 - Adquisición / normalización
# --------------------------------------------------------------------------------------
def normalizar_tamano(bgr: np.ndarray, ancho: int) -> np.ndarray:
    h, w = bgr.shape[:2]
    alto = round(h * ancho / w)
    interp = cv2.INTER_AREA if w > ancho else cv2.INTER_CUBIC
    return cv2.resize(bgr, (ancho, alto), interpolation=interp)


# --------------------------------------------------------------------------------------
# Etapa 2 - Operaciones punto a punto
# --------------------------------------------------------------------------------------
def histograma(gris: np.ndarray) -> np.ndarray:
    """p(r_k) = n_k / MN"""
    h = cv2.calcHist([gris], [0], None, [256], [0, 256]).ravel()
    return h / h.sum()


def correccion_gamma(gris: np.ndarray, gamma: float) -> np.ndarray:
    """s = 255 * (r/255)^gamma  (transformación de potencia, punto a punto con LUT)."""
    if abs(gamma - 1.0) < 1e-3:
        return gris
    lut = np.array([((i / 255.0) ** gamma) * 255 for i in range(256)], np.uint8)
    return cv2.LUT(gris, lut)


def aplicar_clahe(gris: np.ndarray, clip: float, grid: int) -> np.ndarray:
    clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(grid, grid))
    return clahe.apply(gris)


# --------------------------------------------------------------------------------------
# Etapa 3 - Análisis espacial
# --------------------------------------------------------------------------------------
def filtrar_ruido(gris: np.ndarray, tipo: str, k: int) -> np.ndarray:
    k = kernel_impar(k)
    if tipo == "mediana":
        return cv2.medianBlur(gris, k)
    if tipo == "bilateral":
        return cv2.bilateralFilter(gris, k, 50, 50)
    if tipo == "gaussiano":
        return cv2.GaussianBlur(gris, (k, k), 0)
    return gris


def magnitud_sobel(gris: np.ndarray) -> np.ndarray:
    gx = cv2.Sobel(gris, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gris, cv2.CV_32F, 0, 1, ksize=3)
    return cv2.magnitude(gx, gy)


def densidad_bordes(bordes: np.ndarray, ventana: int) -> np.ndarray:
    """Fracción de píxeles de borde en una ventana (filtro de caja = media local)."""
    v = kernel_impar(ventana)
    return cv2.boxFilter((bordes > 0).astype(np.float32), -1, (v, v))


def desviacion_local(gris: np.ndarray, ventana: int) -> np.ndarray:
    """std local = sqrt(E[x²] - E[x]²), calculada con dos filtros de caja."""
    v = kernel_impar(ventana)
    f = gris.astype(np.float32)
    m = cv2.boxFilter(f, -1, (v, v))
    m2 = cv2.boxFilter(f * f, -1, (v, v))
    return np.sqrt(np.maximum(m2 - m * m, 0))


def coherencia_orientacion(gris: np.ndarray, sigma: float) -> np.ndarray:
    """Tensor de estructura J = G_sigma * [gx², gx·gy; gx·gy, gy²].
    Coherencia = (λ1-λ2)/(λ1+λ2) ∈ [0,1]:
      ≈1 -> bordes alineados en una sola dirección (edificios, postes, autos, guarniciones)
      ≈0 -> bordes en todas direcciones (montón de basura)"""
    f = gris.astype(np.float32)
    gx = cv2.Sobel(f, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(f, cv2.CV_32F, 0, 1, ksize=3)
    jxx = cv2.GaussianBlur(gx * gx, (0, 0), sigma)
    jyy = cv2.GaussianBlur(gy * gy, (0, 0), sigma)
    jxy = cv2.GaussianBlur(gx * gy, (0, 0), sigma)
    return np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2) / (jxx + jyy + 1e-6)


# --------------------------------------------------------------------------------------
# Etapa 4 - Análisis frecuencial
# --------------------------------------------------------------------------------------
def espectro_fourier(gris: np.ndarray) -> np.ndarray:
    """Espectro de magnitud centrado, en escala logarítmica: log(1+|F(u,v)|)."""
    F = np.fft.fftshift(np.fft.fft2(gris.astype(np.float32)))
    return np.log1p(np.abs(F))


def distancia_frecuencia(forma: tuple) -> np.ndarray:
    """D²(u,v): distancia al centro del espectro centrado."""
    M, N = forma
    u = np.arange(M) - M / 2
    v = np.arange(N) - N / 2
    V, U = np.meshgrid(v, u)
    return U ** 2 + V ** 2


def filtro_gaussiano_pasa_bajas(forma: tuple, d0: float) -> np.ndarray:
    """H_PB(u,v) = exp(-D²(u,v) / 2·D0²)"""
    return np.exp(-distancia_frecuencia(forma) / (2 * d0 ** 2))


def filtro_gaussiano_pasa_altas(forma: tuple, d0: float) -> np.ndarray:
    """H_PA(u,v) = 1 - H_PB(u,v)"""
    return 1 - filtro_gaussiano_pasa_bajas(forma, d0)


def filtro_gaussiano_pasa_banda(forma: tuple, d_bajo: float, d_alto: float) -> np.ndarray:
    """H_PBanda = H_PB(D_alto) - H_PB(D_bajo): deja pasar solo la banda media de frecuencias.
    - Por debajo de D_bajo: cambios lentos de iluminación, cielo, muros lisos.
    - Por encima de D_alto: grano fino (grava, pasto, ruido de compresión JPEG).
    - En medio: objetos de tamaño intermedio (bolsas, envases, cartón)."""
    return filtro_gaussiano_pasa_bajas(forma, d_alto) - filtro_gaussiano_pasa_bajas(forma, d_bajo)


def filtrar_en_frecuencia(gris: np.ndarray, H: np.ndarray) -> np.ndarray:
    """g(x,y) = IFFT{ H(u,v) · F(u,v) }"""
    F = np.fft.fftshift(np.fft.fft2(gris.astype(np.float32)))
    return np.real(np.fft.ifft2(np.fft.ifftshift(F * H)))


def energia_local(g: np.ndarray, ventana: int) -> np.ndarray:
    """Energía local (RMS) de la imagen filtrada: sqrt(media local de g²)."""
    v = kernel_impar(ventana)
    return np.sqrt(np.maximum(cv2.boxFilter(g * g, -1, (v, v)), 0))


# --------------------------------------------------------------------------------------
# Etapa 5 - Color
# --------------------------------------------------------------------------------------
def indice_vegetacion(bgr: np.ndarray) -> np.ndarray:
    """Exceso de verde ExG = 2g - r - b con cromaticidades normalizadas (r+g+b=1).
    Valores altos = vegetación verde (pasto, árboles), que tiene textura parecida a la basura."""
    b, g, r = [c.astype(np.float32) for c in cv2.split(cv2.GaussianBlur(bgr, (0, 0), 3))]
    s = b + g + r + 1e-6
    return 2 * g / s - r / s - b / s


def rasgo_color(bgr: np.ndarray, ventana: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Devuelve (rasgo de color, máscara de vegetación, saturación).
    - Variación local del matiz (HSV): un tiradero mezcla muchos colores en poco espacio.
    - Objetos claros y poco saturados (plástico blanco, unicel, bolsas): V alto y S bajo.
    - Vegetación (ExG alto): se usa después para penalizar el mapa de rasgos."""
    v = kernel_impar(ventana)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    var_h = normalizar01(desviacion_local(hsv[:, :, 0], v))
    claros = ((hsv[:, :, 2] > 200) & (hsv[:, :, 1] < 60)).astype(np.float32)
    claros = normalizar01(cv2.boxFilter(claros, -1, (v, v)))
    veg = np.clip((indice_vegetacion(bgr) - 0.05) / 0.15, 0, 1)
    veg = cv2.boxFilter(veg, -1, (v, v))
    return 0.5 * var_h + 0.5 * claros, veg, hsv[:, :, 1]


# --------------------------------------------------------------------------------------
# Etapa 8 - Descriptores
# --------------------------------------------------------------------------------------
def descriptores_glcm(gris: np.ndarray, mascara: np.ndarray) -> dict:
    """GLCM (Haralick) dentro del rectángulo envolvente de la región, cuantizado a 32 niveles,
    distancia 1 y 4 direcciones (0°, 45°, 90°, 135°) promediadas."""
    ys, xs = np.where(mascara > 0)
    if len(ys) == 0:
        return {}
    recorte = gris[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    q = (recorte // 8).astype(np.uint8)  # 256 -> 32 niveles
    P = graycomatrix(q, [1], [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4], levels=32,
                     symmetric=True, normed=True)
    p = P.mean(axis=(2, 3))
    entropia = float(-(p[p > 0] * np.log2(p[p > 0])).sum())
    return {
        "contraste": float(graycoprops(P, "contrast").mean()),
        "energia": float(graycoprops(P, "energy").mean()),
        "homogeneidad": float(graycoprops(P, "homogeneity").mean()),
        "correlacion": float(graycoprops(P, "correlation").mean()),
        "entropia": entropia,
    }


def descriptores_forma(mascara_region: np.ndarray) -> dict:
    contornos, _ = cv2.findContours(mascara_region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(contornos, key=cv2.contourArea)
    area = float(cv2.contourArea(c))
    perimetro = float(cv2.arcLength(c, True))
    casco = cv2.convexHull(c)
    area_casco = float(cv2.contourArea(casco)) or 1.0
    x, y, w, h = cv2.boundingRect(c)
    circularidad = 4 * np.pi * area / (perimetro ** 2) if perimetro > 0 else 0
    return {
        "perimetro": perimetro,
        "circularidad": float(circularidad),
        "solidez": area / area_casco,
        "aspecto": max(w, h) / max(1, min(w, h)),
        "bbox": (x, y, w, h),
    }


# --------------------------------------------------------------------------------------
# Etapa 9 - Métricas
# --------------------------------------------------------------------------------------
def metricas_segmentacion(pred: np.ndarray, ref: np.ndarray) -> dict:
    """IoU = |A∩B|/|A∪B|,  Dice = 2|A∩B|/(|A|+|B|),  más precisión/exhaustividad/F1 por píxel."""
    a = pred > 0
    b = ref > 0
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    vp = inter
    fp = np.logical_and(a, ~b).sum()
    fn = np.logical_and(~a, b).sum()
    iou = inter / union if union else 1.0
    dice = 2 * inter / (a.sum() + b.sum()) if (a.sum() + b.sum()) else 1.0
    prec = vp / (vp + fp) if (vp + fp) else 0.0
    rec = vp / (vp + fn) if (vp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {"IoU": float(iou), "Dice": float(dice), "Precision": float(prec),
            "Exhaustividad": float(rec), "F1": float(f1)}


# --------------------------------------------------------------------------------------
# Cadena completa
# --------------------------------------------------------------------------------------
def procesar(bgr_original: np.ndarray, p: Parametros | None = None,
             mascara_ref: np.ndarray | None = None) -> Resultado:
    p = p or Parametros()
    r = Resultado()
    E = r.etapas

    # ---- Etapa 1: adquisición / normalización
    bgr = normalizar_tamano(bgr_original, p.ancho_trabajo)
    H, W = bgr.shape[:2]
    r.es_color = es_imagen_a_color(bgr)
    gris = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    E["1 Original"] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    E["1 Escala de grises"] = gris

    # ---- Etapa 2: punto a punto
    r.histograma_antes = histograma(gris)
    g = correccion_gamma(gris, p.gamma)
    g = aplicar_clahe(g, p.clahe_clip, p.clahe_grid)
    r.histograma_despues = histograma(g)
    E["2 Gamma + CLAHE"] = g

    # ---- Etapa 3: análisis espacial
    g_f = filtrar_ruido(g, p.filtro_ruido, p.k_ruido)
    E[f"3 Filtro {p.filtro_ruido}"] = g_f
    E["3 Magnitud Sobel"] = a_uint8(magnitud_sobel(g_f))
    bordes = cv2.Canny(g_f, p.canny_bajo, p.canny_alto)
    E["3 Bordes Canny"] = bordes
    dens = densidad_bordes(bordes, p.ventana_textura)
    E["3 Densidad de bordes"] = a_uint8(dens)
    std = desviacion_local(g_f, p.ventana_textura)
    E["3 Desv. estandar local"] = a_uint8(std)
    coh = cv2.blur(coherencia_orientacion(g_f, p.sigma_coherencia),
                   (kernel_impar(p.ventana_textura),) * 2)
    E["3 Coherencia de orientacion"] = a_uint8(coh)

    # ---- Etapa 4: análisis frecuencial
    E["4 Espectro de Fourier"] = a_uint8(espectro_fourier(g_f))
    Hf = filtro_gaussiano_pasa_banda(g_f.shape, p.d_bajo, p.d_alto)
    E["4 Filtro pasa-banda H(u,v)"] = a_uint8(Hf)
    g_pb = filtrar_en_frecuencia(g_f, Hf)
    E["4 Imagen pasa-banda"] = a_uint8(g_pb)
    ener = energia_local(g_pb, p.ventana_textura)
    E["4 Energia de banda media"] = a_uint8(ener)

    # ---- Etapa 6a: rasgo de textura = (bordes + frecuencia + std) · (1 - coherencia)
    pesos = [p.peso_bordes, p.peso_frecuencia, p.peso_std]
    rasgos = [normalizar01(dens), normalizar01(ener), normalizar01(std)]
    textura = sum(w * f for w, f in zip(pesos, rasgos)) / max(sum(pesos), 1e-9)
    textura = textura * (1 - coh)
    E["6 Rasgo de textura"] = a_uint8(textura)
    mapa = textura

    # ---- Etapa 5: color
    usa_color = p.usar_color and r.es_color
    if usa_color:
        mapa_color, veg, sat = rasgo_color(bgr, p.ventana_textura)
        E["5 Saturacion HSV"] = sat
        E["5 Vegetacion ExG"] = a_uint8(veg)
        E["5 Rasgo de color"] = a_uint8(mapa_color)
        mapa = ((1 - p.peso_color) * textura + p.peso_color * mapa_color) * (1 - 0.8 * veg)

    # ---- Etapa 6b: prior de suelo + fusión + Otsu
    if p.usar_prior_suelo:
        y = np.linspace(0, 1, H, dtype=np.float32)[:, None]
        prior = np.clip((y - p.suelo_inicio) / 0.25, 0, 1)
        mapa = mapa * prior
    mapa8 = a_uint8(mapa)
    E["6 Mapa de rasgos fusionado"] = mapa8
    t, _ = cv2.threshold(mapa8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    t = min(254, t * p.ajuste_otsu)
    r.umbral_otsu = float(t)
    _, binaria = cv2.threshold(mapa8, t, 255, cv2.THRESH_BINARY)
    E["6 Umbral de Otsu"] = binaria

    # ---- Etapa 7: morfología
    ka = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_impar(p.k_apertura),) * 2)
    kc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_impar(p.k_cierre),) * 2)
    apertura = cv2.morphologyEx(binaria, cv2.MORPH_OPEN, ka)
    E["7 Apertura"] = apertura
    cierre = cv2.morphologyEx(apertura, cv2.MORPH_CLOSE, kc)
    E["7 Cierre"] = cierre
    relleno = rellenar_huecos(cierre)
    E["7 Relleno de huecos"] = relleno

    # ---- Etapa 8: componentes conexas y descriptores
    n, etiquetas, stats, centroides = cv2.connectedComponentsWithStats(relleno, connectivity=8)
    etiquetada = np.zeros((H, W, 3), np.uint8)
    rng = np.random.default_rng(3)
    mascara = np.zeros((H, W), np.uint8)
    area_min = p.area_min_pct / 100 * H * W
    for i in range(1, n):
        reg = (etiquetas == i).astype(np.uint8) * 255
        etiquetada[etiquetas == i] = rng.integers(60, 255, 3)
        area = int(stats[i, cv2.CC_STAT_AREA])
        cy = float(centroides[i][1]) / H
        info = {"id": i, "area": area, "area_pct": 100 * area / (H * W), "centro_y": cy}
        motivo = None
        if area < area_min:
            motivo = "area pequena"
        else:
            info.update(descriptores_forma(reg))
            if info["aspecto"] > p.aspecto_max:
                motivo = "muy alargada"
            elif info["solidez"] < p.solidez_min:
                motivo = "solidez baja"
        if motivo:
            info["motivo"] = motivo
            r.descartadas.append(info)
            continue
        info.update(descriptores_glcm(g, reg))
        r.regiones.append(info)
        mascara[etiquetas == i] = 255
    E["8 Componentes conexas"] = etiquetada
    E["8 Mascara final"] = mascara

    # ---- Etapa 9: resultados
    r.mascara = mascara
    r.porcentaje_area = 100 * (mascara > 0).sum() / (H * W)
    r.superpuesta = superponer(bgr, mascara, r.regiones)
    E["9 Resultado"] = cv2.cvtColor(r.superpuesta, cv2.COLOR_BGR2RGB)

    if mascara_ref is not None:
        ref = cv2.resize(mascara_ref, (W, H), interpolation=cv2.INTER_NEAREST)
        r.metricas = metricas_segmentacion(mascara, ref)
    return r


def rellenar_huecos(binaria: np.ndarray) -> np.ndarray:
    """Relleno de huecos por reconstrucción: inundar el fondo desde el borde y complementar."""
    # Se agrega un marco de 1 px de fondo para que la inundación alcance todo el borde
    inund = cv2.copyMakeBorder(binaria, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    m = np.zeros((inund.shape[0] + 2, inund.shape[1] + 2), np.uint8)
    cv2.floodFill(inund, m, (0, 0), 255)
    huecos = cv2.bitwise_not(inund)[1:-1, 1:-1]
    return cv2.bitwise_or(binaria, huecos)


def superponer(bgr: np.ndarray, mascara: np.ndarray, regiones: list) -> np.ndarray:
    capa = bgr.copy()
    capa[mascara > 0] = (0, 255, 0)
    out = cv2.addWeighted(bgr, 0.65, capa, 0.35, 0)
    contornos, _ = cv2.findContours(mascara, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, contornos, -1, (0, 255, 0), 2)
    for reg in regiones:
        x, y, w, h = reg["bbox"]
        cv2.rectangle(out, (x, y), (x + w, y + h), (0, 0, 255), 2)
        cv2.putText(out, f"{reg['area_pct']:.1f}%", (x + 4, y + 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2, cv2.LINE_AA)
    return out