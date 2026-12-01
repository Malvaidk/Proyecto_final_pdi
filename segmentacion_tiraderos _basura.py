import cv2
import numpy as np
from pathlib import Path

# 1. Cargar la imagen original en escala de grises
ruta_imagen = Path(__file__).resolve().parent / "Imagenes" / "Imagen1.jpg"
img_gris = cv2.imread(str(ruta_imagen), cv2.IMREAD_GRAYSCALE)

if img_gris is None:
    raise FileNotFoundError(
        f"No se encontró '{ruta_imagen}'. Asegúrate de que esté en la misma carpeta."
    )

alto, ancho = img_gris.shape

# Se aplica un desenfoque gaussiano leve para reducir textura fina del pavimento
suavizada = cv2.GaussianBlur(img_gris, (5, 5), 0)

# Umbralización adaptativa / binaria inversa para resaltar bolsas oscuras y relieves
_, binaria = cv2.threshold(suavizada, 105, 255, cv2.THRESH_BINARY_INV)

# Definir el Kernel Elíptico (Gatoru Gojo)
kernel_eliptico_pequeno = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
kernel_eliptico_grande = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))

erosion = cv2.erode(binaria, kernel_eliptico_pequeno, iterations=1)

dilatacion = cv2.dilate(erosion, kernel_eliptico_grande, iterations=1)
clausura = cv2.morphologyEx(
    dilatacion, cv2.MORPH_CLOSE, kernel_eliptico_grande, iterations=2
)

apertura = cv2.morphologyEx(
    clausura, cv2.MORPH_OPEN, kernel_eliptico_pequeno, iterations=2
)

# Región de interés (ROI) enfocada en las zonas de banqueta/jardinera donde está la basura
roi = np.zeros_like(apertura)
roi[int(alto * 0.38) : int(alto * 0.90), int(ancho * 0.18) : int(ancho * 0.75)] = (255)
mascara_limpia = cv2.bitwise_and(apertura, roi)

# Filtrar por área para conservar solo los cúmulos grandes del tiradero
num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mascara_limpia)
mascara_final = np.zeros_like(mascara_limpia)

for i in range(1, num_labels):
    area = stats[i, cv2.CC_STAT_AREA]
    if area > 1800:  # Descarta restos pequeños (falsos positivos)
        mascara_final[labels == i] = 255

img_color = cv2.cvtColor(img_gris, cv2.COLOR_GRAY2BGR)

# Crear capa verde neón sobre las zonas segmentadas
capa_verde = np.zeros_like(img_color)
capa_verde[mascara_final == 255] = [0, 255, 0]

# Mezclar imagen original con la máscara segmentada
fondo_segmentado = cv2.addWeighted(img_color, 0.72, capa_verde, 0.38, 0)

# Dibujar el contorno brillante alrededor del área segmentada
contornos, _ = cv2.findContours(
    mascara_final, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
)
cv2.drawContours(fondo_segmentado, contornos, -1, (0, 255, 0), 3)

resultados = [
    ("Original", img_gris),
    ("Erosion", erosion),
    ("Clausura", clausura),
    ("Mascara final", mascara_final),
    ("Segmentacion", fondo_segmentado),
]

ancho_panel = 480
alto_panel = round(alto * ancho_panel / ancho)
paneles = []

for titulo, imagen in resultados:
    if imagen.ndim == 2:
        imagen = cv2.cvtColor(imagen, cv2.COLOR_GRAY2BGR)
    panel = cv2.resize(imagen, (ancho_panel, alto_panel))
    panel = cv2.copyMakeBorder(
        panel, 30, 0, 0, 0, cv2.BORDER_CONSTANT, value=(35, 35, 35)
    )
    cv2.putText(
        panel, titulo, (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
        (255, 255, 255), 1, cv2.LINE_AA
    )
    paneles.append(panel)

fila_superior = np.hstack(paneles[:3])
relleno = np.zeros(
    (paneles[0].shape[0], ancho_panel // 2, 3), dtype=paneles[0].dtype
)
fila_inferior = np.hstack((relleno, paneles[3], paneles[4], relleno))
resultados_juntos = np.vstack((fila_superior, fila_inferior))

cv2.namedWindow("Resultados de segmentacion", cv2.WINDOW_NORMAL)
cv2.imshow("Resultados de segmentacion", resultados_juntos)
cv2.waitKey(0)
cv2.destroyAllWindows()