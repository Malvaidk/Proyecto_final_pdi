"""
evaluar.py
Procesa todas las imágenes de Imagenes/ con los parámetros por defecto y genera:
  * Resultados/<imagen>_panel.png    -> panel con las etapas principales
  * Resultados/<imagen>_mascara.png  -> máscara binaria
  * Resultados/resumen.csv           -> % de área, regiones, GLCM basura vs. fondo y,
                                        si existe Mascaras/<imagen>_mask.png, IoU, Dice,
                                        precisión, exhaustividad y F1.

Ejecutar:  python evaluar.py
"""

from __future__ import annotations

import csv
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from pdi_pipeline import Parametros, descriptores_glcm, procesar  # noqa: E402

BASE = Path(__file__).resolve().parent
DIR_IMG = BASE / "Imagenes"
DIR_MASK = BASE / "Mascaras"
DIR_RES = BASE / "Resultados"

PANEL = ["1 Original", "2 Gamma + CLAHE", "3 Bordes Canny", "4 Energia de banda media",
         "6 Mapa de rasgos fusionado", "6 Umbral de Otsu", "7 Relleno de huecos", "9 Resultado"]


def guardar_panel(nombre: str, r) -> None:
    fig, ejes = plt.subplots(2, 4, figsize=(16, 7.5))
    for ax, clave in zip(ejes.ravel(), PANEL):
        img = r.etapas[clave]
        cmap = None if img.ndim == 3 else ("inferno" if ("Energia" in clave or "Mapa" in clave)
                                           else "gray")
        ax.imshow(img, cmap=cmap)
        ax.set_title(clave, fontsize=10)
        ax.axis("off")
    fig.suptitle(f"{nombre} - área con residuos: {r.porcentaje_area:.1f} %", fontsize=13)
    fig.tight_layout()
    fig.savefig(DIR_RES / f"{Path(nombre).stem}_panel.png", dpi=90)
    plt.close(fig)


def glcm_fondo(r) -> dict:
    """GLCM de la zona sin residuos en la mitad inferior de la imagen (pavimento, banqueta,
    pasto), para compararla con la textura de la zona segmentada."""
    g = r.etapas["2 Gamma + CLAHE"]
    H, W = g.shape
    fondo = np.zeros_like(r.mascara)
    fondo[H // 2:, :] = 255
    fondo[r.mascara > 0] = 0
    # Recorte más grande sin basura: el rectángulo envolvente incluiría basura,
    # así que se toman parches de 64x64 totalmente de fondo y se promedian.
    vals = []
    for y in range(H // 2, H - 64, 64):
        for x in range(0, W - 64, 64):
            if fondo[y:y + 64, x:x + 64].min() == 255:
                parche = np.zeros_like(fondo)
                parche[y:y + 64, x:x + 64] = 255
                vals.append(descriptores_glcm(g, parche))
    if not vals:
        return {}
    return {k: float(np.mean([v[k] for v in vals])) for k in vals[0]}


def glcm_basura(r) -> dict:
    """GLCM promedio de parches de 64x64 totalmente dentro de la máscara."""
    g = r.etapas["2 Gamma + CLAHE"]
    H, W = g.shape
    vals = []
    for y in range(0, H - 64, 64):
        for x in range(0, W - 64, 64):
            if r.mascara[y:y + 64, x:x + 64].min() == 255:
                parche = np.zeros_like(r.mascara)
                parche[y:y + 64, x:x + 64] = 255
                vals.append(descriptores_glcm(g, parche))
    if not vals:
        return {}
    return {k: float(np.mean([v[k] for v in vals])) for k in vals[0]}


def main() -> None:
    DIR_RES.mkdir(exist_ok=True)
    p = Parametros()
    filas = []
    for ruta in sorted(DIR_IMG.iterdir()):
        if ruta.suffix.lower() not in (".jpg", ".jpeg", ".png", ".bmp"):
            continue
        bgr = cv2.imread(str(ruta))
        ref = None
        mpath = DIR_MASK / f"{ruta.stem}_mask.png"
        if mpath.exists():
            ref = cv2.imread(str(mpath), cv2.IMREAD_GRAYSCALE)
        r = procesar(bgr, p, ref)
        guardar_panel(ruta.name, r)
        cv2.imwrite(str(DIR_RES / f"{ruta.stem}_mascara.png"), r.mascara)
        gb, gf = glcm_basura(r), glcm_fondo(r)
        fila = {"imagen": ruta.name, "tipo": "color" if r.es_color else "gris",
                "umbral_otsu": round(r.umbral_otsu, 1),
                "area_pct": round(float(r.porcentaje_area), 2), "regiones": len(r.regiones)}
        for k in ("contraste", "energia", "homogeneidad", "entropia"):
            fila[f"{k}_basura"] = round(gb.get(k, float("nan")), 3)
            fila[f"{k}_fondo"] = round(gf.get(k, float("nan")), 3)
        if r.metricas:
            fila.update({k: round(v, 3) for k, v in r.metricas.items()})
        filas.append(fila)
        print(fila)

    campos = sorted({k for f in filas for k in f}, key=lambda k: list(filas[0]).index(k)
                    if k in filas[0] else 99)
    with open(DIR_RES / "resumen.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=campos)
        w.writeheader()
        w.writerows(filas)

    con_ref = [f for f in filas if "IoU" in f]
    if con_ref:
        iou = np.mean([f["IoU"] for f in con_ref])
        dice = np.mean([f["Dice"] for f in con_ref])
        print(f"\nPromedio en {len(con_ref)} imágenes con máscara: IoU={iou:.3f}  Dice={dice:.3f}"
              f"  -> hipótesis (IoU ≥ 0.60) {'SE CUMPLE' if iou >= 0.60 else 'NO se cumple'}")
    else:
        print("\nNo hay máscaras de referencia en Mascaras/. Anótalas desde la GUI para "
              "calcular IoU y Dice.")


if __name__ == "__main__":
    main()