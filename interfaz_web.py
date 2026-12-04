"""
interfaz_web.py
Interfaz web del detector de tiraderos (tema claro).

* Flujo guiado: barra de 7 etapas; cada etapa muestra qué hace, su fórmula, sus
  parámetros y sus imágenes, con botones Anterior / Siguiente.
* Lista lateral con todas las imágenes y el % de área detectado en cada una.
* Comparador antes/después en la etapa Resultado e inspector con las métricas.

* Usa NiceGUI (Quasar = componentes Material Design) y corre en el navegador.
* NO modifica la lógica: sigue llamando a pipeline.procesar() con los mismos parámetros,
  las mismas etapas por pestaña, las mismas métricas y las mismas rutas
  (Imagenes/, Mascaras/, Resultados/).

Ejecutar:   python interfaz_web.py      (abre http://localhost:8080)
"""

from __future__ import annotations

import base64
import csv
import io
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import numpy as np  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from nicegui import run, ui  # noqa: E402

from pipeline import Parametros, a_uint8, procesar  # noqa: E402

BASE = Path(__file__).resolve().parent
DIR_IMAGENES = BASE / "Imagenes"
DIR_MASCARAS = BASE / "Mascaras"
DIR_RESULTADOS = BASE / "Resultados"
EXTENSIONES = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")

VERDE = "#0B6B45"
OSCURO = "#2B2B2B"
HIST = "__HIST__"

# Qué etapas se muestran en cada pestaña (idéntico a la interfaz original)
PESTANAS = {
    "Punto a Punto": ["1 Original", "1 Escala de grises", "2 Gamma + CLAHE", HIST],
    "Espacial": ["3 Filtro", "3 Magnitud Sobel", "3 Bordes Canny", "3 Densidad de bordes",
                 "3 Desv. estandar local", "3 Coherencia de orientacion"],
    "Frecuencia": ["4 Espectro de Fourier", "4 Filtro pasa-banda H(u,v)",
                   "4 Imagen pasa-banda", "4 Energia de banda media"],
    "Color": ["1 Original", "5 Saturacion HSV", "5 Vegetacion ExG", "5 Rasgo de color"],
    "Segmentación": ["6 Rasgo de textura", "6 Mapa de rasgos fusionado", "6 Umbral de Otsu"],
    "Morfología": ["6 Umbral de Otsu", "7 Apertura", "7 Cierre", "7 Relleno de huecos",
                   "8 Componentes conexas", "8 Mascara final"],
    "Resultado": ["9 Resultado"],
}

# Controles del panel "Ajustes" agrupados por etapa:
# (tipo, parámetro, etiqueta, mínimo, máximo, paso)   |   select: (tipo, parámetro, etiqueta, opciones)
SECCIONES = {
    "Punto a Punto": [
        ("slider", "gamma", "Gamma", 0.3, 2.5, 0.05),
        ("slider", "clahe_clip", "CLAHE · Límite de contraste", 0.5, 6, 0.1),
        ("slider", "clahe_grid", "CLAHE · Rejilla", 2, 16, 1),
    ],
    "Espacial": [
        ("select", "filtro_ruido", "Filtro de ruido", ["mediana", "bilateral", "gaussiano", "ninguno"]),
        ("slider", "k_ruido", "Tamaño del kernel de ruido", 3, 15, 2),
        ("slider", "canny_bajo", "Canny · Umbral bajo", 10, 200, 5),
        ("slider", "canny_alto", "Canny · Umbral alto", 50, 300, 5),
        ("slider", "ventana_textura", "Ventana de textura (px)", 9, 61, 2),
    ],
    "Frecuencia": [
        ("slider", "d_bajo", "D bajo (corta iluminación)", 1, 30, 1),
        ("slider", "d_alto", "D alto (corta grano fino)", 15, 150, 1),
    ],
    "Color": [
        ("switch", "usar_color", "Usar color (si la foto lo tiene)"),
        ("slider", "peso_color", "Peso del color", 0, 0.8, 0.05),
    ],
    "Segmentación": [
        ("switch", "usar_prior_suelo", "Dar más peso a la zona del suelo"),
        ("slider", "suelo_inicio", "Inicio del suelo (fracción de altura)", 0, 0.7, 0.05),
        ("slider", "ajuste_otsu", "Ajuste del umbral de Otsu", 0.6, 1.6, 0.05),
    ],
    "Morfología": [
        ("slider", "k_apertura", "Apertura · Tamaño de elipse", 1, 31, 2),
        ("slider", "k_cierre", "Cierre · Tamaño de elipse", 1, 61, 2),
        ("slider", "area_min_pct", "Área mínima por región (%)", 0, 10, 0.1),
        ("slider", "aspecto_max", "Relación de aspecto máxima", 2, 20, 0.5),
    ],
}

NIVELES = {
    "SIN TIRADERO": ("Sin tiradero", "sin"),
    "BAJO": ("Bajo", "bajo"),
    "MEDIO": ("Medio", "medio"),
    "ALTO": ("Alto", "alto"),
}


def buscar_mascara(nombre: str) -> Path:
    return DIR_MASCARAS / f"{Path(nombre).stem}_mask.png"


def nivel_de(pct: float) -> str:
    return ("SIN TIRADERO" if pct < 2 else "BAJO" if pct < 10 else
            "MEDIO" if pct < 25 else "ALTO")


def imagenes_repo() -> list[str]:
    if not DIR_IMAGENES.exists():
        return []
    return sorted(p.name for p in DIR_IMAGENES.iterdir() if p.suffix.lower() in EXTENSIONES)


# ======================================================================================
# Utilidades de imagen (solo presentación)
# ======================================================================================
def bgr_a_uri(vista: np.ndarray) -> str:
    """Codifica una imagen BGR/gris como data-URI (PNG si es binaria, JPEG si no)."""
    binaria = vista.ndim == 2 and np.unique(vista).size <= 2
    if binaria:
        ok, buf = cv2.imencode(".png", vista)
        mime = "image/png"
    else:
        ok, buf = cv2.imencode(".jpg", vista, [cv2.IMWRITE_JPEG_QUALITY, 92])
        mime = "image/jpeg"
    return f"data:{mime};base64,{base64.b64encode(buf.tobytes()).decode()}"


def etapa_a_uri(titulo: str, img: np.ndarray) -> str:
    if img.dtype != np.uint8:
        img = a_uint8(img)
    if img.ndim == 3:                       # las etapas a color vienen en RGB
        return bgr_a_uri(cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    usa_mapa = any(s in titulo for s in
                   ("Fourier", "H(u,v)", "Energia", "Mapa", "Rasgo", "Densidad", "Coherencia"))
    if usa_mapa:
        norm = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        return bgr_a_uri(cv2.applyColorMap(norm, cv2.COLORMAP_INFERNO))
    return bgr_a_uri(img)


def histograma_uri(r) -> str:
    fig = Figure(figsize=(5.2, 3.9), dpi=110, facecolor="white")
    ax = fig.add_subplot(111)
    x = np.arange(256)
    ax.fill_between(x, r.histograma_antes, color=VERDE, alpha=0.16)
    ax.plot(x, r.histograma_antes, color=VERDE, lw=1.5, label="Original")
    ax.plot(x, r.histograma_despues, color="#E4572E", lw=1.5, label="Gamma + CLAHE")
    ax.set_xlim(0, 255)
    ax.set_xlabel("Nivel de gris r_k", fontsize=8, color="#475569")
    ax.set_ylabel("p(r_k)", fontsize=8, color="#475569")
    ax.tick_params(labelsize=7, colors="#475569")
    ax.grid(alpha=0.25)
    for lado in ("top", "right"):
        ax.spines[lado].set_visible(False)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def buscar_etapa(r, clave: str):
    E = r.etapas
    if clave in E:
        return clave, E[clave]
    for k in E:  # coincidencia por prefijo (p. ej. "3 Filtro mediana")
        if k.startswith(clave):
            return k, E[k]
    return None, None


def figura_pestana(nombre: str, r) -> Figure:
    """Figura de matplotlib de una pestaña (solo para 'Guardar resultados')."""
    fig = Figure(figsize=(9, 6), dpi=90)
    elementos = []
    for c in PESTANAS[nombre]:
        if c == HIST:
            elementos.append((HIST, None))
        else:
            t, img = buscar_etapa(r, c)
            if img is not None:
                elementos.append((t, img))
    if nombre == "Color" and not r.es_color:
        fig.text(0.5, 0.5, "La imagen está en blanco y negro:\n"
                           "la etapa de color no aplica y se omite.",
                 ha="center", va="center", fontsize=13)
        return fig
    n = len(elementos)
    cols = 1 if n == 1 else (2 if n <= 4 else 3)
    filas = int(np.ceil(n / cols))
    for i, (t, img) in enumerate(elementos, 1):
        ax = fig.add_subplot(filas, cols, i)
        if t == HIST:
            x = np.arange(256)
            ax.plot(x, r.histograma_antes, label="Original", lw=1)
            ax.plot(x, r.histograma_despues, label="Gamma + CLAHE", lw=1)
            ax.set_title("Histogramas p(r_k)", fontsize=9)
            ax.legend(fontsize=7)
            ax.tick_params(labelsize=7)
            continue
        cmap = None
        if img.ndim == 2:
            cmap = "gray"
            if any(s in t for s in ("Fourier", "H(u,v)", "Energia", "Mapa", "Rasgo",
                                    "Densidad", "Coherencia")):
                cmap = "inferno"
        ax.imshow(img, cmap=cmap)
        ax.set_title(t[2:], fontsize=9)
        ax.axis("off")
    fig.tight_layout()
    return fig


def guardar_sync(r, nombre: str) -> Path:
    DIR_RESULTADOS.mkdir(exist_ok=True)
    base = DIR_RESULTADOS / Path(nombre).stem
    cv2.imwrite(f"{base}_mascara.png", r.mascara)
    cv2.imwrite(f"{base}_resultado.png", r.superpuesta)
    for pestana in PESTANAS:
        figura_pestana(pestana, r).savefig(f"{base}_{pestana.replace(' ', '_').lower()}.png",
                                           dpi=110)
    with open(f"{base}_regiones.csv", "w", newline="", encoding="utf-8") as f:
        campos = ["id", "area", "area_pct", "perimetro", "circularidad", "solidez",
                  "aspecto", "contraste", "energia", "homogeneidad", "correlacion", "entropia"]
        w = csv.DictWriter(f, fieldnames=campos, extrasaction="ignore")
        w.writeheader()
        w.writerows(r.regiones)
    return DIR_RESULTADOS


# ======================================================================================
# Contenido de cada etapa (flujo guiado)
# ======================================================================================
INFO_ETAPAS = {
    "Punto a Punto": (
        "Corrige la iluminación",
        "La corrección gamma y CLAHE ecualizan el histograma por bloques, así la zona al sol "
        "y la zona en sombra quedan con un contraste parecido antes de medir textura.",
        ["s = 255 · (r / 255)^γ", "CLAHE: ecualización por bloques con límite de recorte"]),
    "Espacial": (
        "Mide el desorden local",
        "Bordes, desviación estándar local y coherencia de orientación. La coherencia separa "
        "los bordes rectos (edificios, autos, postes) de los bordes en todas direcciones de "
        "un montón de basura.",
        ["σ(x,y) = √( E[f²] − E[f]² )", "C = (λ₁ − λ₂) / (λ₁ + λ₂)"]),
    "Frecuencia": (
        "Filtra en el dominio de Fourier",
        "Un pasa-banda gaussiano deja solo los objetos de tamaño medio: quita la iluminación "
        "(frecuencias bajas) y el grano de grava y JPEG (frecuencias altas).",
        ["H(u,v) = e^(−D²/2D_alto²) − e^(−D²/2D_bajo²)", "g = IFFT{ H · F }"]),
    "Color": (
        "Usa el color cuando existe",
        "En fotos a color, la variación de matiz y los objetos claros apoyan a la textura, y "
        "el índice de exceso de verde resta el pasto. En fotos en blanco y negro se omite.",
        ["ExG = 2g − r − b"]),
    "Segmentación": (
        "Fusiona rasgos y umbraliza",
        "Bordes, energía de banda y desviación local se combinan en un mapa; Otsu elige el "
        "umbral que mejor separa basura de fondo.",
        ["T = (0.30·D + 0.45·E + 0.25·σ) · (1 − C)", "σ²_B(T) = ω₀ ω₁ (μ₀ − μ₁)²"]),
    "Morfología": (
        "Limpia y agrupa la máscara",
        "La apertura quita manchas pequeñas, el cierre une el montón en una sola región, el "
        "relleno tapa huecos y las componentes conexas filtran por área y forma.",
        ["A ∘ B = (A ⊖ B) ⊕ B", "A • B = (A ⊕ B) ⊖ B"]),
    "Resultado": (
        "Resultado final",
        "Arrastra el control para comparar la foto original con la región detectada.",
        []),
}

NIVEL_CLASE = {"SIN TIRADERO": "sin", "BAJO": "bajo", "MEDIO": "medio", "ALTO": "alto"}


def miniatura_uri(r, ancho: int = 160) -> str:
    img = r.superpuesta
    h = int(img.shape[0] * ancho / img.shape[1])
    return bgr_a_uri(cv2.resize(img, (ancho, h), interpolation=cv2.INTER_AREA))


# ======================================================================================
# Estilos: tema claro, acento verde
# ======================================================================================
HEAD = """
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap" rel="stylesheet">
<style>
:root{
  --fondo:#F5F6F8; --sup:#FFFFFF; --borde:#E3E6EA; --borde-2:#D5D9DF;
  --tinta:#15181D; --suave:#5B636E; --tenue:#6B7380;
  --verde:#0B6B45; --verde-50:#E7F4EE; --verde-vivo:#16A34A;
  --mono:'JetBrains Mono',ui-monospace,monospace;
}
html,body,.q-page,.nicegui-content{background:var(--fondo)!important;font-family:Inter,system-ui,sans-serif;color:var(--tinta)}
.nicegui-content{padding:0!important;gap:0!important;align-items:stretch!important;width:100%}
.mono{font-family:var(--mono);font-variant-numeric:tabular-nums}
.pdi-loader{position:fixed!important;top:0;left:0;right:0;z-index:3000;height:3px}

/* encabezado */
.top{display:flex;flex-wrap:wrap;align-items:center;gap:14px;padding:12px 24px;background:var(--sup);
  border-bottom:1px solid var(--borde);position:sticky;top:0;z-index:20}
.marca{display:flex;align-items:center;gap:10px}
.marca-ico{width:30px;height:30px;border-radius:8px;border:2px solid var(--verde);display:flex;align-items:center;justify-content:center;color:var(--verde)}
.marca-t{font-weight:700;font-size:16px;letter-spacing:-.01em;line-height:1.1}
.marca-s{font-size:12px;color:var(--suave)}
.top .espacio{flex:1}
.top .q-btn{font-size:13px}

/* rejilla */
.cuerpo{display:grid;grid-template-columns:250px minmax(0,1fr) 300px;gap:20px;padding:20px 24px 32px;align-items:start}
.col-izq,.col-der{position:sticky;top:76px;display:flex;flex-direction:column;gap:16px}
.caja{background:var(--sup);border:1px solid var(--borde);border-radius:12px;padding:16px}
.rotulo{font-size:11px;font-weight:600;color:var(--suave);letter-spacing:.08em;text-transform:uppercase}

/* lista de imágenes con % */
.lista{display:flex;flex-direction:column;gap:6px;margin-top:10px;max-height:calc(100vh - 220px);overflow-y:auto;margin-right:-6px;padding-right:6px}
.item{display:flex;gap:10px;align-items:center;padding:6px;border-radius:10px;cursor:pointer;border:1px solid transparent;transition:background .15s}
.item:hover{background:#F1F3F6}
.item.activo{background:var(--verde-50);border-color:#BFE3CF}
.item img{width:58px;height:42px;object-fit:cover;border-radius:6px;background:#E9ECF0;flex:none}
.item .ph{width:58px;height:42px;border-radius:6px;background:#E9ECF0;flex:none}
.item-txt{flex:1;min-width:0}
.item-fila{display:flex;justify-content:space-between;gap:6px;font-size:13px;font-weight:500}
.item-nom{overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.barra{height:5px;background:#E6EAF0;border-radius:3px;margin-top:6px;overflow:hidden}
.barra>div{height:5px;border-radius:3px}
.b-alto{background:#C2410C}.b-medio{background:#D97706}.b-bajo{background:#0B6B45}.b-sin{background:#94A3B8}

/* barra de etapas */
.pasos{display:grid;grid-template-columns:repeat(7,minmax(0,1fr));gap:6px;margin-bottom:18px}
.paso{border-top:3px solid var(--borde-2);padding-top:8px;cursor:pointer;background:none;border-left:0;border-right:0;border-bottom:0;text-align:left;font-family:inherit;color:inherit}
.paso .n{font-size:11px;font-weight:600;color:var(--tenue)}
.paso .t{font-size:13px;color:var(--suave)}
.paso.hecho{border-top-color:var(--verde)}.paso.hecho .n{color:var(--verde)}
.paso.actual{border-top-color:var(--tinta)}.paso.actual .n{color:var(--tinta)}.paso.actual .t{color:var(--tinta);font-weight:600}

/* vista de etapa */
.etapa{display:grid;grid-template-columns:minmax(280px,360px) minmax(0,1fr);gap:20px;align-items:start}
.etapa.ancha{grid-template-columns:minmax(0,1fr)}
.etapa.ancha .explica{flex-direction:row!important;flex-wrap:wrap;align-items:flex-end;justify-content:space-between}
.explica h2{margin:4px 0 0;font-size:28px;line-height:1.15;letter-spacing:-.02em;font-weight:700}
.explica p{margin:10px 0 0;font-size:14.5px;line-height:1.6;color:#3C434D}
.formula{font-family:var(--mono);font-size:13.5px;line-height:1.8}
.ctl{padding:6px 0 4px}
.ctl-fila{display:flex;justify-content:space-between;gap:8px;font-size:13px}
.ctl-valor{font-family:var(--mono);font-size:12.5px}
.aviso{display:flex;align-items:center;gap:6px;font-size:12.5px;margin-top:10px;padding:8px 10px;border-radius:8px;background:#FEF6E7;color:#8A5300}
.nav-btns{display:flex;gap:10px}
.nav-btns>*{flex:1}
.salidas{display:grid;gap:14px;grid-template-columns:repeat(2,minmax(0,1fr))}
.tarjeta{background:var(--sup);border:1px solid var(--borde);border-radius:12px;overflow:hidden}
.marco{position:relative;cursor:zoom-in;background:#EEF0F3}
.marco .zoom{position:absolute;right:8px;top:8px;background:rgba(21,24,29,.65);color:#fff;border-radius:999px;padding:4px;opacity:0;transition:opacity .15s}
.tarjeta:hover .zoom{opacity:1}
.pie{display:flex;justify-content:space-between;gap:8px;padding:9px 12px;font-size:13px}
.pie .chip{font-size:11px;color:var(--suave)}
.vacio{display:flex;flex-direction:column;align-items:center;gap:6px;padding:56px 24px;text-align:center;color:var(--suave);background:var(--sup);border:1px dashed var(--borde-2);border-radius:12px}

/* comparador antes/después */
.comp{position:relative;border-radius:12px;overflow:hidden;border:1px solid var(--borde);background:#000;user-select:none}
.comp img{display:block;width:100%;height:auto}
.comp .encima{position:absolute;inset:0}
.comp .linea{position:absolute;top:0;bottom:0;width:2px;background:#fff;box-shadow:0 0 0 1px rgba(0,0,0,.25);pointer-events:none}
.comp .et{position:absolute;top:10px;background:rgba(255,255,255,.92);padding:4px 9px;border-radius:6px;font-size:12px;font-weight:500}

/* inspector */
.grande{font-family:Inter,system-ui,sans-serif;font-variant-numeric:tabular-nums;letter-spacing:-.03em;font-size:48px;font-weight:700;color:var(--verde);line-height:1}
.grande small{font-size:22px}
.chips{display:flex;flex-wrap:wrap;gap:6px}
.nivel{border-radius:6px;padding:3px 8px;font-size:11px;font-weight:700;letter-spacing:.04em}
.nivel-alto{background:#FFEDD5;color:#9A3412}.nivel-medio{background:#FEF3C7;color:#92400E}
.nivel-bajo{background:var(--verde-50);color:var(--verde)}.nivel-sin{background:#EEF2F6;color:#475569}
.chip-g{border-radius:6px;padding:3px 8px;font-size:11px;background:#EEF0F3;color:#3C434D}
.kpis{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:8px}
.kpi{background:#F6F7F9;border-radius:8px;padding:10px}
.kpi .k{font-size:11.5px;color:var(--suave)}
.kpi .v{font-family:var(--mono);font-size:16px;margin-top:3px}
.nota{border:1px dashed var(--borde-2);border-radius:10px;padding:12px;font-size:12.5px;color:var(--suave);line-height:1.5}
.kv{display:flex;justify-content:space-between;font-size:13px;padding:5px 0;border-bottom:1px solid #EEF0F3}
.kv:last-child{border-bottom:0}
.kv .v{font-family:var(--mono)}

/* diálogos */
.zoom-card{width:min(94vw,1280px);max-width:94vw!important;border-radius:14px!important}
.anot-img{width:min(88vw,1000px);cursor:crosshair}

/* pantallas medianas y chicas */
@media (max-width:1380px){.cuerpo{grid-template-columns:230px minmax(0,1fr)}.col-der{grid-column:1 / -1;position:static;display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr))}}
@media (max-width:1100px){.etapa{grid-template-columns:minmax(0,1fr)}}
@media (max-width:860px){.cuerpo{grid-template-columns:minmax(0,1fr);padding:16px}.col-izq{position:static}
  .lista{flex-direction:row;overflow-x:auto;max-height:none}.item{flex:0 0 200px}
  .pasos{grid-template-columns:repeat(4,minmax(0,1fr))}.salidas{grid-template-columns:minmax(0,1fr)}}
@media (prefers-reduced-motion:reduce){*{transition:none!important}}
</style>
"""


# ======================================================================================
# Página
# ======================================================================================
class Estado:
    """Estado de una sesión del navegador."""

    def __init__(self) -> None:
        self.nombre: str | None = None
        self.bgr: np.ndarray | None = None
        self.subidas: dict[str, np.ndarray] = {}
        self.resultado = None
        self.params_usados: Parametros | None = None
        self.cache: dict[str, str] = {}
        self.valores: dict = Parametros().a_dict()
        self.pestana = "Punto a Punto"
        self.ocupado = False
        self.lote: dict[str, dict] = {}       # nombre -> {"pct", "nivel", "mini"}
        self.corte = 50                        # posición del comparador (%)

    def parametros(self) -> Parametros:
        p = Parametros()
        for k, v in self.valores.items():
            actual = getattr(p, k)
            if isinstance(actual, bool):
                v = bool(v)
            elif isinstance(actual, int):
                v = int(round(v))
            elif isinstance(actual, float):
                v = float(v)
            setattr(p, k, v)
        return p


def fmt(v: float, entero: bool) -> str:
    return f"{v:.0f}" if entero else f"{v:.2f}"


@ui.page("/")
def pagina() -> None:
    ui.add_head_html(HEAD)
    ui.colors(primary=VERDE, secondary=OSCURO)
    S = Estado()
    W: dict = {}
    defaults = Parametros()
    etapas = list(PESTANAS)

    # ------------------------------------------------------------------ zoom
    with ui.dialog() as dialogo_zoom, ui.card().classes("zoom-card"):
        with ui.row().classes("w-full items-center justify-between no-wrap"):
            W["zoom_titulo"] = ui.label().classes("text-subtitle1 text-weight-medium")
            ui.button(icon="close", on_click=dialogo_zoom.close).props("flat round dense")
        W["zoom_img"] = ui.image().props("fit=contain no-spinner").classes("w-full")

    def ampliar(titulo: str, uri: str) -> None:
        W["zoom_titulo"].set_text(titulo)
        W["zoom_img"].set_source(uri)
        dialogo_zoom.open()

    def uri_de(clave: str, titulo: str, img) -> str:
        if clave not in S.cache:
            S.cache[clave] = histograma_uri(S.resultado) if clave == HIST \
                else etapa_a_uri(titulo, img)
        return S.cache[clave]

    # ------------------------------------------------------------------ lista de imágenes (%)
    @ui.refreshable
    def vista_lista() -> None:
        nombres = imagenes_repo() + [n for n in S.subidas if n not in imagenes_repo()]
        with ui.element("div").classes("lista"):
            for nombre in nombres:
                dato = S.lote.get(nombre)
                clase = "item activo" if nombre == S.nombre else "item"
                fila = ui.element("div").classes(clase).props(
                    f'role="button" tabindex="0" aria-label="Abrir {nombre}"')
                with fila:
                    if dato:
                        ui.html(f'<img src="{dato["mini"]}" alt="">')
                    else:
                        ui.element("div").classes("ph")
                    with ui.element("div").classes("item-txt"):
                        with ui.element("div").classes("item-fila"):
                            ui.label(Path(nombre).stem).classes("item-nom")
                            ui.label(f'{dato["pct"]:.1f} %' if dato else "…").classes("mono")
                        with ui.element("div").classes("barra"):
                            if dato:
                                ui.element("div").classes(
                                    f'b-{NIVEL_CLASE[dato["nivel"]]}').style(
                                    f'width:{min(100, dato["pct"]):.1f}%')
                fila.on("click", lambda _=None, n=nombre: seleccionar(n))
                fila.on("keydown.enter", lambda _=None, n=nombre: seleccionar(n))

    def registrar_en_lote(nombre: str, r) -> None:
        S.lote[nombre] = {"pct": r.porcentaje_area, "nivel": nivel_de(r.porcentaje_area),
                          "mini": miniatura_uri(r)}

    async def analizar_lote() -> None:
        """Analiza en segundo plano todas las imágenes con los parámetros por defecto
        para mostrar el % detectado de cada una en la lista."""
        for nombre in imagenes_repo():
            if nombre in S.lote:
                continue
            bgr = cv2.imread(str(DIR_IMAGENES / nombre))
            if bgr is None:
                continue
            r = await run.io_bound(procesar, bgr, Parametros(), None)
            registrar_en_lote(nombre, r)
            vista_lista.refresh()

    # ------------------------------------------------------------------ barra de etapas
    @ui.refreshable
    def vista_pasos() -> None:
        actual = etapas.index(S.pestana)
        with ui.element("nav").classes("pasos").props('aria-label="Etapas"'):
            for i, nombre in enumerate(etapas):
                clase = "paso actual" if i == actual else ("paso hecho" if i < actual else "paso")
                boton = ui.element("button").classes(clase)
                with boton:
                    ui.label(f"{i + 1:02d}" + (" ✓" if i < actual else "")).classes("n")
                    ui.label(nombre).classes("t")
                boton.on("click", lambda _=None, n=nombre: ir_a(n))

    # ------------------------------------------------------------------ vista de la etapa
    def tarjeta(titulo: str, numero: str, uri: str | None) -> None:
        with ui.element("div").classes("tarjeta"):
            if uri is None:
                with ui.element("div").classes("marco").style("aspect-ratio:4/3"):
                    pass
            else:
                marco = ui.element("div").classes("marco")
                with marco:
                    ui.image(uri).props("fit=contain ratio=1.3333 no-spinner")
                    ui.icon("zoom_in", size="20px").classes("zoom")
                marco.on("click", lambda _=None, t=titulo, u=uri: ampliar(t, u))
            with ui.element("div").classes("pie"):
                ui.label(titulo)
                ui.label(f"etapa {numero}").classes("chip")

    def controles() -> None:
        specs = SECCIONES.get(S.pestana, [])
        if not specs:
            return
        with ui.element("div").classes("caja"):
            ui.label("Parámetros de esta etapa").classes("rotulo")
            for spec in specs:
                tipo, nombre, etiqueta = spec[0], spec[1], spec[2]
                with ui.element("div").classes("ctl"):
                    if tipo == "slider":
                        _, _, _, minimo, maximo, paso = spec
                        entero = isinstance(getattr(defaults, nombre), int)
                        with ui.element("div").classes("ctl-fila"):
                            ui.label(etiqueta)
                            valor = ui.label(fmt(S.valores[nombre], entero)).classes("ctl-valor")

                        def al_mover(e, nombre=nombre, entero=entero, valor=valor) -> None:
                            v = int(round(e.value)) if entero else round(float(e.value), 4)
                            S.valores[nombre] = v
                            valor.set_text(fmt(v, entero))
                            W["aviso"].set_visibility(True)

                        ui.slider(min=minimo, max=maximo, step=paso, value=S.valores[nombre],
                                  on_change=al_mover).props(
                            "color=primary track-size=4px thumb-size=16px")
                    elif tipo == "select":
                        ui.label(etiqueta).classes("q-mb-xs").style("font-size:13px")

                        def al_elegir(e, nombre=nombre) -> None:
                            S.valores[nombre] = e.value
                            W["aviso"].set_visibility(True)

                        ui.select(spec[3], value=S.valores[nombre], on_change=al_elegir).props(
                            "outlined dense options-dense").classes("w-full")
                    else:
                        def al_conmutar(e, nombre=nombre) -> None:
                            S.valores[nombre] = bool(e.value)
                            W["aviso"].set_visibility(True)

                        ui.switch(etiqueta, value=bool(S.valores[nombre]),
                                  on_change=al_conmutar).props("color=primary")

    def comparador() -> None:
        r = S.resultado
        original = uri_de("cmp_original", "1 Original", r.etapas["1 Original"])
        resultado = uri_de("cmp_resultado", "9 Resultado", r.etapas["9 Resultado"])
        with ui.element("div").classes("comp"):
            ui.html(f'<img src="{original}" alt="Foto original">')
            encima = ui.element("div").classes("encima").style(
                f"clip-path:inset(0 0 0 {S.corte}%)")
            with encima:
                ui.html(f'<img src="{resultado}" alt="Región detectada">')
            linea = ui.element("div").classes("linea").style(f"left:{S.corte}%")
            ui.label("Original").classes("et").style("left:10px")
            ui.label("Detección").classes("et").style("right:10px;color:#0B6B45")

        def mover(e) -> None:
            S.corte = e.value
            encima.style(f"clip-path:inset(0 0 0 {e.value}%)")
            linea.style(f"left:{e.value}%")

        ui.slider(min=0, max=100, step=1, value=S.corte, on_change=mover).props(
            'color=primary aria-label="Comparar original y detección"')

    @ui.refreshable
    def vista_etapa() -> None:
        r = S.resultado
        titulo, texto, formulas = INFO_ETAPAS[S.pestana]
        i = etapas.index(S.pestana)
        with ui.element("div").classes("etapa ancha" if S.pestana == "Resultado" else "etapa"):
            # ---- explicación, fórmula, parámetros y navegación
            with ui.element("section").classes("explica").style(
                    "display:flex;flex-direction:column;gap:16px"):
                with ui.element("div"):
                    ui.label(f"Etapa {i + 1} de {len(etapas)} · {S.pestana}").classes(
                        "rotulo").style("color:var(--verde)")
                    ui.html(f"<h2>{titulo}</h2>")
                    ui.html(f"<p>{texto}</p>")
                if formulas:
                    with ui.element("div").classes("caja"):
                        for f in formulas:
                            ui.label(f).classes("formula")
                controles()
                W["aviso"] = ui.element("div").classes("aviso")
                with W["aviso"]:
                    ui.icon("tune", size="16px")
                    ui.label("Cambiaste parámetros: presiona Analizar para aplicarlos")
                W["aviso"].set_visibility(False)
                with ui.element("div").classes("nav-btns"):
                    if i > 0:
                        ui.button(f"← {etapas[i - 1]}", on_click=lambda: ir_a(etapas[i - 1])).props(
                            "outline no-caps color=grey-9")
                    if i < len(etapas) - 1:
                        ui.button(f"{etapas[i + 1]} →", on_click=lambda: ir_a(etapas[i + 1])).props(
                            "unelevated no-caps color=primary")

            # ---- salidas de la etapa
            with ui.element("section"):
                if r is None:
                    with ui.element("div").classes("vacio"):
                        ui.icon("hourglass_empty", size="36px")
                        ui.label("Analizando la imagen…")
                    return
                if S.pestana == "Resultado":
                    comparador()
                    return
                if S.pestana == "Color" and not r.es_color:
                    with ui.element("div").classes("vacio"):
                        ui.icon("palette", size="40px")
                        ui.label("La imagen está en blanco y negro").style(
                            "font-weight:600;color:var(--tinta)")
                        ui.label("La etapa de color no aplica y se omite.")
                    return
                with ui.element("div").classes("salidas"):
                    for c in PESTANAS[S.pestana]:
                        if c == HIST:
                            tarjeta("Histogramas p(r_k)", "2", uri_de(HIST, "", None))
                        else:
                            t, img = buscar_etapa(r, c)
                            if img is not None:
                                tarjeta(t[2:], t[0], uri_de(t, t, img))

    # ------------------------------------------------------------------ inspector
    def kv(k: str, v: str) -> None:
        with ui.element("div").classes("kv"):
            ui.label(k)
            ui.label(v).classes("v")

    @ui.refreshable
    def vista_inspector() -> None:
        r = S.resultado
        with ui.element("section").classes("caja").style("display:flex;flex-direction:column;gap:14px"):
            ui.label("Resultado").classes("rotulo")
            if r is None:
                ui.label("Aún no hay un análisis.").style("color:var(--suave);font-size:13px")
                return
            with ui.element("div"):
                ui.html(f'<div class="grande">{r.porcentaje_area:.1f}<small>%</small></div>')
                ui.label("de la imagen con residuos").style(
                    "font-size:12.5px;color:var(--suave);margin-top:6px")
            nivel = nivel_de(r.porcentaje_area)
            with ui.element("div").classes("chips"):
                ui.label(f"NIVEL {NIVELES[nivel][0].upper()}").classes(
                    f"nivel nivel-{NIVEL_CLASE[nivel]}")
                ui.label("Color" if r.es_color else "Blanco y negro").classes("chip-g")
            principal = max(r.regiones, key=lambda g: g["area"]) if r.regiones else {}
            datos = [("Umbral Otsu", f"{r.umbral_otsu:.0f}"), ("Regiones", f"{len(r.regiones)}"),
                     ("Circularidad", f"{principal.get('circularidad', 0):.2f}"),
                     ("Solidez", f"{principal.get('solidez', 0):.2f}")]
            with ui.element("div").classes("kpis"):
                for k, v in datos:
                    with ui.element("div").classes("kpi"):
                        ui.label(k).classes("k")
                        ui.label(v).classes("v")
        with ui.element("section").classes("caja"):
            ui.label("Textura GLCM · región principal").classes("rotulo")
            if principal:
                kv("Contraste", f"{principal.get('contraste', 0):.1f}")
                kv("Homogeneidad", f"{principal.get('homogeneidad', 0):.3f}")
                kv("Energía", f"{principal.get('energia', 0):.3f}")
                kv("Entropía", f"{principal.get('entropia', 0):.2f}")
            else:
                ui.label("No se aceptó ninguna región.").style("font-size:13px;color:var(--suave)")
        if r.metricas:
            with ui.element("section").classes("caja"):
                ui.label("Contra máscara de referencia").classes("rotulo")
                for k, v in r.metricas.items():
                    kv(k, f"{v:.3f}")
                cumple = r.metricas["IoU"] >= 0.60
                ui.label("Cumple la hipótesis IoU ≥ 0.60" if cumple else
                         "No alcanza IoU ≥ 0.60").style(
                    f"font-size:12.5px;margin-top:8px;color:{'#0B6B45' if cumple else '#9A3412'}")
        else:
            with ui.element("div").classes("nota"):
                ui.label("Sin máscara de referencia. Usa «Anotar máscara» para calcular IoU y Dice.")

    # ------------------------------------------------------------------ navegación y acciones
    def ir_a(nombre: str) -> None:
        S.pestana = nombre
        vista_pasos.refresh()
        vista_etapa.refresh()

    async def analizar() -> None:
        if S.bgr is None or S.ocupado:
            return
        S.ocupado = True
        W["loader"].set_visibility(True)
        try:
            ref = None
            mpath = buscar_mascara(S.nombre)
            if mpath.exists():
                ref = cv2.imread(str(mpath), cv2.IMREAD_GRAYSCALE)
            params = S.parametros()
            S.resultado = await run.io_bound(procesar, S.bgr, params, ref)
            S.params_usados = params
            S.cache = {}
            registrar_en_lote(S.nombre, S.resultado)
            vista_etapa.refresh()
            vista_inspector.refresh()
            vista_lista.refresh()
        except Exception as ex:  # noqa: BLE001
            ui.notify(f"No se pudo analizar la imagen: {ex}", type="negative")
        finally:
            S.ocupado = False
            W["loader"].set_visibility(False)

    async def seleccionar(nombre: str) -> None:
        bgr = S.subidas.get(nombre)
        if bgr is None:
            bgr = cv2.imread(str(DIR_IMAGENES / nombre))
        if bgr is None:
            ui.notify(f"No se pudo leer {nombre}", type="negative")
            return
        S.nombre, S.bgr = nombre, bgr
        S.resultado = None
        vista_lista.refresh()
        vista_etapa.refresh()
        vista_inspector.refresh()
        await analizar()

    async def al_subir(e) -> None:
        if hasattr(e, "file"):                         # NiceGUI >= 3
            datos, nombre = await e.file.read(), e.file.name
        else:                                          # NiceGUI 1.x / 2.x
            datos, nombre = e.content.read(), e.name
        W["subir"].reset()
        bgr = cv2.imdecode(np.frombuffer(datos, np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            ui.notify(f"{nombre} no es una imagen válida", type="negative")
            return
        S.subidas[nombre] = bgr
        await seleccionar(nombre)

    async def restablecer() -> None:
        S.valores = Parametros().a_dict()
        vista_etapa.refresh()
        await analizar()

    async def guardar() -> None:
        if S.resultado is None:
            ui.notify("Primero analiza una imagen", type="warning")
            return
        carpeta = await run.io_bound(guardar_sync, S.resultado, S.nombre)
        ui.notify(f"Resultados guardados en {carpeta.name}/", type="positive", icon="save")

    # ------------------------------------------------------------------ anotador de máscara
    def abrir_anotador() -> None:
        if S.bgr is None:
            return
        bgr, nombre = S.bgr, S.nombre
        h, w = bgr.shape[:2]
        escala = min(1.0, 1000 / max(h, w))
        mascara = np.zeros((h, w), np.uint8)
        existente = buscar_mascara(nombre)
        if existente.exists():
            m = cv2.imread(str(existente), cv2.IMREAD_GRAYSCALE)
            if m is not None and m.shape == (h, w):
                mascara = m
        est = {"puntos": [], "modo": "agregar"}

        with ui.dialog() as dlg, ui.card().classes("zoom-card"):
            ui.label(f"Anotar máscara de referencia · {nombre}").classes(
                "text-subtitle1 text-weight-medium")
            ui.label("Clic: añade un vértice · Clic derecho o «Cerrar polígono»: cierra la "
                     "región").classes("text-caption text-grey-7")
            with ui.row().classes("items-center gap-2"):
                ui.toggle({"agregar": "Agregar", "quitar": "Quitar"}, value="agregar",
                          on_change=lambda e: est.update(modo=e.value))
                ui.button("Cerrar polígono", icon="check", on_click=lambda: cerrar()).props(
                    "outline no-caps")
                ui.button("Deshacer", icon="undo", on_click=lambda: deshacer()).props(
                    "outline no-caps")
                ui.button("Borrar todo", icon="delete_sweep", on_click=lambda: borrar()).props(
                    "outline no-caps")
                ui.space()
                ui.button("Cancelar", on_click=dlg.close).props("flat no-caps")
                ui.button("Guardar", icon="save", on_click=lambda: guardar_mascara()).props(
                    "unelevated no-caps color=primary")
            ii = ui.interactive_image(on_mouse=lambda e: clic(e), events=["mousedown"],
                                      cross=True).classes("anot-img")
            ii.on("contextmenu.prevent", lambda: None)

        def redibujar() -> None:
            capa = bgr.copy()
            capa[mascara > 0] = (255, 0, 255)
            vista = cv2.addWeighted(bgr, 0.6, capa, 0.4, 0)
            vista = cv2.resize(vista, None, fx=escala, fy=escala)
            ii.set_source(bgr_a_uri(vista))
            svg = ""
            if est["puntos"]:
                pts = " ".join(f"{x * escala:.1f},{y * escala:.1f}" for x, y in est["puntos"])
                svg += (f'<polyline points="{pts}" fill="none" stroke="#00E5FF" '
                        f'stroke-width="2.5"/>')
                for x, y in est["puntos"]:
                    svg += f'<circle cx="{x * escala:.1f}" cy="{y * escala:.1f}" r="4" fill="#FF1744"/>'
            ii.content = svg

        def clic(e) -> None:
            if getattr(e, "button", 0) == 2:
                cerrar()
                return
            est["puntos"].append((int(e.image_x / escala), int(e.image_y / escala)))
            redibujar()

        def deshacer() -> None:
            if est["puntos"]:
                est["puntos"].pop()
                redibujar()

        def cerrar() -> None:
            if len(est["puntos"]) >= 3:
                valor = 255 if est["modo"] == "agregar" else 0
                cv2.fillPoly(mascara, [np.array(est["puntos"], np.int32)], valor)
            est["puntos"] = []
            redibujar()

        def borrar() -> None:
            mascara[:] = 0
            est["puntos"] = []
            redibujar()

        async def guardar_mascara() -> None:
            cerrar()
            DIR_MASCARAS.mkdir(exist_ok=True)
            destino = buscar_mascara(nombre)
            cv2.imwrite(str(destino), mascara)
            ui.notify(f"Máscara guardada: {destino.name}", type="positive", icon="check")
            dlg.close()
            await analizar()

        redibujar()
        dlg.open()

    # ------------------------------------------------------------------ maquetación
    W["loader"] = ui.linear_progress(show_value=False).props(
        "indeterminate color=primary track-color=transparent").classes("pdi-loader")
    W["loader"].set_visibility(False)
    W["subir"] = ui.upload(on_upload=al_subir, auto_upload=True, max_files=1).props(
        'accept="image/*"').classes("hidden")

    with ui.element("header").classes("top"):
        with ui.element("div").classes("marca"):
            with ui.element("div").classes("marca-ico"):
                ui.icon("delete_outline", size="18px")
            with ui.element("div"):
                ui.html('<h1 class="marca-t" style="margin:0">Detector de tiraderos</h1>')
                ui.label("Procesamiento Digital de Imágenes · 4BM2 · Equipo 3").classes("marca-s")
        ui.element("div").classes("espacio")
        ui.button("Subir imagen", icon="file_upload",
                  on_click=lambda: W["subir"].run_method("pickFiles")).props(
            "outline no-caps color=grey-9 size=sm padding='8px 12px'")
        ui.button("Anotar máscara", icon="draw", on_click=abrir_anotador).props(
            "outline no-caps color=grey-9 size=sm padding='8px 12px'")
        ui.button("Guardar", icon="save", on_click=guardar).props(
            "outline no-caps color=grey-9 size=sm padding='8px 12px'")
        ui.button("Restablecer", icon="restart_alt", on_click=restablecer).props(
            "flat no-caps color=grey-8 size=sm padding='8px 12px'")
        ui.button("Analizar", icon="play_arrow", on_click=analizar).props(
            "unelevated no-caps color=primary size=sm padding='8px 18px'")

    with ui.element("div").classes("cuerpo"):
        with ui.element("aside").classes("col-izq"):
            with ui.element("section").classes("caja"):
                ui.label("Imágenes · % detectado").classes("rotulo")
                vista_lista()
        with ui.element("main").style("min-width:0"):
            vista_pasos()
            vista_etapa()
        with ui.element("aside").classes("col-der"):
            vista_inspector()

    async def inicializar() -> None:
        nombres = imagenes_repo()
        if nombres:
            await seleccionar(nombres[0])
            await analizar_lote()
        else:
            ui.notify("No hay imágenes en la carpeta Imagenes/. Usa «Subir imagen».", type="info")

    ui.timer(0.2, inicializar, once=True)


if __name__ in {"__main__", "__mp_main__"}:
    ui.run(title="Detector de tiraderos · PDI", favicon="🗑️", reload=False, port=8080)
