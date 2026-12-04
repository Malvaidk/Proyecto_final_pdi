"""
interfaz_web.py
Rediseño visual de la interfaz (Figma -> web con Material Design).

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

AZUL = "#4A72AB"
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
    ax.fill_between(x, r.histograma_antes, color=AZUL, alpha=0.16)
    ax.plot(x, r.histograma_antes, color=AZUL, lw=1.5, label="Original")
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
# Estilos (Figma: azul #4A72AB, fondo rosado, placeholders grises, botón oscuro)
# ======================================================================================
HEAD = """
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Architects+Daughter&family=Roboto:wght@400;500;700&display=swap" rel="stylesheet">
<style>
:root{
  --azul:#4A72AB; --azul-700:#3C5E91; --azul-800:#2F4C75; --azul-100:#E7EEF8;
  --fondo:#FFF4F2; --placeholder:#D9D9D9; --oscuro:#2B2B2B; --texto:#1E2A3A; --suave:#5B6B80;
  --f-display:'Architects Daughter','Segoe Print','Comic Sans MS',cursive;
  --f-ui:'Roboto','Segoe UI',system-ui,sans-serif;
  --sombra-1:0 1px 3px rgba(31,50,80,.22),0 2px 8px rgba(31,50,80,.10);
  --sombra-2:0 6px 20px rgba(31,50,80,.22);
}
html,body,.q-page,.nicegui-content{background:var(--fondo)!important;font-family:var(--f-ui);color:var(--texto)}
.nicegui-content{padding:0!important;gap:0!important;align-items:stretch!important;width:100%}

/* ---------- encabezado ---------- */
.pdi-header{background:var(--azul);color:#fff;display:flex;align-items:center;justify-content:space-between;
  gap:16px;padding:0 32px;min-height:92px;box-shadow:var(--sombra-1)}
.pdi-title{font-family:var(--f-display);font-size:clamp(1.35rem,2.3vw,2.15rem);line-height:1.15}
.pdi-sub{font-size:.74rem;letter-spacing:.14em;text-transform:uppercase;opacity:.8;margin-top:4px}
.pdi-team{font-family:var(--f-display);font-size:1.45rem;padding:4px 20px;white-space:nowrap;
  border:1.5px solid rgba(255,255,255,.55);border-radius:999px}
.pdi-loader{position:fixed!important;top:0;left:0;right:0;z-index:3000;height:4px}

/* ---------- rejilla general ---------- */
.pdi-body{display:grid;grid-template-columns:300px minmax(0,1fr) 304px;
  grid-template-areas:"side nav nav" "side main right";grid-template-rows:auto 1fr;
  gap:20px 24px;padding:22px 24px 36px;align-items:start}
.pdi-side{grid-area:side;position:sticky;top:16px;display:flex;flex-direction:column;gap:16px;
  max-height:calc(100vh - 32px)}
.pdi-nav{grid-area:nav;min-width:0}
.pdi-main{grid-area:main;min-width:0}
.pdi-right{grid-area:right;display:flex;flex-direction:column;gap:16px;min-width:0}

/* ---------- paneles azules ---------- */
.pdi-panel{background:var(--azul);color:#fff;border-radius:16px;padding:16px 18px 18px;box-shadow:var(--sombra-1)}
.panel-title{display:block;font-family:var(--f-display);font-size:1.2rem;margin-bottom:12px}
.pdi-panel .q-field{color:var(--texto)}
.pdi-panel .q-field__native,.pdi-panel .q-field__input,.pdi-panel .q-select__dropdown-icon{color:var(--texto)!important}
.ajustes{flex:1 1 auto;min-height:0;display:flex;flex-direction:column}
.ajustes-scroll{overflow-y:auto;min-height:0;padding:4px 6px 0 2px;margin-right:-6px}
.ajustes-scroll::-webkit-scrollbar{width:6px}
.ajustes-scroll::-webkit-scrollbar-thumb{background:rgba(255,255,255,.35);border-radius:6px}
.ctl{padding:8px 0 2px}
.ctl-fila{display:flex;align-items:center;justify-content:space-between;gap:8px}
.ctl-label{font-size:.9rem;line-height:1.2}
.ctl-valor{font-size:.8rem;font-weight:500;font-variant-numeric:tabular-nums;
  background:rgba(255,255,255,.2);padding:1px 9px;border-radius:8px}
.ctl-rango{display:flex;justify-content:space-between;font-size:.68rem;opacity:.7;margin-top:-2px}
.aviso{display:flex;align-items:center;gap:6px;font-size:.78rem;margin-top:10px;padding:6px 10px;
  border-radius:10px;background:rgba(255,255,255,.16)}
.acciones{display:flex;gap:8px;margin-top:12px}
.acciones>*{flex:1}

/* ---------- pestañas ---------- */
.pdi-tabs.q-tabs{background:var(--azul);color:#fff;border-radius:16px;padding:8px 10px;box-shadow:var(--sombra-1)}
.pdi-tabs .q-tab{min-height:42px;padding:0 18px;border-radius:12px;font-family:var(--f-display);font-size:1.08rem}
.pdi-tabs .q-tab--active{box-shadow:0 1px 3px rgba(0,0,0,.25)}
.pdi-tabs .q-tab__indicator{display:none}

/* ---------- tarjetas de etapa ---------- */
.pdi-grid{display:grid;gap:20px;grid-template-columns:repeat(2,minmax(0,1fr))}
.pdi-grid.cols-1{grid-template-columns:minmax(0,1fr)}
.pdi-grid.cols-3{grid-template-columns:repeat(3,minmax(0,1fr))}
.stage{border-radius:14px!important;overflow:hidden;background:#fff;box-shadow:var(--sombra-1)!important;
  transition:box-shadow .2s ease,transform .2s ease}
.stage:hover{box-shadow:var(--sombra-2)!important;transform:translateY(-2px)}
.stage-frame{position:relative;background:var(--placeholder);cursor:zoom-in;width:100%}
.stage-frame.vacio{aspect-ratio:4/3;cursor:default;display:flex;align-items:center;justify-content:center;color:#8C8C8C}
.stage-zoom{position:absolute!important;right:10px;top:10px;color:#fff;background:rgba(30,42,58,.65);
  border-radius:999px;padding:4px;opacity:0;transition:opacity .2s}
.stage:hover .stage-zoom{opacity:1}
.stage-cap{display:flex;align-items:center;justify-content:space-between;gap:8px;padding:10px 14px;width:100%}
.stage-name{font-weight:500;font-size:.92rem}
.stage-chip{font-size:.7rem;font-weight:500;background:var(--azul-100);color:var(--azul-800);padding:2px 10px;border-radius:999px;white-space:nowrap}
.pdi-vacio{display:flex;flex-direction:column;align-items:center;gap:6px;padding:64px 24px;text-align:center;
  background:#fff;border-radius:14px;box-shadow:var(--sombra-1);color:var(--suave)}
.pdi-vacio .t{font-weight:500;font-size:1.05rem;color:var(--texto)}

/* ---------- métricas inferiores ---------- */
.pdi-metrics{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:16px;margin-top:24px}
.metric{background:var(--azul);color:#fff;border-radius:14px;padding:12px 18px;box-shadow:var(--sombra-1);min-width:0}
.metric-k{font-family:var(--f-display);font-size:1rem}
.metric-v{font-size:1.4rem;font-weight:700;margin-top:2px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}

/* ---------- resumen y regiones ---------- */
.kv{display:flex;justify-content:space-between;align-items:center;gap:12px;padding:7px 0;
  border-bottom:1px solid rgba(255,255,255,.16);font-size:.86rem}
.kv:last-child{border-bottom:none}
.kv .k{opacity:.82}
.kv .v{font-weight:500;font-variant-numeric:tabular-nums;text-align:right;word-break:break-all}
.sub-title{font-family:var(--f-display);font-size:1rem;margin:14px 0 2px;opacity:.95}
.hint{display:flex;gap:8px;font-size:.8rem;opacity:.85;margin-top:12px;line-height:1.35}
.nivel{display:inline-block;padding:1px 11px;border-radius:999px;background:#fff;font-weight:700;font-size:.76rem;letter-spacing:.05em}
.nivel-sin{color:#1B6E3C}.nivel-bajo{color:#8A6D00}.nivel-medio{color:#B45309}.nivel-alto{color:#B3261E}
.regiones{max-height:420px;overflow-y:auto;margin-right:-6px;padding-right:6px}
.regiones::-webkit-scrollbar{width:6px}
.regiones::-webkit-scrollbar-thumb{background:rgba(255,255,255,.35);border-radius:6px}
.region{background:rgba(255,255,255,.11);border-radius:12px;padding:10px 12px;margin-bottom:10px}
.region-id{font-family:var(--f-display);font-size:1rem;margin-bottom:6px}
.region-datos{display:grid;grid-template-columns:1fr 1fr;gap:4px 14px;font-size:.8rem}
.region-datos span{display:flex;justify-content:space-between;gap:6px}
.region-datos .rv{font-weight:500;font-variant-numeric:tabular-nums}
.region-datos .rk{opacity:.78}
.descartadas{font-size:.78rem;opacity:.85;line-height:1.5;margin-top:4px}

/* ---------- ventanas ---------- */
.zoom-card{width:min(94vw,1280px);max-width:94vw!important;border-radius:16px!important}
.anot-img{width:min(88vw,1000px);cursor:crosshair}

/* ---------- adaptación a pantallas pequeñas ---------- */
@media (max-width:1500px){.pdi-grid.cols-3{grid-template-columns:repeat(2,minmax(0,1fr))}}
@media (max-width:1180px){
  .pdi-body{grid-template-columns:minmax(0,1fr);grid-template-areas:"side" "nav" "main" "right"}
  .pdi-side{position:static;max-height:none}
  .ajustes-scroll{max-height:none}
}
@media (max-width:760px){
  .pdi-header{padding:14px 18px;min-height:0}
  .pdi-grid,.pdi-grid.cols-3{grid-template-columns:minmax(0,1fr)}
  .pdi-metrics{grid-template-columns:repeat(2,minmax(0,1fr))}
}
@media (prefers-reduced-motion:reduce){.stage,.stage-zoom{transition:none}}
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
        self.seccion = "Punto a Punto"
        self.ocupado = False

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
    ui.colors(primary=AZUL, secondary=OSCURO)
    S = Estado()
    W: dict = {}          # referencias a widgets que se actualizan desde los manejadores
    defaults = Parametros()

    # ------------------------------------------------------------------ ventana de zoom
    with ui.dialog() as dialogo_zoom, ui.card().classes("zoom-card"):
        with ui.row().classes("w-full items-center justify-between no-wrap"):
            W["zoom_titulo"] = ui.label().classes("text-subtitle1 text-weight-medium")
            ui.button(icon="close", on_click=dialogo_zoom.close).props("flat round dense")
        W["zoom_img"] = ui.image().props("fit=contain no-spinner").classes("w-full")

    def ampliar(titulo: str, uri: str) -> None:
        W["zoom_titulo"].set_text(titulo)
        W["zoom_img"].set_source(uri)
        dialogo_zoom.open()

    # ------------------------------------------------------------------ vistas dinámicas
    def uri_de(clave: str, titulo: str, img) -> str:
        if clave not in S.cache:
            S.cache[clave] = histograma_uri(S.resultado) if clave == HIST \
                else etapa_a_uri(titulo, img)
        return S.cache[clave]

    def tarjeta_etapa(titulo: str, numero: str, uri: str | None) -> None:
        with ui.card().tight().classes("stage"):
            if uri is None:
                with ui.element("div").classes("stage-frame vacio"):
                    ui.icon("image", size="40px")
            else:
                marco = ui.element("div").classes("stage-frame")
                with marco:
                    ui.image(uri).props("fit=contain ratio=1.3333 no-spinner")
                    ui.icon("zoom_in", size="22px").classes("stage-zoom")
                marco.on("click", lambda _=None, t=titulo, u=uri: ampliar(t, u))
            with ui.element("div").classes("stage-cap"):
                ui.label(titulo).classes("stage-name")
                ui.label(f"Etapa {numero}").classes("stage-chip")

    @ui.refreshable
    def vista_central() -> None:
        r = S.resultado
        claves = PESTANAS[S.pestana]
        if r is not None and S.pestana == "Color" and not r.es_color:
            with ui.element("div").classes("pdi-vacio"):
                ui.icon("palette", size="48px")
                ui.label("La imagen está en blanco y negro").classes("t")
                ui.label("La etapa de color no aplica y se omite.")
            return
        elementos: list[tuple[str, str, str | None]] = []
        for c in claves:
            if r is None:                                  # aún sin análisis: placeholders grises
                titulo = "Histogramas p(r_k)" if c == HIST else c[2:]
                elementos.append((titulo, "2" if c == HIST else c[0], None))
            elif c == HIST:
                elementos.append(("Histogramas p(r_k)", "2", uri_de(HIST, "", None)))
            else:
                t, img = buscar_etapa(r, c)
                if img is not None:
                    elementos.append((t[2:], t[0], uri_de(t, t, img)))
        n = len(elementos)
        cols = 1 if n == 1 else (2 if n <= 4 else 3)
        with ui.element("div").classes(f"pdi-grid cols-{cols}"):
            for titulo, numero, uri in elementos:
                tarjeta_etapa(titulo, numero, uri)

    @ui.refreshable
    def vista_metricas() -> None:
        r = S.resultado
        if r is None:
            vals = ["—", "—", "—", "—"]
        else:
            nombre = S.nombre or ""
            if len(nombre) > 22:
                nombre = nombre[:19] + "..."
            vals = [nombre, NIVELES[nivel_de(r.porcentaje_area)][0],
                    f"{r.porcentaje_area:.2f} %", "Color" if r.es_color else "Blanco y negro"]
        with ui.element("div").classes("pdi-metrics"):
            for k, v in zip(("Imagen", "Nivel", "Área", "Tipo"), vals):
                with ui.element("div").classes("metric"):
                    ui.label(k).classes("metric-k")
                    ui.label(v).classes("metric-v")

    def fila(k: str, v: str) -> None:
        with ui.element("div").classes("kv"):
            ui.label(k).classes("k")
            ui.label(v).classes("v")

    @ui.refreshable
    def vista_resumen() -> None:
        r = S.resultado
        with ui.element("section").classes("pdi-panel"):
            ui.label("Resumen de análisis").classes("panel-title")
            if r is None:
                ui.label("Aún no hay un análisis.").classes("hint")
                return
            texto, clase = NIVELES[nivel_de(r.porcentaje_area)]
            fila("Imagen", S.nombre or "")
            fila("Tipo", "Color" if r.es_color else "Blanco y negro")
            fila("Umbral Otsu ajustado", f"{r.umbral_otsu:.1f}")
            fila("Área con residuos", f"{r.porcentaje_area:.2f} %")
            with ui.element("div").classes("kv"):
                ui.label("Nivel").classes("k")
                ui.label(texto.upper()).classes(f"nivel nivel-{clase}")
            if r.metricas:
                ui.label("Contra máscara de referencia").classes("sub-title")
                for k, v in r.metricas.items():
                    fila(k, f"{v:.3f}")
                cumple = r.metricas["IoU"] >= 0.60
                with ui.element("div").classes("hint"):
                    ui.icon("check_circle" if cumple else "info", size="18px")
                    ui.label("Cumple la hipótesis IoU ≥ 0.60" if cumple
                             else "No alcanza IoU ≥ 0.60")
            else:
                with ui.element("div").classes("hint"):
                    ui.icon("info", size="18px")
                    ui.label("Sin máscara de referencia: usa «Anotar máscara» para "
                             "calcular IoU y Dice.")

    @ui.refreshable
    def vista_regiones() -> None:
        r = S.resultado
        with ui.element("section").classes("pdi-panel"):
            ui.label("Regiones aceptadas").classes("panel-title")
            if r is None:
                ui.label("Aún no hay regiones.").classes("hint")
                return
            if not r.regiones:
                ui.label("No se aceptó ninguna región.").classes("hint")
            with ui.element("div").classes("regiones"):
                for g in r.regiones:
                    datos = [("Área %", f"{g['area_pct']:.2f}"), ("Circ", f"{g['circularidad']:.2f}"),
                             ("Solid", f"{g['solidez']:.2f}"), ("Aspec", f"{g['aspecto']:.2f}"),
                             ("Contr", f"{g.get('contraste', 0):.1f}"),
                             ("Energ", f"{g.get('energia', 0):.3f}"),
                             ("Homog", f"{g.get('homogeneidad', 0):.3f}"),
                             ("Entropía", f"{g.get('entropia', 0):.2f}")]
                    with ui.element("div").classes("region"):
                        ui.label(f"Región {g['id']}").classes("region-id")
                        with ui.element("div").classes("region-datos"):
                            for k, v in datos:
                                with ui.element("span"):
                                    ui.label(k).classes("rk")
                                    ui.label(v).classes("rv")
            p = S.params_usados
            grandes = [g for g in r.descartadas
                       if p is not None and g["area_pct"] >= p.area_min_pct * 0.5]
            if grandes:
                ui.label("Descartadas: " + ", ".join(
                    f"#{g['id']} ({g['area_pct']:.1f}%, {g['motivo']})" for g in grandes)
                ).classes("descartadas")

    # ------------------------------------------------------------------ ajustes
    def marcar_sucio() -> None:
        W["aviso"].set_visibility(True)

    @ui.refreshable
    def controles() -> None:
        for spec in SECCIONES[S.seccion]:
            tipo, nombre, etiqueta = spec[0], spec[1], spec[2]
            with ui.element("div").classes("ctl"):
                if tipo == "slider":
                    _, _, _, minimo, maximo, paso = spec
                    entero = isinstance(getattr(defaults, nombre), int)
                    with ui.element("div").classes("ctl-fila"):
                        ui.label(etiqueta).classes("ctl-label")
                        valor = ui.label(fmt(S.valores[nombre], entero)).classes("ctl-valor")

                    def al_mover(e, nombre=nombre, entero=entero, valor=valor) -> None:
                        v = int(round(e.value)) if entero else round(float(e.value), 4)
                        S.valores[nombre] = v
                        valor.set_text(fmt(v, entero))
                        marcar_sucio()

                    ui.slider(min=minimo, max=maximo, step=paso, value=S.valores[nombre],
                              on_change=al_mover).props(
                        "color=grey-10 inner-track-color=blue-grey-1 selection-color=grey-10 "
                        "thumb-color=grey-10 track-size=4px thumb-size=18px")
                    with ui.element("div").classes("ctl-rango"):
                        ui.label(fmt(minimo, entero))
                        ui.label(fmt(maximo, entero))
                elif tipo == "select":
                    ui.label(etiqueta).classes("ctl-label q-mb-xs")

                    def al_elegir(e, nombre=nombre) -> None:
                        S.valores[nombre] = e.value
                        marcar_sucio()

                    ui.select(spec[3], value=S.valores[nombre], on_change=al_elegir).props(
                        "outlined dense options-dense bg-color=white").classes("w-full")
                else:  # switch
                    def al_conmutar(e, nombre=nombre) -> None:
                        S.valores[nombre] = bool(e.value)
                        marcar_sucio()

                    ui.switch(etiqueta, value=bool(S.valores[nombre]),
                              on_change=al_conmutar).props("color=grey-10 keep-color dark")

    def cambiar_seccion(valor: str) -> None:
        S.seccion = valor
        controles.refresh()

    def cambiar_pestana(valor: str) -> None:
        S.pestana = valor
        vista_central.refresh()
        if valor in SECCIONES and valor != S.seccion:
            W["sel_seccion"].set_value(valor)      # mantiene "Ajustes" alineado con la pestaña

    # ------------------------------------------------------------------ acciones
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
            W["aviso"].set_visibility(False)
            vista_central.refresh()
            vista_metricas.refresh()
            vista_resumen.refresh()
            vista_regiones.refresh()
        except Exception as ex:  # noqa: BLE001
            ui.notify(f"No se pudo analizar la imagen: {ex}", type="negative")
        finally:
            S.ocupado = False
            W["loader"].set_visibility(False)

    async def cargar(nombre: str) -> None:
        bgr = S.subidas.get(nombre)
        if bgr is None:
            bgr = cv2.imread(str(DIR_IMAGENES / nombre))
        if bgr is None:
            ui.notify(f"No se pudo leer {nombre}", type="negative")
            return
        S.nombre, S.bgr = nombre, bgr
        await analizar()

    async def al_cambiar_imagen(e) -> None:
        if e.value:
            await cargar(e.value)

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
        combo = W["combo"]
        anterior = combo.value
        combo.options = imagenes_repo() + [n for n in S.subidas if n not in imagenes_repo()]
        combo.update()
        if anterior == nombre:
            await cargar(nombre)
        else:
            combo.value = nombre                       # dispara al_cambiar_imagen

    async def restablecer() -> None:
        S.valores = Parametros().a_dict()
        controles.refresh()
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
        "indeterminate color=white track-color=transparent").classes("pdi-loader")
    W["loader"].set_visibility(False)

    with ui.element("header").classes("pdi-header"):
        with ui.element("div"):
            ui.label("Segmentación de tiraderos de basura clandestinos").classes("pdi-title")
            ui.label("Procesamiento Digital de Imágenes · 4BM2 · ESCOM-IPN").classes("pdi-sub")
        ui.label("Equipo 3").classes("pdi-team")

    with ui.element("div").classes("pdi-body"):
        # ---- columna izquierda
        with ui.element("aside").classes("pdi-side"):
            with ui.element("section").classes("pdi-panel"):
                ui.label("Imagen de entrada").classes("panel-title")
                opciones = imagenes_repo()
                W["combo"] = ui.select(opciones, value=opciones[0] if opciones else None,
                                       on_change=al_cambiar_imagen).props(
                    "outlined dense options-dense bg-color=white").classes("w-full")
                W["subir"] = ui.upload(on_upload=al_subir, auto_upload=True, max_files=1).props(
                    'accept="image/*"').classes("hidden")
                ui.button("Elegir otra imagen", icon="file_upload",
                          on_click=lambda: W["subir"].run_method("pickFiles")).props(
                    "unelevated no-caps color=grey-10").classes("w-full q-mt-sm")

            with ui.element("section").classes("pdi-panel ajustes"):
                ui.label("Ajustes").classes("panel-title")
                W["sel_seccion"] = ui.select(list(SECCIONES), value=S.seccion,
                                             on_change=lambda e: cambiar_seccion(e.value)).props(
                    "outlined dense options-dense bg-color=white").classes("w-full")
                with ui.element("div").classes("ajustes-scroll"):
                    controles()
                W["aviso"] = ui.element("div").classes("aviso")
                with W["aviso"]:
                    ui.icon("edit", size="16px")
                    ui.label("Hay cambios sin aplicar")
                W["aviso"].set_visibility(False)
                with ui.element("div").classes("acciones"):
                    ui.button("Restaurar", icon="restart_alt", on_click=restablecer).props(
                        "flat no-caps color=white")
                    ui.button("Analizar", icon="play_arrow", on_click=analizar).props(
                        "unelevated no-caps color=white text-color=primary")

            with ui.element("section").classes("pdi-panel"):
                ui.label("Herramientas").classes("panel-title")
                ui.button("Anotar máscara de referencia", icon="draw",
                          on_click=abrir_anotador).props("outline no-caps color=white").classes(
                    "w-full")
                ui.button("Guardar resultados", icon="save", on_click=guardar).props(
                    "outline no-caps color=white").classes("w-full q-mt-sm")

        # ---- pestañas
        with ui.element("nav").classes("pdi-nav"):
            with ui.tabs(value=S.pestana, on_change=lambda e: cambiar_pestana(e.value)).props(
                    "active-bg-color=white active-color=primary indicator-color=transparent "
                    "no-caps align=left mobile-arrows").classes("pdi-tabs"):
                for nombre in PESTANAS:
                    ui.tab(nombre, label=nombre)

        # ---- centro
        with ui.element("main").classes("pdi-main"):
            vista_central()
            vista_metricas()

        # ---- columna derecha
        with ui.element("aside").classes("pdi-right"):
            vista_resumen()
            vista_regiones()

    async def inicializar() -> None:
        if W["combo"].value:
            await cargar(W["combo"].value)
        else:
            ui.notify("No hay imágenes en la carpeta Imagenes/. Usa «Elegir otra imagen».",
                      type="info")

    ui.timer(0.2, inicializar, once=True)


if __name__ in {"__main__", "__mp_main__"}:
    ui.run(title="Segmentación de tiraderos de basura clandestinos", favicon="🗑️",
           reload=False, port=8080)
