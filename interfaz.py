from __future__ import annotations

import csv
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2
import matplotlib
import numpy as np

matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from PIL import Image, ImageTk  # noqa: E402

from pipeline import Parametros, procesar  # noqa: E402

BASE = Path(__file__).resolve().parent
DIR_IMAGENES = BASE / "Imagenes"
DIR_MASCARAS = BASE / "Mascaras"
DIR_RESULTADOS = BASE / "Resultados"
EXTENSIONES = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")

# Qué etapas se muestran en cada pestaña
PESTANAS = {
    "Punto a punto": ["1 Original", "1 Escala de grises", "2 Gamma + CLAHE", "__HIST__"],
    "Espacial": ["3 Filtro", "3 Magnitud Sobel", "3 Bordes Canny", "3 Densidad de bordes",
                 "3 Desv. estandar local", "3 Coherencia de orientacion"],
    "Frecuencial": ["4 Espectro de Fourier", "4 Filtro pasa-banda H(u,v)",
                    "4 Imagen pasa-banda", "4 Energia de banda media"],
    "Color": ["1 Original", "5 Saturacion HSV", "5 Vegetacion ExG", "5 Rasgo de color"],
    "Segmentación": ["6 Rasgo de textura", "6 Mapa de rasgos fusionado", "6 Umbral de Otsu"],
    "Morfología": ["6 Umbral de Otsu", "7 Apertura", "7 Cierre", "7 Relleno de huecos",
                   "8 Componentes conexas", "8 Mascara final"],
    "Resultado": ["9 Resultado"],
}


def buscar_mascara(ruta_imagen: Path) -> Path:
    return DIR_MASCARAS / f"{ruta_imagen.stem}_mask.png"


# ======================================================================================
# Ventana para anotar la máscara de referencia (ground truth)
# ======================================================================================
class Anotador(tk.Toplevel):
    """Clic izquierdo: agrega vértice | Clic derecho o Enter: cierra el polígono |
    Ctrl+Z: deshace | Botón Guardar: escribe Mascaras/<imagen>_mask.png"""

    MAX_LADO = 1000

    def __init__(self, master, ruta: Path, al_guardar=None):
        super().__init__(master)
        self.title(f"Anotar máscara de referencia - {ruta.name}")
        self.ruta = ruta
        self.al_guardar = al_guardar
        self.bgr = cv2.imread(str(ruta))
        h, w = self.bgr.shape[:2]
        self.escala = min(1.0, self.MAX_LADO / max(h, w))
        self.mascara = np.zeros((h, w), np.uint8)
        existente = buscar_mascara(ruta)
        if existente.exists():
            m = cv2.imread(str(existente), cv2.IMREAD_GRAYSCALE)
            if m is not None and m.shape == (h, w):
                self.mascara = m
        self.puntos: list[tuple[int, int]] = []

        barra = ttk.Frame(self)
        barra.pack(fill="x")
        ttk.Label(barra, text="Clic izq: vértice · Clic der/Enter: cerrar polígono · "
                              "Ctrl+Z: deshacer vértice").pack(side="left", padx=6)
        ttk.Button(barra, text="Guardar", command=self.guardar).pack(side="right", padx=4)
        ttk.Button(barra, text="Borrar todo", command=self.borrar).pack(side="right", padx=4)
        self.modo = tk.StringVar(value="agregar")
        ttk.Radiobutton(barra, text="Agregar", variable=self.modo,
                        value="agregar").pack(side="right")
        ttk.Radiobutton(barra, text="Quitar", variable=self.modo,
                        value="quitar").pack(side="right")

        self.canvas = tk.Canvas(self, width=int(w * self.escala), height=int(h * self.escala),
                                cursor="crosshair")
        self.canvas.pack()
        self.canvas.bind("<Button-1>", self.clic)
        self.canvas.bind("<Button-3>", lambda e: self.cerrar_poligono())
        self.bind("<Return>", lambda e: self.cerrar_poligono())
        self.bind("<Control-z>", lambda e: self.deshacer())
        self.redibujar()

    def clic(self, e):
        self.puntos.append((int(e.x / self.escala), int(e.y / self.escala)))
        self.redibujar()

    def deshacer(self):
        if self.puntos:
            self.puntos.pop()
            self.redibujar()

    def cerrar_poligono(self):
        if len(self.puntos) >= 3:
            valor = 255 if self.modo.get() == "agregar" else 0
            cv2.fillPoly(self.mascara, [np.array(self.puntos, np.int32)], valor)
        self.puntos = []
        self.redibujar()

    def borrar(self):
        self.mascara[:] = 0
        self.puntos = []
        self.redibujar()

    def redibujar(self):
        vista = self.bgr.copy()
        capa = vista.copy()
        capa[self.mascara > 0] = (255, 0, 255)
        vista = cv2.addWeighted(vista, 0.6, capa, 0.4, 0)
        if self.puntos:
            pts = np.array(self.puntos, np.int32)
            cv2.polylines(vista, [pts], False, (0, 255, 255), max(2, int(2 / self.escala)))
            for p in self.puntos:
                cv2.circle(vista, p, max(3, int(4 / self.escala)), (0, 0, 255), -1)
        vista = cv2.resize(vista, None, fx=self.escala, fy=self.escala)
        self.foto = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(vista, cv2.COLOR_BGR2RGB)))
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor="nw", image=self.foto)

    def guardar(self):
        self.cerrar_poligono()
        DIR_MASCARAS.mkdir(exist_ok=True)
        destino = buscar_mascara(self.ruta)
        cv2.imwrite(str(destino), self.mascara)
        messagebox.showinfo("Máscara guardada", f"Se guardó {destino.name}", parent=self)
        if self.al_guardar:
            self.al_guardar()


# ======================================================================================
# Ventana principal
# ======================================================================================
class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Proyecto Final")
        self.geometry("1440x900")
        self.minsize(1120, 740)
        self.ruta: Path | None = None
        self.bgr: np.ndarray | None = None
        self.resultado = None
        self.vars: dict[str, tk.Variable] = {}
        self._construir()
        primeras = self._imagenes_repo()
        if primeras:
            self.combo.set(primeras[0].name)
            self.cargar(primeras[0])

    # construcción
    def _imagenes_repo(self) -> list[Path]:
        if not DIR_IMAGENES.exists():
            return []
        return sorted(p for p in DIR_IMAGENES.iterdir() if p.suffix.lower() in EXTENSIONES)

    def _construir(self):
        estilo = ttk.Style(self)
        try:
            estilo.theme_use("clam")
        except tk.TclError:
            pass
        fondo = "#eef3f8"
        panel = "#ffffff"
        texto = "#172b43"
        tenue = "#64748b"
        estilo.configure(".", font=("Segoe UI", 9))
        estilo.configure("TFrame", background=fondo)
        estilo.configure("TLabel", background=fondo, foreground=texto)
        estilo.configure(
            "TLabelframe", background=panel, bordercolor="#dbe4ee", relief="solid"
        )
        estilo.configure(
            "TLabelframe.Label", background=panel, foreground="#334155",
            font=("Segoe UI", 9, "bold")
        )
        estilo.configure("Card.TFrame", background=panel)
        estilo.configure("MetricName.TLabel", background=panel, foreground=tenue,
                         font=("Segoe UI", 8, "bold"))
        estilo.configure("MetricValue.TLabel", background=panel, foreground=texto,
                         font=("Segoe UI", 13, "bold"))
        estilo.configure("Section.TLabel", font=("Segoe UI", 9, "bold"), foreground="#2563eb")
        estilo.configure("TButton", padding=(9, 7))
        estilo.configure(
            "Accent.TButton", padding=(10, 10), background="#167d8d", foreground="#ffffff",
            font=("Segoe UI", 10, "bold")
        )
        estilo.map(
            "Accent.TButton",
            background=[("active", "#126777"), ("pressed", "#0f5967")],
        )
        estilo.configure("TNotebook", background=fondo, borderwidth=0)
        estilo.configure(
            "TNotebook.Tab", padding=(13, 8), font=("Segoe UI", 9, "bold")
        )
        estilo.map(
            "TNotebook.Tab",
            background=[("selected", panel), ("!selected", "#e1e9f1")],
            foreground=[("selected", "#126777"), ("!selected", "#52647a")],
        )
        self.configure(background=fondo)

        encabezado = tk.Frame(self, bg="#142b45", height=96)
        encabezado.pack(fill="x")
        encabezado.pack_propagate(False)
        tk.Frame(encabezado, width=5, bg="#2dd4bf").pack(side="left", fill="y")
        titulo = tk.Frame(encabezado, bg="#142b45")
        titulo.pack(side="left", fill="both", expand=True, padx=(20, 0), pady=15)
        tk.Label(
            titulo, text="Segmentacion de tiraderos de basura clandestinos", bg="#142b45", fg="#f8fafc",
            font=("Segoe UI", 19, "bold")
        ).pack(anchor="w")
        tk.Label(
            encabezado, text="Equipo 3", bg="#203d5c", fg="#99f6e4",
            font=("Segoe UI", 10, "bold"), padx=15, pady=8
        ).pack(side="right", padx=24)

        contenido = ttk.Frame(self, padding=(20, 16, 20, 18))
        contenido.pack(fill="both", expand=True)
        izq = ttk.Frame(contenido, padding=(0, 0, 15, 0), width=318)
        izq.pack(side="left", fill="y")
        izq.pack_propagate(False)
        der = ttk.Frame(contenido)
        der.pack(side="left", fill="both", expand=True)

        # archivo
        caja = ttk.LabelFrame(izq, text="IMAGEN DE ENTRADA", padding=10)
        caja.pack(fill="x")
        self.combo = ttk.Combobox(caja, state="readonly", width=24,
                                  values=[p.name for p in self._imagenes_repo()])
        self.combo.pack(fill="x", pady=(0, 6))
        self.combo.bind("<<ComboboxSelected>>",
                        lambda e: self.cargar(DIR_IMAGENES / self.combo.get()))
        ttk.Button(caja, text="Elegir otra imagen…", command=self.abrir).pack(fill="x")

        ttk.Button(
            izq, text="▶  Analizar imagen", command=self.procesar, style="Accent.TButton"
        ).pack(fill="x", pady=(9, 5))
        self.boton_parametros = ttk.Button(
            izq, text="Mostrar parámetros avanzados", command=self.alternar_parametros
        )
        self.boton_parametros.pack(fill="x")

        # Parámetros avanzados (plegables y con scroll)
        contenedor = ttk.LabelFrame(izq, text="AJUSTES", padding=6)
        self.contenedor_parametros = contenedor
        lienzo = tk.Canvas(
            contenedor, width=275, highlightthickness=0, background=fondo
        )
        scroll = ttk.Scrollbar(contenedor, orient="vertical", command=lienzo.yview)
        marco = ttk.Frame(lienzo)
        marco.bind("<Configure>", lambda e: lienzo.configure(scrollregion=lienzo.bbox("all")))
        ventana_parametros = lienzo.create_window((0, 0), window=marco, anchor="nw")
        lienzo.configure(yscrollcommand=scroll.set)
        lienzo.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")
        lienzo.bind(
            "<Configure>",
            lambda e: lienzo.itemconfigure(ventana_parametros, width=e.width),
        )

        def desplazar_parametros(e):
            widget = self.winfo_containing(e.x_root, e.y_root)
            while widget is not None:
                if widget == marco:
                    lienzo.yview_scroll(-int(e.delta / 120), "units")
                    return "break"
                widget = widget.master
            return None

        self.bind_all("<MouseWheel>", desplazar_parametros)

        d = Parametros()

        def seccion(t):
            ttk.Separator(marco).pack(fill="x", pady=(10, 5))
            ttk.Label(marco, text=t, style="Section.TLabel").pack(anchor="w", pady=(0, 3))

        def deslizador(nombre, etiqueta, desde, hasta, paso, entero=False):
            fila = ttk.Frame(marco)
            fila.pack(fill="x", pady=2)
            var = tk.IntVar(value=getattr(d, nombre)) if entero else \
                tk.DoubleVar(value=getattr(d, nombre))
            self.vars[nombre] = var
            lbl_val = ttk.Label(fila, width=6)
            ttk.Label(fila, text=etiqueta).pack(anchor="w")

            def actualizar(*_):
                v = var.get()
                lbl_val.configure(text=f"{v:.0f}" if entero else f"{v:.2f}")

            esc = ttk.Scale(fila, from_=desde, to=hasta, variable=var, orient="horizontal",
                            command=lambda v: var.set(round(float(v) / paso) * paso))
            esc.pack(side="left", fill="x", expand=True)
            lbl_val.pack(side="right")
            var.trace_add("write", actualizar)
            actualizar()

        def casilla(nombre, etiqueta):
            var = tk.BooleanVar(value=getattr(d, nombre))
            self.vars[nombre] = var
            ttk.Checkbutton(marco, text=etiqueta, variable=var).pack(anchor="w")

        seccion("Punto a punto")
        deslizador("gamma", "Gamma", 0.3, 2.5, 0.05)
        deslizador("clahe_clip", "CLAHE: límite de contraste", 0.5, 6, 0.1)
        deslizador("clahe_grid", "CLAHE: rejilla", 2, 16, 1, True)

        seccion("Espacial")
        ttk.Label(marco, text="Filtro de ruido").pack(anchor="w")
        var_f = tk.StringVar(value=d.filtro_ruido)
        self.vars["filtro_ruido"] = var_f
        ttk.Combobox(marco, textvariable=var_f, state="readonly",
                     values=["mediana", "bilateral", "gaussiano", "ninguno"]).pack(fill="x")
        deslizador("k_ruido", "Tamaño del kernel de ruido", 3, 15, 2, True)
        deslizador("canny_bajo", "Canny: umbral bajo", 10, 200, 5, True)
        deslizador("canny_alto", "Canny: umbral alto", 50, 300, 5, True)
        deslizador("ventana_textura", "Ventana de textura (px)", 9, 61, 2, True)

        seccion("Frecuencial (pasa-banda gaussiano)")
        deslizador("d_bajo", "D bajo (corta iluminación)", 1, 30, 1)
        deslizador("d_alto", "D alto (corta grano fino)", 15, 150, 1)

        seccion("Color")
        casilla("usar_color", "Usar color (si la foto lo tiene)")
        deslizador("peso_color", "Peso del color", 0, 0.8, 0.05)

        seccion("Segmentación")
        casilla("usar_prior_suelo", "Dar más peso a la zona del suelo")
        deslizador("suelo_inicio", "Inicio del suelo (fracción de altura)", 0, 0.7, 0.05)
        deslizador("ajuste_otsu", "Ajuste del umbral de Otsu", 0.6, 1.6, 0.05)

        seccion("Morfología y regiones")
        deslizador("k_apertura", "Apertura: tamaño de elipse", 1, 31, 2, True)
        deslizador("k_cierre", "Cierre: tamaño de elipse", 1, 61, 2, True)
        deslizador("area_min_pct", "Área mínima por región (%)", 0, 10, 0.1)
        deslizador("aspecto_max", "Relación de aspecto máxima", 2, 20, 0.5)

        # acciones
        acciones = ttk.LabelFrame(izq, text="HERRAMIENTAS", padding=8)
        acciones.pack(side="bottom", fill="x", pady=(8, 0))
        ttk.Button(acciones, text="Anotar máscara de referencia",
                   command=self.anotar).pack(fill="x")
        ttk.Button(acciones, text="Guardar resultados",
                   command=self.guardar).pack(fill="x", pady=(5, 0))
        ttk.Button(acciones, text="Restaurar valores",
                   command=self.restablecer).pack(fill="x", pady=(5, 0))
        self.acciones = acciones

        # reporte de texto
        reporte = ttk.LabelFrame(der, text="Resumen del analisis", padding=6)
        reporte.pack(side="bottom", fill="x", pady=(10, 0))
        barra_vertical = ttk.Scrollbar(reporte, orient="vertical")
        barra_horizontal = ttk.Scrollbar(reporte, orient="horizontal")
        self.texto = tk.Text(
            reporte, height=7, font=("Consolas", 9), wrap="none",
            background="#ffffff", foreground=texto, insertbackground=texto,
            relief="flat", padx=8, pady=6,
            yscrollcommand=barra_vertical.set, xscrollcommand=barra_horizontal.set,
        )
        barra_vertical.configure(command=self.texto.yview)
        barra_horizontal.configure(command=self.texto.xview)
        barra_vertical.pack(side="right", fill="y")
        barra_horizontal.pack(side="bottom", fill="x")
        self.texto.pack(side="left", fill="both", expand=True)

        metricas = ttk.Frame(der)
        metricas.pack(side="top", fill="x", pady=(0, 9))
        self.metricas_ui: dict[str, tk.StringVar] = {}
        for clave, etiqueta in (
            ("imagen", "IMAGEN"),
            ("tipo", "TIPO"),
            ("area", "ÁREA DETECTADA"),
            ("nivel", "NIVEL"),
        ):
            tarjeta = ttk.Frame(metricas, style="Card.TFrame", padding=(12, 8))
            tarjeta.pack(side="left", fill="x", expand=True, padx=(0, 8))
            ttk.Label(tarjeta, text=etiqueta, style="MetricName.TLabel").pack(anchor="w")
            valor = tk.StringVar(value="—")
            ttk.Label(
                tarjeta, textvariable=valor, style="MetricValue.TLabel"
            ).pack(anchor="w", pady=(3, 0))
            self.metricas_ui[clave] = valor

        # pestañas con figuras
        self.nb = ttk.Notebook(der)
        self.nb.pack(fill="both", expand=True)
        self.figuras: dict[str, tuple[Figure, FigureCanvasTkAgg]] = {}
        for nombre in PESTANAS:
            marco_p = ttk.Frame(self.nb)
            self.nb.add(marco_p, text=nombre)
            fig = Figure(figsize=(9, 6), dpi=90)
            canvas = FigureCanvasTkAgg(fig, master=marco_p)
            canvas.get_tk_widget().pack(fill="both", expand=True)
            self.figuras[nombre] = (fig, canvas)

    def alternar_parametros(self):
        if self.contenedor_parametros.winfo_manager():
            self.contenedor_parametros.pack_forget()
            self.boton_parametros.configure(text="Mostrar parámetros avanzados")
        else:
            self.contenedor_parametros.pack(
                fill="both", expand=True, pady=6, before=self.acciones
            )
            self.boton_parametros.configure(text="Ocultar parámetros avanzados")

    # acciones
    def parametros(self) -> Parametros:
        p = Parametros()
        for k, v in self.vars.items():
            val = v.get()
            actual = getattr(p, k)
            if isinstance(actual, bool):
                val = bool(val)
            elif isinstance(actual, int):
                val = int(round(val))
            setattr(p, k, val)
        return p

    def restablecer(self):
        d = Parametros()
        for k, v in self.vars.items():
            v.set(getattr(d, k))
        self.procesar()

    def abrir(self):
        ruta = filedialog.askopenfilename(
            title="Abrir imagen",
            filetypes=[("Imágenes", " ".join(f"*{e}" for e in EXTENSIONES)), ("Todos", "*.*")])
        if ruta:
            self.cargar(Path(ruta))

    def cargar(self, ruta: Path):
        bgr = cv2.imread(str(ruta))
        if bgr is None:
            messagebox.showerror("Error", f"No se pudo leer {ruta}")
            return
        self.ruta, self.bgr = ruta, bgr
        self.title(f"Segmentación de tiraderos de basura clandestinos - {ruta.name}")
        self.procesar()

    def procesar(self):
        if self.bgr is None:
            return
        self.config(cursor="watch")
        self.update_idletasks()
        try:
            ref = None
            mpath = buscar_mascara(self.ruta)
            if mpath.exists():
                ref = cv2.imread(str(mpath), cv2.IMREAD_GRAYSCALE)
            self.resultado = procesar(self.bgr, self.parametros(), ref)
            self.dibujar()
            self.reportar()
        finally:
            self.config(cursor="")

    def anotar(self):
        if self.ruta is None:
            return
        Anotador(self, self.ruta, al_guardar=self.procesar)

    # dibujo
    def _etapa(self, clave: str):
        E = self.resultado.etapas
        if clave in E:
            return clave, E[clave]
        for k in E:  # coincidencia por prefijo (p. ej. "3 Filtro mediana")
            if k.startswith(clave):
                return k, E[k]
        return None, None

    def dibujar(self):
        r = self.resultado
        for nombre, claves in PESTANAS.items():
            fig, canvas = self.figuras[nombre]
            fig.clear()
            elementos = []
            for c in claves:
                if c == "__HIST__":
                    elementos.append(("__HIST__", None))
                else:
                    t, img = self._etapa(c)
                    if img is not None:
                        elementos.append((t, img))
            if nombre == "Color" and not r.es_color:
                fig.text(0.5, 0.5, "La imagen está en blanco y negro:\n"
                                   "la etapa de color no aplica y se omite.",
                         ha="center", va="center", fontsize=13)
                canvas.draw()
                continue
            n = len(elementos)
            cols = 1 if n == 1 else (2 if n <= 4 else 3)
            filas = int(np.ceil(n / cols))
            for i, (t, img) in enumerate(elementos, 1):
                ax = fig.add_subplot(filas, cols, i)
                if t == "__HIST__":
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
                    if "Fourier" in t or "H(u,v)" in t or "Energia" in t or "Mapa" in t \
                            or "Rasgo" in t or "Densidad" in t or "Coherencia" in t:
                        cmap = "inferno"
                ax.imshow(img, cmap=cmap)
                ax.set_title(t[2:], fontsize=9)
                ax.axis("off")
            fig.tight_layout()
            canvas.draw()

    def reportar(self):
        r = self.resultado
        p = self.parametros()
        t = self.texto
        t.delete("1.0", "end")
        nivel = ("SIN TIRADERO" if r.porcentaje_area < 2 else
                 "BAJO" if r.porcentaje_area < 10 else
                 "MEDIO" if r.porcentaje_area < 25 else "ALTO")
        nombre_imagen = self.ruta.name
        if len(nombre_imagen) > 22:
            nombre_imagen = nombre_imagen[:19] + "..."
        self.metricas_ui["imagen"].set(nombre_imagen)
        self.metricas_ui["tipo"].set("Color" if r.es_color else "Blanco y negro")
        self.metricas_ui["area"].set(f"{r.porcentaje_area:.2f} %")
        self.metricas_ui["nivel"].set(nivel)
        t.insert("end", f"Imagen: {self.ruta.name}   |   tipo: "
                        f"{'color' if r.es_color else 'blanco y negro'}   |   "
                        f"umbral Otsu ajustado: {r.umbral_otsu:.1f}   |   "
                        f"área con residuos: {r.porcentaje_area:.2f} %   |   nivel: {nivel}\n")
        if r.metricas:
            m = r.metricas
            t.insert("end", "Contra máscara de referencia ->  " +
                     "  ".join(f"{k}: {v:.3f}" for k, v in m.items()) +
                     ("   (cumple hipótesis IoU ≥ 0.60)" if m["IoU"] >= 0.60 else
                      "   (no alcanza IoU ≥ 0.60)") + "\n")
        else:
            t.insert("end", "Sin máscara de referencia: usa 'Anotar máscara de referencia' "
                            "para calcular IoU y Dice.\n")
        t.insert("end", "\nRegiones aceptadas:\n")
        t.insert("end", f"{'id':>3} {'área%':>6} {'circ':>5} {'solid':>5} {'aspec':>5} "
                        f"{'contr':>6} {'energ':>6} {'homog':>6} {'entrop':>6}\n")
        for g in r.regiones:
            t.insert("end", f"{g['id']:>3} {g['area_pct']:>6.2f} {g['circularidad']:>5.2f} "
                            f"{g['solidez']:>5.2f} {g['aspecto']:>5.2f} "
                            f"{g.get('contraste', 0):>6.1f} {g.get('energia', 0):>6.3f} "
                            f"{g.get('homogeneidad', 0):>6.3f} {g.get('entropia', 0):>6.2f}\n")
        grandes = [g for g in r.descartadas if g["area_pct"] >= p.area_min_pct * 0.5]
        if grandes:
            t.insert("end", "Regiones descartadas: " + ", ".join(
                f"#{g['id']} ({g['area_pct']:.1f}%, {g['motivo']})" for g in grandes) + "\n")

    # guardar
    def guardar(self):
        if self.resultado is None:
            return
        r = self.resultado
        DIR_RESULTADOS.mkdir(exist_ok=True)
        base = DIR_RESULTADOS / self.ruta.stem
        cv2.imwrite(f"{base}_mascara.png", r.mascara)
        cv2.imwrite(f"{base}_resultado.png", r.superpuesta)
        for nombre, (fig, _) in self.figuras.items():
            fig.savefig(f"{base}_{nombre.replace(' ', '_').lower()}.png", dpi=110)
        with open(f"{base}_regiones.csv", "w", newline="", encoding="utf-8") as f:
            campos = ["id", "area", "area_pct", "perimetro", "circularidad", "solidez",
                      "aspecto", "contraste", "energia", "homogeneidad", "correlacion",
                      "entropia"]
            w = csv.DictWriter(f, fieldnames=campos, extrasaction="ignore")
            w.writeheader()
            w.writerows(r.regiones)
        messagebox.showinfo("Resultados guardados", f"Se guardaron en {DIR_RESULTADOS.name}/")


if __name__ == "__main__":
    App().mainloop()