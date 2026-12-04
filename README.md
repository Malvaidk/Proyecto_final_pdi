# Cómo correr el proyecto en Visual Studio Code

1. Descomprime la carpeta y ábrela en VS Code: **Archivo → Abrir carpeta… → Proyecto_final_pdi**.
2. Abre una terminal: **Terminal → Nueva terminal**.
3. Crea y activa un entorno virtual:
   - Windows:
     ```
     python -m venv .venv
     .venv\Scripts\activate
     ```
     Si PowerShell no te deja activarlo, ejecuta una vez:
     `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`
   - macOS / Linux:
     ```
     python3 -m venv .venv
     source .venv/bin/activate
     ```
4. Instala las dependencias:
   ```
   pip install -r requirements.txt
   ```
5. En VS Code elige el intérprete del entorno: **Ctrl+Shift+P → Python: Select Interpreter → .venv**.
6. Corre la interfaz:
   ```
   python interfaz_web.py
   ```
   Se abre en el navegador en http://localhost:8080 (si no se abre solo, copia esa dirección).
   Para detenerla: **Ctrl+C** en la terminal.

También puedes usar el botón **Ejecutar y depurar** (F5) y elegir:
- *Interfaz web (navegador)* → `interfaz_web.py`
- *Interfaz de escritorio (Tkinter)* → `interfaz.py`
- *Evaluar todas las imágenes* → `evaluar.py`

Requisitos: Python 3.10 o más reciente y la extensión **Python** de Microsoft en VS Code.
Las imágenes de prueba están en `Imagenes/`; las máscaras que anotes se guardan en `Mascaras/` y los resultados en `Resultados/`.
