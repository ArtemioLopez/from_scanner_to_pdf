"""
app.py - Backend Flask para Precision PDF Utility
Ejecutar con: python app.py
Luego abrir en el navegador: http://localhost:5000
"""

import os
import sys
import json
import shutil
import tempfile
import threading
from pathlib import Path
from flask import Flask, request, jsonify, send_file, render_template_string

app = Flask(__name__)

# ── Estado global del procesamiento ──────────────────────────────
processing_state = {
    "running": False,
    "progress": 0,
    "total": 0,
    "current_file": "",
    "log": [],
    "done": False,
    "error": None,
    "output_path": None,
}
state_lock = threading.Lock()

# ── Rutas de herramientas ─────────────────────────────────────────
TESSERACT_PATH = r"C:\Program Files\Tesseract-OCR"
POPPLER_PATH   = r"C:\poppler\Library\bin"

os.environ["PATH"] = TESSERACT_PATH + os.pathsep + POPPLER_PATH + os.pathsep + os.environ.get("PATH", "")
os.environ["TESSDATA_PREFIX"] = TESSERACT_PATH + r"\tessdata"


# ── Función de procesamiento (corre en hilo separado) ─────────────
def run_processing(carpeta_str, salida_str, dpi, idioma, orientacion, hacer_ocr):
    global processing_state

    def log(msg, tipo="info"):
        with state_lock:
            processing_state["log"].append({"msg": msg, "tipo": tipo})

    try:
        import ocrmypdf
        from pypdf import PdfWriter, PdfReader

        carpeta = Path(carpeta_str)
        salida  = Path(salida_str)
        archivos = sorted(carpeta.glob("*.pdf"))

        if not archivos:
            with state_lock:
                processing_state["error"] = f"No se encontraron PDFs en: {carpeta}"
                processing_state["running"] = False
            return

        with state_lock:
            processing_state["total"] = len(archivos)

        log(f"Encontrados {len(archivos)} archivos PDF")
        log(f"Idioma OCR: {idioma} | DPI: {dpi} | Orientación: {orientacion}")

        tmp_dir = Path(tempfile.mkdtemp(prefix="ocr_tmp_"))
        procesados = []

        for idx, pdf_path in enumerate(archivos, 1):
            with state_lock:
                processing_state["progress"] = idx
                processing_state["current_file"] = pdf_path.name

            log(f"[{idx}/{len(archivos)}] {pdf_path.name}")
            salida_tmp = tmp_dir / f"{idx:04d}_{pdf_path.stem}.pdf"

            try:
                if hacer_ocr:
                    ocrmypdf.ocr(
                        str(pdf_path),
                        str(salida_tmp),
                        language=[idioma],
                        rotate_pages=True,
                        rotate_pages_threshold=3.0,
                        deskew=True,
                        optimize=1,
                        progress_bar=False,
                        skip_text=True,
                    )
                    log(f"  ✓ OCR aplicado", "ok")
                else:
                    shutil.copy(str(pdf_path), str(salida_tmp))
                    log(f"  ✓ Copiado sin OCR", "ok")

                # Forzar orientación si se pidió
                if orientacion in ("landscape", "portrait"):
                    reader = PdfReader(str(salida_tmp))
                    writer = PdfWriter()
                    for pagina in reader.pages:
                        ancho = float(pagina.mediabox.width)
                        alto  = float(pagina.mediabox.height)
                        if orientacion == "landscape" and alto > ancho:
                            pagina.rotate(90)
                        elif orientacion == "portrait" and ancho > alto:
                            pagina.rotate(90)
                        writer.add_page(pagina)
                    with open(salida_tmp, "wb") as f:
                        writer.write(f)

                procesados.append(salida_tmp)

            except ocrmypdf.exceptions.PriorOcrFoundError:
                shutil.copy(str(pdf_path), str(salida_tmp))
                procesados.append(salida_tmp)
                log(f"  ✓ Ya tenía texto, copiado", "ok")
            except Exception as e:
                log(f"  ✗ Error: {e}", "error")
                continue

        if not procesados:
            with state_lock:
                processing_state["error"] = "No se procesó ningún archivo."
                processing_state["running"] = False
            shutil.rmtree(tmp_dir, ignore_errors=True)
            return

        log(f"Uniendo {len(procesados)} PDFs...")
        writer = PdfWriter()
        for pdf_tmp in procesados:
            try:
                reader = PdfReader(str(pdf_tmp))
                for pagina in reader.pages:
                    writer.add_page(pagina)
            except Exception as e:
                log(f"  ⚠ No se pudo incluir {pdf_tmp.name}: {e}", "warn")

        if salida.suffix.lower() != ".pdf":
            salida = salida.with_suffix(".pdf")

        salida.parent.mkdir(parents=True, exist_ok=True)
        with open(salida, "wb") as f:
            writer.write(f)

        shutil.rmtree(tmp_dir, ignore_errors=True)

        with state_lock:
            processing_state["done"] = True
            processing_state["running"] = False
            processing_state["output_path"] = str(salida)

        log(f"✅ ¡Listo! PDF guardado en: {salida}", "ok")

    except Exception as e:
        with state_lock:
            processing_state["error"] = str(e)
            processing_state["running"] = False
        log(f"Error fatal: {e}", "error")


# ── Rutas Flask ───────────────────────────────────────────────────

@app.route("/")
def index():
    with open(Path(__file__).parent / "index.html", encoding="utf-8") as f:
        return f.read()


@app.route("/api/browse-save")
def browse_save():
    """Abre el diálogo nativo de Windows para guardar archivo."""
    try:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk()
        root.withdraw()
        root.wm_attributes('-topmost', True)
        ruta = filedialog.asksaveasfilename(
            title="Guardar PDF como...",
            defaultextension=".pdf",
            filetypes=[("Archivo PDF", "*.pdf")],
            initialfile="resultado_final.pdf",
        )
        root.destroy()
        if not ruta:
            return jsonify({"error": "No se seleccionó ningún archivo."})
        return jsonify({"ruta": str(Path(ruta))})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/browse-folder")
def browse_folder():
    """Abre el diálogo nativo de Windows para seleccionar carpeta."""
    try:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk()
        root.withdraw()          # Oculta la ventana principal de tkinter
        root.wm_attributes('-topmost', True)  # Trae el diálogo al frente
        carpeta = filedialog.askdirectory(title="Selecciona la carpeta con los PDFs")
        root.destroy()
        if not carpeta:
            return jsonify({"error": "No se seleccionó ninguna carpeta."})
        # Convertir separadores a Windows
        carpeta = str(Path(carpeta))
        return jsonify({"carpeta": carpeta})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/scan-folder", methods=["POST"])
def scan_folder():
    data = request.json
    carpeta = Path(data.get("carpeta", ""))
    if not carpeta.exists():
        return jsonify({"error": "Carpeta no encontrada"}), 400
    archivos = sorted(carpeta.glob("*.pdf"))
    total_bytes = sum(f.stat().st_size for f in archivos)
    return jsonify({
        "archivos": [{"nombre": f.name, "tam": f.stat().st_size} for f in archivos],
        "total": len(archivos),
        "total_mb": round(total_bytes / 1024 / 1024, 1),
    })


@app.route("/api/start", methods=["POST"])
def start_processing():
    global processing_state
    data = request.json

    carpeta = data.get("carpeta", "")
    salida  = data.get("salida", "resultado_final.pdf")
    dpi     = int(data.get("dpi", 300))
    idioma  = data.get("idioma", "spa")
    orientacion = data.get("orientacion", "landscape")
    hacer_ocr   = data.get("hacer_ocr", True)

    if not Path(carpeta).exists():
        return jsonify({"error": "Carpeta de entrada no encontrada"}), 400

    with state_lock:
        processing_state = {
            "running": True,
            "progress": 0,
            "total": 0,
            "current_file": "",
            "log": [],
            "done": False,
            "error": None,
            "output_path": None,
        }

    t = threading.Thread(
        target=run_processing,
        args=(carpeta, salida, dpi, idioma, orientacion, hacer_ocr),
        daemon=True,
    )
    t.start()
    return jsonify({"ok": True})


@app.route("/api/status")
def status():
    with state_lock:
        return jsonify(dict(processing_state))


@app.route("/api/download")
def download():
    with state_lock:
        path = processing_state.get("output_path")
    if not path or not Path(path).exists():
        return jsonify({"error": "Archivo no disponible"}), 404
    return send_file(path, as_attachment=True)


if __name__ == "__main__":
    print("\n" + "="*50)
    print("  Precision PDF Utility")
    print("  Abre tu navegador en: http://localhost:5000")
    print("="*50 + "\n")
    app.run(debug=False, port=5000)