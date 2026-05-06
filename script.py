"""
app.py - Backend Flask para Precision PDF Utility
Ejecutar: python app.py  →  abrir http://localhost:5000

Dependencias:
    pip install flask ocrmypdf pypdf deep-translator pymupdf reportlab pillow
"""

import os, sys, json, shutil, tempfile, threading, base64, io
from pathlib import Path
from flask import Flask, request, jsonify, send_file

app = Flask(__name__)

# ── Rutas de herramientas ─────────────────────────────────────────
TESSERACT_PATH = r"C:\Program Files\Tesseract-OCR"
POPPLER_PATH   = r"C:\poppler\Library\bin"
os.environ["PATH"] = TESSERACT_PATH + os.pathsep + POPPLER_PATH + os.pathsep + os.environ.get("PATH", "")
os.environ["TESSDATA_PREFIX"] = TESSERACT_PATH + r"\tessdata"

# ── Estado global OCR/unión ───────────────────────────────────────
processing_state = {"running":False,"progress":0,"total":0,"current_file":"","log":[],"done":False,"error":None,"output_path":None}
state_lock = threading.Lock()

# ── Estado global Traducción ──────────────────────────────────────
trans_state = {"running":False,"progress":0,"total":0,"log":[],"done":False,"error":None,"output_path":None,"pages":[]}
trans_lock  = threading.Lock()
trans_pages_data = []   # lista de dicts por página para revisión visual


# ═══════════════════════════════════════════════════════════════════
# WORKER OCR / UNIÓN (sin cambios)
# ═══════════════════════════════════════════════════════════════════
def run_processing(carpeta_str, salida_str, dpi, idioma, orientacion, hacer_ocr):
    def log(msg, tipo="info"):
        with state_lock: processing_state["log"].append({"msg":msg,"tipo":tipo})
    try:
        import ocrmypdf
        from pypdf import PdfWriter, PdfReader
        carpeta  = Path(carpeta_str)
        salida   = Path(salida_str)
        archivos = sorted(carpeta.glob("*.pdf"))
        if not archivos:
            with state_lock: processing_state["error"] = "No se encontraron PDFs"; processing_state["running"] = False
            return
        with state_lock: processing_state["total"] = len(archivos)
        log(f"Encontrados {len(archivos)} PDFs")
        tmp_dir = Path(tempfile.mkdtemp(prefix="ocr_tmp_"))
        procesados = []
        for idx, pdf_path in enumerate(archivos, 1):
            with state_lock: processing_state["progress"] = idx; processing_state["current_file"] = pdf_path.name
            log(f"[{idx}/{len(archivos)}] {pdf_path.name}")
            salida_tmp = tmp_dir / f"{idx:04d}_{pdf_path.stem}.pdf"
            try:
                if hacer_ocr:
                    ocrmypdf.ocr(str(pdf_path), str(salida_tmp), language=[idioma], rotate_pages=True,
                                 rotate_pages_threshold=3.0, deskew=True, optimize=1, progress_bar=False, skip_text=True)
                    log("  ✓ OCR aplicado", "ok")
                else:
                    shutil.copy(str(pdf_path), str(salida_tmp))
                    log("  ✓ Copiado", "ok")
                if orientacion in ("landscape","portrait"):
                    reader = PdfReader(str(salida_tmp)); writer = PdfWriter()
                    for p in reader.pages:
                        w,h = float(p.mediabox.width), float(p.mediabox.height)
                        if orientacion=="landscape" and h>w: p.rotate(90)
                        elif orientacion=="portrait" and w>h: p.rotate(90)
                        writer.add_page(p)
                    with open(salida_tmp,"wb") as f: writer.write(f)
                procesados.append(salida_tmp)
            except ocrmypdf.exceptions.PriorOcrFoundError:
                shutil.copy(str(pdf_path), str(salida_tmp)); procesados.append(salida_tmp)
                log("  ✓ Ya tenía texto", "ok")
            except Exception as e:
                log(f"  ✗ {e}", "error")
        if not procesados:
            with state_lock: processing_state["error"] = "Sin páginas procesadas"; processing_state["running"] = False
            shutil.rmtree(tmp_dir, ignore_errors=True); return
        log(f"Uniendo {len(procesados)} PDFs...")
        writer = PdfWriter()
        for p in procesados:
            try:
                r = PdfReader(str(p))
                for pg in r.pages: writer.add_page(pg)
            except Exception as e: log(f"  ⚠ {p.name}: {e}", "warn")
        if salida.suffix.lower() != ".pdf": salida = salida.with_suffix(".pdf")
        salida.parent.mkdir(parents=True, exist_ok=True)
        with open(salida,"wb") as f: writer.write(f)
        shutil.rmtree(tmp_dir, ignore_errors=True)
        with state_lock:
            processing_state["done"] = True; processing_state["running"] = False
            processing_state["output_path"] = str(salida)
        log(f"✅ Listo: {salida}", "ok")
    except Exception as e:
        with state_lock: processing_state["error"] = str(e); processing_state["running"] = False
        log(f"Error fatal: {e}", "error")


# ═══════════════════════════════════════════════════════════════════
# WORKER TRADUCCIÓN
# ═══════════════════════════════════════════════════════════════════
def run_translation(pdf_path_str, salida_str, lang_from, lang_to, deepl_key, dpi=200):
    global trans_pages_data

    def log(msg, tipo="info"):
        with trans_lock: trans_state["log"].append({"msg":msg,"tipo":tipo})

    try:
        import fitz          # PyMuPDF
        import pytesseract
        from PIL import Image
        from deep_translator import DeeplTranslator, GoogleTranslator

        pytesseract.pytesseract.tesseract_cmd = TESSERACT_PATH + r"\tesseract.exe"

        pdf_path = Path(pdf_path_str)
        doc      = fitz.open(str(pdf_path))
        total    = len(doc)

        with trans_lock:
            trans_state["total"]   = total
            trans_state["progress"] = 0
            trans_pages_data       = []

        log(f"PDF: {pdf_path.name}  ({total} páginas)")
        log(f"Traducción: {lang_from} → {lang_to}")

        # Elegir traductor
        def traducir_texto(texto):
            if not texto.strip(): return texto
            try:
                if deepl_key:
                    return DeeplTranslator(api_key=deepl_key, source=lang_from, target=lang_to).translate(texto)
                else:
                    # Fallback a Google si no hay key DeepL
                    chunks, result = [], []
                    words, current = texto.split(), ""
                    for w in words:
                        if len(current) + len(w) + 1 < 4500: current += (" " if current else "") + w
                        else: chunks.append(current); current = w
                    if current: chunks.append(current)
                    for chunk in chunks:
                        result.append(GoogleTranslator(source=lang_from, target=lang_to).translate(chunk))
                    return " ".join(result)
            except Exception as e:
                log(f"  ⚠ Error traducción: {e}", "warn")
                return texto

        pages_out = []

        for page_num in range(total):
            with trans_lock: trans_state["progress"] = page_num + 1
            log(f"Procesando página {page_num+1}/{total}...")

            page = doc[page_num]
            pw, ph = page.rect.width, page.rect.height

            # ── 1. Renderizar página como imagen ──────────────────
            mat   = fitz.Matrix(dpi/72, dpi/72)
            pix   = page.get_pixmap(matrix=mat)
            img   = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            scale_x = pix.width  / pw
            scale_y = pix.height / ph

            # ── 2. Extraer imágenes embebidas con posición ─────────
            imagenes_pagina = []
            for img_info in page.get_images(full=True):
                xref = img_info[0]
                rects = page.get_image_rects(xref)
                if not rects: continue
                rect = rects[0]
                try:
                    base_img = doc.extract_image(xref)
                    img_bytes = base_img["image"]
                    img_b64   = base64.b64encode(img_bytes).decode()
                    ext       = base_img["ext"]
                    imagenes_pagina.append({
                        "b64": img_b64, "ext": ext,
                        "x": rect.x0, "y": rect.y0,
                        "w": rect.width, "h": rect.height,
                    })
                except: pass

            # ── 3. OCR con coordenadas de bloques ──────────────────
            ocr_data = pytesseract.image_to_data(img, lang=lang_from.replace("-","_"),
                                                  output_type=pytesseract.Output.DICT)
            # Agrupar palabras en bloques por (block_num, par_num, line_num)
            bloques = {}
            n = len(ocr_data["text"])
            for i in range(n):
                txt = ocr_data["text"][i].strip()
                if not txt: continue
                conf = int(ocr_data["conf"][i])
                if conf < 30: continue
                key = (ocr_data["block_num"][i], ocr_data["par_num"][i])
                if key not in bloques:
                    bloques[key] = {
                        "words": [], "x1": 9999, "y1": 9999, "x2": 0, "y2": 0
                    }
                b = bloques[key]
                b["words"].append(txt)
                x = ocr_data["left"][i];  y = ocr_data["top"][i]
                w = ocr_data["width"][i]; h = ocr_data["height"][i]
                b["x1"] = min(b["x1"], x);       b["y1"] = min(b["y1"], y)
                b["x2"] = max(b["x2"], x+w);     b["y2"] = max(b["y2"], y+h)

            # ── 4. Traducir cada bloque ───────────────────────────
            bloques_traducidos = []
            for key, bloque in bloques.items():
                texto_orig = " ".join(bloque["words"])
                texto_trad = traducir_texto(texto_orig)
                # Convertir coords de imagen a coords PDF
                x0 = bloque["x1"] / scale_x;  y0 = bloque["y1"] / scale_y
                x1 = bloque["x2"] / scale_x;  y1 = bloque["y2"] / scale_y
                bw = x1 - x0;  bh = y1 - y0
                # Calcular tamaño de fuente que quepa
                font_size = min(bh * 0.85, max(6, bh / max(1, len(texto_trad.split("\n")))))
                font_size = max(6, min(font_size, 14))
                bloques_traducidos.append({
                    "orig":  texto_orig,
                    "trad":  texto_trad,
                    "x": x0, "y": y0, "w": bw, "h": bh,
                    "font_size": round(font_size, 1),
                    "ajustado": False,
                })

            # ── 5. Guardar miniatura de la página para revisión ───
            thumb = img.copy()
            thumb.thumbnail((700, 900))
            buf = io.BytesIO()
            thumb.save(buf, format="JPEG", quality=75)
            thumb_b64 = base64.b64encode(buf.getvalue()).decode()

            pages_out.append({
                "num":      page_num + 1,
                "thumb":    thumb_b64,
                "pw":       pw,
                "ph":       ph,
                "bloques":  bloques_traducidos,
                "imagenes": imagenes_pagina,
                "aprobada": False,
            })

            log(f"  ✓ Página {page_num+1}: {len(bloques_traducidos)} bloques traducidos", "ok")

        doc.close()

        with trans_lock:
            trans_pages_data     = pages_out
            trans_state["pages"] = [{"num": p["num"], "aprobada": False} for p in pages_out]
            trans_state["done"]  = True
            trans_state["running"] = False
            trans_state["output_path"] = salida_str

        log(f"✅ Traducción lista. {total} páginas listas para revisión.", "ok")

    except Exception as e:
        import traceback
        with trans_lock:
            trans_state["error"]   = str(e)
            trans_state["running"] = False
        log(f"Error fatal: {e}\n{traceback.format_exc()}", "error")


def generate_translated_pdf(pages_data, salida_str):
    """Genera el PDF final con las páginas aprobadas."""
    from reportlab.pdfgen import canvas as rl_canvas
    from reportlab.lib.utils import ImageReader
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    import textwrap, io as _io
    from PIL import Image as PILImage

    salida = Path(salida_str)
    salida.parent.mkdir(parents=True, exist_ok=True)

    c = rl_canvas.Canvas(str(salida))

    for page in pages_data:
        pw, ph = page["pw"], page["ph"]
        c.setPageSize((pw, ph))

        # ── Fondo blanco ──────────────────────────────────────────
        c.setFillColorRGB(1, 1, 1)
        c.rect(0, 0, pw, ph, fill=1, stroke=0)

        # ── Pegar imágenes embebidas ──────────────────────────────
        for img_info in page.get("imagenes", []):
            try:
                img_bytes = base64.b64decode(img_info["b64"])
                img_pil   = PILImage.open(_io.BytesIO(img_bytes))
                buf = _io.BytesIO()
                img_pil.save(buf, format="PNG")
                buf.seek(0)
                ir = ImageReader(buf)
                # PDF coords: y invertida (reportlab origin = bottom-left)
                rl_y = ph - img_info["y"] - img_info["h"]
                c.drawImage(ir, img_info["x"], rl_y, img_info["w"], img_info["h"],
                            preserveAspectRatio=True, mask="auto")
            except: pass

        # ── Escribir bloques de texto traducido ───────────────────
        for bloque in page["bloques"]:
            x   = bloque["x"]
            y   = bloque["y"]
            bw  = bloque["w"]
            bh  = bloque["h"]
            txt = bloque["trad"]
            fs  = bloque["font_size"]

            # Convertir a coords reportlab (y invertida)
            rl_y = ph - y - bh

            # Fondo blanco sobre el bloque para tapar el original
            c.setFillColorRGB(1, 1, 1)
            c.rect(x, rl_y, bw, bh, fill=1, stroke=0)

            # Texto
            c.setFillColorRGB(0, 0, 0)
            c.setFont("Helvetica", fs)

            # Ajustar texto al ancho del bloque
            chars_per_line = max(1, int(bw / (fs * 0.55)))
            lines = []
            for para in txt.split("\n"):
                lines += textwrap.wrap(para, width=chars_per_line) or [""]

            line_h = fs * 1.2
            text_obj = c.beginText(x + 1, rl_y + bh - fs)
            for i, line in enumerate(lines):
                if (i * line_h) > bh: break
                text_obj.textLine(line)
            c.drawText(text_obj)

        c.showPage()

    c.save()


# ═══════════════════════════════════════════════════════════════════
# RUTAS FLASK
# ═══════════════════════════════════════════════════════════════════

@app.route("/")
def index():
    with open(Path(__file__).parent / "index.html", encoding="utf-8") as f:
        return f.read()


# ── Diálogos nativos ──────────────────────────────────────────────

def _tk_dialog(fn):
    import tkinter as tk
    root = tk.Tk(); root.withdraw(); root.wm_attributes('-topmost', True)
    result = fn(root)
    root.destroy()
    return result

@app.route("/api/browse-folder")
def browse_folder():
    try:
        from tkinter import filedialog
        carpeta = _tk_dialog(lambda r: filedialog.askdirectory(title="Selecciona carpeta con PDFs"))
        if not carpeta: return jsonify({"error": "Sin selección"})
        return jsonify({"carpeta": str(Path(carpeta))})
    except Exception as e: return jsonify({"error": str(e)}), 500

@app.route("/api/browse-save")
def browse_save():
    try:
        from tkinter import filedialog
        ruta = _tk_dialog(lambda r: filedialog.asksaveasfilename(
            title="Guardar PDF como...", defaultextension=".pdf",
            filetypes=[("PDF","*.pdf")], initialfile="resultado_final.pdf"))
        if not ruta: return jsonify({"error": "Sin selección"})
        return jsonify({"ruta": str(Path(ruta))})
    except Exception as e: return jsonify({"error": str(e)}), 500

@app.route("/api/browse-pdf")
def browse_pdf():
    """Seleccionar un PDF individual para traducir."""
    try:
        from tkinter import filedialog
        ruta = _tk_dialog(lambda r: filedialog.askopenfilename(
            title="Selecciona el PDF a traducir",
            filetypes=[("Archivos PDF","*.pdf"),("Todos","*.*")]))
        if not ruta: return jsonify({"error": "Sin selección"})
        p = Path(ruta)
        return jsonify({"ruta": str(p), "nombre": p.name, "tam_mb": round(p.stat().st_size/1024/1024, 2)})
    except Exception as e: return jsonify({"error": str(e)}), 500


# ── OCR / Unión ───────────────────────────────────────────────────

@app.route("/api/scan-folder", methods=["POST"])
def scan_folder():
    data    = request.json
    carpeta = Path(data.get("carpeta",""))
    if not carpeta.exists(): return jsonify({"error":"Carpeta no encontrada"}), 400
    archivos   = sorted(carpeta.glob("*.pdf"))
    total_bytes = sum(f.stat().st_size for f in archivos)
    return jsonify({"archivos":[{"nombre":f.name,"tam":f.stat().st_size} for f in archivos],
                    "total":len(archivos),"total_mb":round(total_bytes/1024/1024,1)})

@app.route("/api/start", methods=["POST"])
def start_processing():
    global processing_state
    data = request.json
    carpeta     = data.get("carpeta","")
    salida      = data.get("salida","resultado_final.pdf")
    dpi         = int(data.get("dpi",300))
    idioma      = data.get("idioma","spa")
    orientacion = data.get("orientacion","landscape")
    hacer_ocr   = data.get("hacer_ocr",True)
    if not Path(carpeta).exists(): return jsonify({"error":"Carpeta no encontrada"}), 400
    with state_lock:
        processing_state.update({"running":True,"progress":0,"total":0,"current_file":"","log":[],"done":False,"error":None,"output_path":None})
    threading.Thread(target=run_processing, args=(carpeta,salida,dpi,idioma,orientacion,hacer_ocr), daemon=True).start()
    return jsonify({"ok":True})

@app.route("/api/status")
def status():
    with state_lock: return jsonify(dict(processing_state))

@app.route("/api/download")
def download():
    with state_lock: path = processing_state.get("output_path")
    if not path or not Path(path).exists(): return jsonify({"error":"No disponible"}), 404
    return send_file(path, as_attachment=True)


# ── Traducción ────────────────────────────────────────────────────

@app.route("/api/translate/start", methods=["POST"])
def translate_start():
    global trans_state, trans_pages_data
    data      = request.json
    pdf_path  = data.get("pdf_path","")
    salida    = data.get("salida","traducido.pdf")
    lang_from = data.get("lang_from","en")
    lang_to   = data.get("lang_to","es")
    deepl_key = data.get("deepl_key","").strip()
    dpi       = int(data.get("dpi",200))

    if not Path(pdf_path).exists(): return jsonify({"error":"PDF no encontrado"}), 400

    with trans_lock:
        trans_state.update({"running":True,"progress":0,"total":0,"log":[],"done":False,"error":None,"output_path":salida,"pages":[]})
    trans_pages_data = []

    threading.Thread(target=run_translation,
                     args=(pdf_path, salida, lang_from, lang_to, deepl_key, dpi),
                     daemon=True).start()
    return jsonify({"ok":True})

@app.route("/api/translate/status")
def translate_status():
    with trans_lock: return jsonify({k:v for k,v in trans_state.items() if k != "pages"})

@app.route("/api/translate/page/<int:num>")
def translate_page(num):
    """Devuelve los datos de una página para revisión visual."""
    page = next((p for p in trans_pages_data if p["num"] == num), None)
    if not page: return jsonify({"error":"Página no encontrada"}), 404
    return jsonify(page)

@app.route("/api/translate/page/<int:num>/update", methods=["POST"])
def translate_page_update(num):
    """Actualiza los bloques editados por el usuario."""
    data = request.json
    page = next((p for p in trans_pages_data if p["num"] == num), None)
    if not page: return jsonify({"error":"No encontrada"}), 404
    page["bloques"]  = data.get("bloques", page["bloques"])
    page["aprobada"] = data.get("aprobada", False)
    return jsonify({"ok":True})

@app.route("/api/translate/generate", methods=["POST"])
def translate_generate():
    """Genera el PDF final con todas las páginas aprobadas."""
    if not trans_pages_data: return jsonify({"error":"Sin páginas procesadas"}), 400
    salida = trans_state.get("output_path","traducido.pdf")
    try:
        generate_translated_pdf(trans_pages_data, salida)
        return jsonify({"ok":True, "path": salida})
    except Exception as e: return jsonify({"error":str(e)}), 500

@app.route("/api/translate/download")
def translate_download():
    path = trans_state.get("output_path")
    if not path or not Path(path).exists(): return jsonify({"error":"No disponible"}), 404
    return send_file(path, as_attachment=True)




@app.route("/api/start-single", methods=["POST"])
def start_single():
    """Procesa un PDF individual: OCR y convierte a texto buscable."""
    global processing_state
    data      = request.json
    pdf_path  = data.get("pdf_path", "")
    salida    = data.get("salida", "resultado_final.pdf")
    dpi       = int(data.get("dpi", 300))
    idioma    = data.get("idioma", "spa")
    hacer_ocr = data.get("hacer_ocr", True)

    if not Path(pdf_path).exists():
        return jsonify({"error": "PDF no encontrado"}), 400

    # Creamos una carpeta temporal con solo ese PDF y reutilizamos el worker
    import tempfile, shutil
    tmp_dir = Path(tempfile.mkdtemp(prefix="single_"))
    shutil.copy(pdf_path, tmp_dir / Path(pdf_path).name)

    with state_lock:
        processing_state.update({
            "running": True, "progress": 0, "total": 0,
            "current_file": "", "log": [], "done": False,
            "error": None, "output_path": None
        })

    threading.Thread(
        target=run_processing,
        args=(str(tmp_dir), salida, dpi, idioma, "auto", hacer_ocr),
        daemon=True
    ).start()
    return jsonify({"ok": True})

# ── Visor PDF ─────────────────────────────────────────────────────

@app.route("/api/viewer/pages")
def viewer_pages():
    with state_lock: path = processing_state.get("output_path")
    if not path or not Path(path).exists():
        return jsonify({"error": "PDF no disponible"}), 404
    try:
        import fitz
        doc = fitz.open(path)
        total = len(doc)
        doc.close()
        return jsonify({"total": total, "path": path})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/api/viewer/page/<int:num>")
def viewer_page(num):
    with state_lock: path = processing_state.get("output_path")
    if not path or not Path(path).exists():
        return jsonify({"error": "PDF no disponible"}), 404
    try:
        import fitz
        doc  = fitz.open(path)
        if num < 1 or num > len(doc):
            return jsonify({"error": "Pagina fuera de rango"}), 404
        page = doc[num - 1]
        mat  = fitz.Matrix(1.5, 1.5)
        pix  = page.get_pixmap(matrix=mat)
        img_b64 = base64.b64encode(pix.tobytes("jpeg")).decode()
        doc.close()
        return jsonify({"img": img_b64, "num": num})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/api/viewer/rotate", methods=["POST"])
def viewer_rotate():
    with state_lock: path = processing_state.get("output_path")
    if not path or not Path(path).exists():
        return jsonify({"error": "PDF no disponible"}), 404
    data     = request.json
    page_num = int(data.get("page", 1))
    degrees  = int(data.get("degrees", 90))
    try:
        import fitz
        doc  = fitz.open(path)
        if page_num < 1 or page_num > len(doc):
            doc.close(); return jsonify({"error": "Pagina fuera de rango"}), 404
        page = doc[page_num - 1]
        new_rot = (page.rotation + degrees) % 360
        page.set_rotation(new_rot)
        doc.saveIncr()
        doc.close()
        return jsonify({"ok": True})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/api/viewer/open-folder")
def viewer_open_folder():
    with state_lock: path = processing_state.get("output_path")
    if not path: return jsonify({"error": "Sin ruta"}), 404
    try:
        import subprocess
        subprocess.Popen(f'explorer /select,"{path}"')
        return jsonify({"ok": True})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    print("\n" + "="*50)
    print("  Precision PDF Utility")
    print("  Abre tu navegador en: http://localhost:5000")
    print("="*50 + "\n")
    app.run(debug=False, port=5000)