# COMMENTED OUT: Vector DB operations removed
# def add_chunks_to_chromadb(chunks, all_metas, client_id, domain_name, file_id, doc_hash, chroma_db_dir):
#     """
#     Generate embeddings for chunks and add them to ChromaDB vector DB.
#     COMMENTED OUT - Vector DB operations removed
#     """
#     pass

"""
pdf_universal_extractor_layout.py

Universal PDF extractor (Option C: both formats) — robust open-source solution.

Outputs:
 - output_folder/images/...
 - output_folder/page_{n}.json
 - output_folder/extraction.json

Optional: uses layoutparser if installed (automatic).
"""

import os, sys, json, math, traceback, re
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from langchain.text_splitter import RecursiveCharacterTextSplitter
# Core libs
import pdfplumber
import fitz
from PIL import Image
import numpy as np
import pytesseract
import cv2
import sys
import ollama

# add these imports at top if not already present
import json
from typing import Any, Dict

# local metadata sanitiser (same behaviour as multi_tenant_router._sanitize_metadata)
def _sanitize_metadata(meta: Dict[str, Any]) -> Dict[str, Any]:
    """
    Convert metadata values into JSON-safe/primitive types for downstream storage.
    Mirrors the implementation used in multi_tenant_router.py to avoid cross-imports.
    """
    out: Dict[str, Any] = {}
    for k, v in (meta or {}).items():
        if v is None:
            out[k] = ""
        elif isinstance(v, (str, int, float, bool)):
            out[k] = v
        else:
            try:
                out[k] = json.dumps(v, ensure_ascii=False)
            except Exception:
                out[k] = str(v)
    return out

    # embedding helper (copy of multi_tenant_router.get_embedder to avoid circular imports)
# COMMENTED OUT: Embedding not needed (vector DB operations removed)
# try:
#     from FlagEmbedding import FlagAutoModel
# except Exception:
#     FlagAutoModel = None

_text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
def chunk_text(s: str) -> List[str]:
    s = (s or "").strip()
    if not s:
        return []
    return _text_splitter.split_text(s)


def clean_text(s: str) -> str:
    """Clean text by removing excessive spaces and fixing spaced-out characters."""
    if not s:
        return ""
    
    # First, handle spaced-out characters (like "P r o d u c t" -> "Product")
    # Remove single spaces between single characters, but preserve normal word spacing
    text = re.sub(r'\b([a-zA-Z])\s+(?=[a-zA-Z]\s+[a-zA-Z])', r'\1', s)
    text = re.sub(r'\b([a-zA-Z])\s+([a-zA-Z])\b', r'\1\2', text)
    
    # More aggressive approach for heavily spaced text
    # If we have more than 3 single-character words in a row, remove spaces between them
    words = text.split()
    cleaned_words = []
    i = 0
    while i < len(words):
        if (i < len(words) - 2 and 
            len(words[i]) == 1 and len(words[i+1]) == 1 and len(words[i+2]) == 1):
            # Found sequence of single characters, combine them
            combined = words[i]
            j = i + 1
            while j < len(words) and len(words[j]) == 1:
                combined += words[j]
                j += 1
            cleaned_words.append(combined)
            i = j
        else:
            cleaned_words.append(words[i])
            i += 1
    
    text = ' '.join(cleaned_words)
    
    # Clean up multiple spaces and normalize whitespace
    text = re.sub(r"[ \t]+", " ", text).strip()
    
    # Remove spaces around common punctuation
    text = re.sub(r'\s*([,.;:!?])\s*', r'\1 ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text


# COMMENTED OUT: Embedding not needed (vector DB operations removed)
# _embedder = None
# def get_embedder():
#     """
#     Lazily instantiate the embedder (FlagAutoModel) — same behaviour as multi_tenant_router.
#     Keeps the extractor self-contained so we don't need to import multi_tenant_router.
#     """
#     global _embedder
#     if _embedder is None:
#         if FlagAutoModel is None:
#             raise RuntimeError("FlagAutoModel not available; ensure FlagEmbedding is importable")
#         # model name + fp16 are copied from multi_tenant_router
#         _embedder = FlagAutoModel.from_finetuned("BAAI/bge-base-en-v1.5", use_fp16=True)
#     return _embedder



# Optional improved layout detection
USE_LAYOUTPARSER = False
try:
    import layoutparser as lp
    # If import succeeded, try to initialize a Detectron2-based model (will be lazy)
    USE_LAYOUTPARSER = True
except Exception:
    USE_LAYOUTPARSER = False

# ------------------ Settings (tune if needed) ------------------
LINE_MERGE_TOL = 6.0          # merge words into lines tolerance (pdfplumber)
GAP_THRESHOLD = 40            # min horizontal gap to consider key/value split (pts)
X_ALIGN_TOL = 15              # x alignment tolerance for spec-table grouping (pts)
VERTICAL_ROW_TOL = 25         # vertical adjacency tolerance for spec-table grouping (pts)
IMAGE_TEXT_DIST_THRESH = 200  # px distance to associate text with image
OCR_ZOOM = 3.0                # rasterization scale for OCR fallback (3.0 => ~300 DPI)
# ----------------------------------------------------------------

def ensure_dir(path: str):
    Path(path).mkdir(parents=True, exist_ok=True)

# ------------------ PDFplumber text -> lines ------------------
def extract_lines_with_words(pdf_path: str, page_index: int, line_merge_tol:float=LINE_MERGE_TOL):
    lines = []
    with pdfplumber.open(pdf_path) as pdf:
        page = pdf.pages[page_index]
        words = page.extract_words(extra_attrs=["x0","x1","top","bottom"])
        if not words:
            return lines
        words = sorted(words, key=lambda w: (float(w["top"]), float(w["x0"])))
        current = [words[0]]
        last_top = float(words[0]["top"])
        for w in words[1:]:
            top = float(w["top"])
            if abs(top - last_top) <= line_merge_tol:
                current.append(w)
            else:
                txt = " ".join([c["text"] for c in current]).strip()
                x0 = min(float(c["x0"]) for c in current)
                x1 = max(float(c["x1"]) for c in current)
                topv = min(float(c["top"]) for c in current)
                bottomv = max(float(c["bottom"]) for c in current)
                words_list = [{"text": c["text"], "x0": float(c["x0"]), "x1": float(c["x1"]), "top": float(c["top"]), "bottom": float(c["bottom"])} for c in current]
                lines.append({"text": txt, "bbox": (x0, topv, x1, bottomv), "words": words_list})
                current = [w]
                last_top = top
        if current:
            txt = " ".join([c["text"] for c in current]).strip()
            x0 = min(float(c["x0"]) for c in current)
            x1 = max(float(c["x1"]) for c in current)
            topv = min(float(c["top"]) for c in current)
            bottomv = max(float(c["bottom"]) for c in current)
            words_list = [{"text": c["text"], "x0": float(c["x0"]), "x1": float(c["x1"]), "top": float(c["top"]), "bottom": float(c["bottom"])} for c in current]
            lines.append({"text": txt, "bbox": (x0, topv, x1, bottomv), "words": words_list})
    return lines

# ------------------ PyMuPDF image extraction ------------------
def extract_images_with_fitz(doc: fitz.Document, page_index: int, out_dir: str):
    images = []
    page = doc.load_page(page_index)
    page_dict = page.get_text("dict")
    idx = 1
    for block in page_dict.get("blocks", []):
        if block.get("type") == 1:
            bbox = tuple(block.get("bbox", (0,0,0,0)))
            if bbox[2] - bbox[0] <= 0 or bbox[3] - bbox[1] <= 0:
                continue
            clip = fitz.Rect(bbox)
            try:
                pix = page.get_pixmap(clip=clip, alpha=False)
            except Exception:
                pix = page.get_pixmap(alpha=False)
            out_path = os.path.join(out_dir, f"page{page_index+1}_img{idx}.png")
            try:
                pix.save(out_path)
            except Exception:
                tmp = out_path + ".full.png"
                pix.save(tmp)
                img = Image.open(tmp)
                left, top, right, bottom = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
                img.crop((left, top, right, bottom)).save(out_path)
                os.remove(tmp)
            images.append({"path": out_path, "bbox": bbox})
            idx += 1
    return images

# ------------------ pdfplumber real table extraction ------------------
def extract_real_tables(pdf_path: str, page_index: int):
    tables = []
    with pdfplumber.open(pdf_path) as pdf:
        page = pdf.pages[page_index]
        try:
            found = page.find_tables()
        except Exception:
            found = []
        if found:
            for t in found:
                try:
                    data = t.extract()
                    if data:
                        tables.append(data)
                        continue
                except Exception:
                    pass
        # fallback
        try:
            tbl = page.extract_table()
            if tbl:
                tables.append(tbl)
        except Exception:
            pass
    return tables

# ------------------ spec (fake table) detection ------------------
def detect_spec_tables_from_lines(lines: List[Dict], min_rows=2, gap_threshold=GAP_THRESHOLD, x_align_tol=X_ALIGN_TOL):
    candidates = []
    for ln in lines:
        words = ln.get("words", [])
        if len(words) < 2:
            continue
        gaps = []
        for i in range(len(words)-1):
            gap = words[i+1]["x0"] - words[i]["x1"]
            gaps.append((gap, i))
        if not gaps:
            continue
        largest_gap, idx = sorted(gaps, key=lambda x: x[0], reverse=True)[0]
        if largest_gap < gap_threshold:
            continue
        left_words = words[:idx+1]
        right_words = words[idx+1:]
        left_text = " ".join([w["text"] for w in left_words]).strip()
        right_text = " ".join([w["text"] for w in right_words]).strip()
        left_x0 = min(w["x0"] for w in left_words)
        right_x0 = min(w["x0"] for w in right_words)
        candidates.append({"line": ln, "left": left_text, "right": right_text, "left_x0": left_x0, "right_x0": right_x0})
    # cluster consecutive rows by alignment & vertical adjacency
    tables = []
    i = 0
    while i < len(candidates):
        cluster = [candidates[i]]
        j = i + 1
        while j < len(candidates):
            prev = candidates[j-1]; cur = candidates[j]
            left_ok = abs(cur["left_x0"] - prev["left_x0"]) <= x_align_tol
            right_ok = abs(cur["right_x0"] - prev["right_x0"]) <= x_align_tol
            prev_top = prev["line"]["bbox"][1]; cur_top = cur["line"]["bbox"][1]
            vert_gap = abs(cur_top - prev_top)
            if left_ok and right_ok and vert_gap < VERTICAL_ROW_TOL:
                cluster.append(cur); j += 1
            else:
                break
        if len(cluster) >= min_rows:
            rows = []; kv = {}
            x0s = [c["line"]["bbox"][0] for c in cluster]; x1s = [c["line"]["bbox"][2] for c in cluster]
            top = min(c["line"]["bbox"][1] for c in cluster); bottom = max(c["line"]["bbox"][3] for c in cluster)
            bbox = (min(x0s), top, max(x1s), bottom)
            for c in cluster:
                rows.append([c["left"], c["right"]])
                if c["left"] not in kv:
                    kv[c["left"]] = c["right"]
            tables.append({"rows": rows, "kv": kv, "bbox": bbox})
        i = j if j>i else i+1
    return tables

# ------------------ OCR fallback helpers ------------------
def rasterize_page_image(doc: fitz.Document, page_index: int, zoom=OCR_ZOOM):
    page = doc.load_page(page_index)
    mat = fitz.Matrix(zoom, zoom)
    pix = page.get_pixmap(matrix=mat, alpha=False)
    img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
    return img

def ocr_image_to_words(pil_img: Image.Image):
    d = pytesseract.image_to_data(pil_img, output_type=pytesseract.Output.DICT)
    words = []
    n = len(d['level'])
    for i in range(n):
        txt = d['text'][i].strip()
        if txt == "":
            continue
        x = int(d['left'][i]); y = int(d['top'][i]); w = int(d['width'][i]); h = int(d['height'][i])
        conf = -1
        try:
            conf = int(d['conf'][i])
        except:
            try:
                conf = int(float(d['conf'][i]))
            except:
                conf = -1
        words.append({"text": txt, "x0": x, "y0": y, "x1": x+w, "y1": y+h, "conf": conf})
    return words

def ocr_words_to_lines(words, y_tol=10):
    if not words:
        return []
    words_sorted = sorted(words, key=lambda w: (w['y0'], w['x0']))
    lines = []
    current = [words_sorted[0]]; last_y = words_sorted[0]['y0']
    for w in words_sorted[1:]:
        if abs(w['y0'] - last_y) <= y_tol:
            current.append(w)
        else:
            txt = " ".join([cw['text'] for cw in current])
            x0 = min(cw['x0'] for cw in current); x1 = max(cw['x1'] for cw in current)
            y0 = min(cw['y0'] for cw in current); y1 = max(cw['y1'] for cw in current)
            words_list = [{"text":cw['text'],"x0":cw['x0'],"x1":cw['x1'],"top":cw['y0'],"bottom":cw['y1']} for cw in current]
            lines.append({"text": txt, "bbox": (x0, y0, x1, y1), "words": words_list})
            current = [w]; last_y = w['y0']
    if current:
        txt = " ".join([cw['text'] for cw in current])
        x0 = min(cw['x0'] for cw in current); x1 = max(cw['x1'] for cw in current)
        y0 = min(cw['y0'] for cw in current); y1 = max(cw['y1'] for cw in current)
        words_list = [{"text":cw['text'],"x0":cw['x0'],"x1":cw['x1'],"top":cw['y0'],"bottom":cw['y1']} for cw in current]
        lines.append({"text": txt, "bbox": (x0, y0, x1, y1), "words": words_list})
    return lines

# ------------------ OpenCV table grid detection ------------------
def detect_table_grid_opencv_gray(np_gray):
    blur = cv2.GaussianBlur(np_gray, (3,3), 0)
    thr = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 15, 9)
    horizontal = thr.copy(); vertical = thr.copy()
    cols = horizontal.shape[1]; horizontal_size = max(10, cols // 30)
    hor_struct = cv2.getStructuringElement(cv2.MORPH_RECT, (horizontal_size, 1))
    horizontal = cv2.erode(horizontal, hor_struct, iterations=1); horizontal = cv2.dilate(horizontal, hor_struct, iterations=1)
    rows = vertical.shape[0]; vertical_size = max(8, rows // 30)
    ver_struct = cv2.getStructuringElement(cv2.MORPH_RECT, (1, vertical_size))
    vertical = cv2.erode(vertical, ver_struct, iterations=1); vertical = cv2.dilate(vertical, ver_struct, iterations=1)
    grid = cv2.add(horizontal, vertical)
    contours, _ = cv2.findContours(grid, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    rects = []
    for cnt in contours:
        x,y,w,h = cv2.boundingRect(cnt)
        if w < 30 or h < 10: continue
        rects.append((x,y,w,h))
    if not rects: return []
    rects = sorted(rects, key=lambda r: (r[1], r[0]))
    merged = []
    for r in rects:
        if not merged:
            merged.append(r); continue
        px,py,pw,ph = merged[-1]; x,y,w,h = r
        if (x <= px+pw+8 and y <= py+ph+8):
            nx = min(px,x); ny = min(py,y); nw = max(px+pw, x+w) - nx; nh = max(py+ph, y+h) - ny
            merged[-1] = (nx,ny,nw,nh)
        else:
            merged.append(r)
    merged = sorted(merged, key=lambda r: (r[1], r[0]))
    return merged

def ocr_table_cells_from_grid(pil_img, cell_rects):
    rows_map = {}
    cells = []
    for (x,y,w,h) in cell_rects:
        crop = pil_img.crop((x,y,x+w,y+h))
        txt = pytesseract.image_to_string(crop).strip()
        cells.append({"bbox":(x,y,w,h), "text": txt})
    for c in cells:
        cy = c["bbox"][1]; found = None
        for key in list(rows_map.keys()):
            if abs(key - cy) < 10: found = key; break
        if found is None: rows_map[cy] = [c]
        else: rows_map[found].append(c)
    rows_sorted = []
    for yk in sorted(rows_map.keys()):
        row_cells = sorted(rows_map[yk], key=lambda r: r["bbox"][0])
        rows_sorted.append([c["text"] for c in row_cells])
    return rows_sorted

# ------------------ LayoutParser optional block detection ------------------
def detect_layout_with_layoutparser(pil_img):
    """
    If layoutparser is available, attempt to detect blocks (title/text/table/figure).
    Returns list of blocks: {'type','bbox','score'}
    This is optional; script falls back gracefully if layoutparser unavailable.
    """
    if not USE_LAYOUTPARSER:
        return []
    try:
        # Lazy init of a Detectron2 model from layoutparser zoo (PubLayNet)
        model = lp.Detectron2LayoutModel(
            config_path='lp://PubLayNet/faster_rcnn_R_50_FPN_3x/config',
            model_path='lp://PubLayNet/faster_rcnn_R_50_FPN_3x/model',
            label_map={0:"Text", 1:"Title", 2:"List", 3:"Table", 4:"Figure"}
        )
        image_np = np.array(pil_img)
        layout = model.detect(image_np)
        result = []
        for b in layout:
            x0,y0,x1,y1 = int(b.block.x_1), int(b.block.y_1), int(b.block.x_2), int(b.block.y_2) if False else (int(b.coordinates[0]), int(b.coordinates[1]), int(b.coordinates[2]), int(b.coordinates[3])) if False else (int(b.x_1), int(b.y_1), int(b.x_2), int(b.y_2))
            # above coordinate access may vary across versions; use b.coordinates if present:
            try:
                coords = b.coordinates
                x0,y0,x1,y1 = int(coords[0]), int(coords[1]), int(coords[2]), int(coords[3])
            except:
                try:
                    x0,y0,x1,y1 = int(b.x_1), int(b.y_1), int(b.x_2), int(b.y_2)
                except:
                    continue
            result.append({"type": b.type, "bbox": (x0,y0,x1,y1), "score": float(b.score) if hasattr(b,"score") else None})
        return result
    except Exception:
        # Any error -> return empty and fallback
        return []

# ------------------ Combine into semantic page ------------------
def build_layout_and_semantics(lines, images, real_tables, spec_tables):
    blocks = []
    for l in lines:
        blocks.append({"type":"text", "text": l["text"], "bbox": l["bbox"], "line": l})
    for img in images:
        blocks.append({"type":"image", "image": img["path"], "bbox": img["bbox"]})
    for st in spec_tables:
        blocks.append({"type":"table_spec", "data": st, "bbox": st.get("bbox")})
    for rt in real_tables:
        blocks.append({"type":"table_real", "data": rt, "bbox": None})
    blocks = sorted(blocks, key=lambda b: (b["bbox"][1] if b.get("bbox") else 1e9))
    # interpret semantics
    semantic = []
    title_found=False; subtitle_found=False
    text_blocks_only = [b for b in blocks if b["type"]=="text"]
    for b in blocks:
        if b["type"]=="text":
            txt = b["text"].strip()
            if not title_found:
                semantic.append({"type":"title","text":txt}); title_found=True; continue
            if not subtitle_found:
                semantic.append({"type":"subtitle","text":txt}); subtitle_found=True; continue
            if txt and (txt[0].isdigit() and (len(txt)>1 and txt[1] in ['.',')'])):
                semantic.append({"type":"list_item","text":txt})
            else:
                semantic.append({"type":"paragraph","text":txt})
        elif b["type"]=="image":
            img_cx = ((b["bbox"][0]+b["bbox"][2])/2.0, (b["bbox"][1]+b["bbox"][3])/2.0)
            scored = []
            for t in text_blocks_only:
                tcx = ((t["bbox"][0]+t["bbox"][2])/2.0, (t["bbox"][1]+t["bbox"][3])/2.0)
                dist = math.hypot(img_cx[0]-tcx[0], img_cx[1]-tcx[1])
                scored.append((dist, t["text"]))
            scored.sort(key=lambda x: x[0])
            related = [s[1] for s in scored if s[0] < IMAGE_TEXT_DIST_THRESH][:6]
            caption = ""
            for r in related:
                low=r.lower()
                if low.startswith("fig") or ("fig" in low and len(r)<40):
                    caption = r; break
            semantic.append({"type":"figure","image":b["image"], "caption":caption, "related_text":[r for r in related if r!=caption]})
        elif b["type"]=="table_spec":
            semantic.append({"type":"table_spec","rows":b["data"]["rows"], "kv":b["data"]["kv"], "bbox":b["data"].get("bbox")})
        elif b["type"]=="table_real":
            semantic.append({"type":"table_real","data":b["data"]})
    return semantic


def clean_content(final_dict: dict) -> dict:
    """
    Clean text content in final_dict page-wise using beautify_text function.
    Processes each page's "Text" field to fix spelling, grammar, and spacing issues.
    
    Args:
        final_dict: Dictionary with "pages" key containing page-wise data
        
    Returns:
        Modified final_dict with cleaned text in each page
    """
    print("\n" + "="*80)
    print("🧹 CLEANING CONTENT (Page-wise Text Beautification)")
    print("="*80)
    
    # Iterate through each page
    pages = final_dict.get("pages", [])
    total_pages = len(pages)
    
    for page_idx, page in enumerate(pages, 1):
        page_num = page.get("page", page_idx)
        text_items = page.get("Text", [])
        
        if not text_items:
            print(f"⏭️  Page {page_num}: No text to clean")
            continue
        
        print(f"\n📄 Processing Page {page_num}/{total_pages}...")
        
        # Join all text items for this page
        combined_text = " ".join(str(item) for item in text_items if item)
        
        if not combined_text.strip():
            print(f"  ⏭️  Empty text, skipping")
            continue
        
        print(f"  📝 Original text length: {len(combined_text)} chars")
        
        # Clean the combined text using beautify_text
        try:
            cleaned_text = beautify_text(combined_text)
            print(f"  ✅ Cleaned text length: {len(cleaned_text)} chars")
            
            # Replace the original text items with cleaned text
            page["Text"] = [cleaned_text]
            page["cleaned"] = True
            
        except Exception as e:
            print(f"  ⚠️  Error cleaning page {page_num}: {e}")
            page["cleaned"] = False
            continue
    
    print("\n" + "="*80)
    print(f"✅ Content cleaning completed for {total_pages} pages")
    print("="*80 + "\n")
    
    return final_dict


def beautify_text(data) -> str:
    """
    Clean and format text content for RAG ingestion by processing in chunks.
    Splits text into 300-400 word chunks to avoid token limits and improve quality.
    Corrects spelling, grammar, punctuation while preserving meaning and structure.
    
    Args:
        data: Can be a string or list of strings to clean
    
    Returns:
        Cleaned text as a single string
    """
    # Handle list input - join into single string
    if isinstance(data, list):
        data = ' '.join(str(item) for item in data if item)
    
    # Handle empty or non-string input
    if not data or not isinstance(data, str):
        return ""
    
    # Split text into words
    words = data.split()
    
    # If text is short enough, process as single chunk
    if len(words) <= 400:
        return _beautify_chunk(data)
    
    # Process in chunks of 300-400 words
    final_text = []
    chunk_size = 500  # Target chunk size in words
    
    i = 0
    while i < len(words):
        # Get chunk of ~350 words
        chunk_words = words[i:i + chunk_size]
        chunk_text = ' '.join(chunk_words)
        
        # Process this chunk
        cleaned_chunk = _beautify_chunk(chunk_text)
        final_text.append(cleaned_chunk)
        
        print(f"Processed chunk {len(final_text)}: {len(chunk_words)} words")
        
        i += chunk_size
    
    # Combine all cleaned chunks
    result = ' '.join(final_text)
    
    print("--------------------------------")
    print(f"beautify_text: Processed {len(final_text)} chunks, total output length: {len(result)} chars")
    print("--------------------------------")
    
    return result

def _beautify_chunk(chunk_text: str) -> str:
    """
    Process a single chunk of text through the LLM for cleaning.
    """
    prompt = (
        "You are a text cleaning specialist for RAG (Retrieval-Augmented Generation) systems.\n"
        "Your task is to clean and format the given content while preserving its original meaning and structure.\n\n"
        
        "STRICT REQUIREMENTS:\n"
        "1. **Spelling**: Correct all spelling mistakes\n"
        "2. **Grammar**: Fix grammatical errors and improve sentence structure\n"
        "3. **Punctuation**: Add or correct punctuation marks (periods, commas, colons, etc.)\n"
        "4. **Formatting**: Preserve tables, bullet points, and lists in their original structure\n"
        "5. **Accuracy**: Do NOT add new information, claims, or interpretations\n"
        "6. **Clarity**: Break run-on sentences, fix awkward phrasing\n"
        "7. **Consistency**: Use consistent terminology throughout\n\n"
        
        "WHAT TO PRESERVE:\n"
        "- Original meaning and intent\n"
        "- Technical terms, product names, model numbers\n"
        "- Numerical values and specifications\n"
        "- Tables, lists, and structured data\n"
        "- Key phrases and terminology\n\n"
        
        "WHAT TO FIX:\n"
        "- Typos and misspellings\n"
        "- Missing or incorrect punctuation\n"
        "- Grammatical errors (subject-verb agreement, tense, etc.)\n"
        "- Incomplete sentences\n"
        "- Extra whitespace or formatting issues\n\n"
        
        "OUTPUT REQUIREMENTS:\n"
        "- Return ONLY the cleaned text\n"
        "- Keep it concise and clear\n"
        "- Maintain the same level of detail\n"
        "- Ensure the text is ready for semantic search\n\n"
        
        f"Input text to clean:\n{chunk_text}\n\n"
        "Cleaned text:"
    )
    
    resp = ollama.chat(
        model="mistral",
        messages=[
            {"role": "system", "content": "You are a text cleaning specialist. Fix errors while preserving meaning and structure."},
            {"role": "user", "content": prompt},
        ],
        options={"temperature": 0.2},
    )
    
    return resp["message"]["content"].strip()


# ------------------ per-page pipeline ------------------
def extract_page(pdf_path, doc_fitz, page_index, images_dir, do_ocr=False):
    # 1. try pdfplumber text extraction
    lines = extract_lines_with_words(pdf_path, page_index)
    # 2. try image extraction via fitz
    images = extract_images_with_fitz(doc_fitz, page_index, images_dir)
    # 3. real tables via pdfplumber
    real_tables = extract_real_tables(pdf_path, page_index)
    # 4. spec tables from lines
    spec_tables = detect_spec_tables_from_lines(lines)
    # 5. If lines empty (pdfplumber failed) OR no useful data -> OCR fallback
    used_ocr = False
    if (not lines) or (not spec_tables and not real_tables and not images):
        used_ocr = True
        pil_img = rasterize_page_image(doc_fitz, page_index, zoom=OCR_ZOOM)
        ocr_words = ocr_image_to_words(pil_img)
        ocr_lines = ocr_words_to_lines(ocr_words)
        # detect grid with OpenCV
        np_gray = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2GRAY)
        cell_rects = detect_table_grid_opencv_gray(np_gray)
        image_table_rows = []
        if cell_rects:
            image_table_rows = ocr_table_cells_from_grid(pil_img, cell_rects)
            if image_table_rows:
                real_tables = real_tables + [image_table_rows]
        # spec tables from OCR lines
        spec_from_ocr = detect_spec_tables_from_lines(ocr_lines)
        if spec_from_ocr:
            spec_tables = spec_tables + spec_from_ocr
        # use OCR lines as 'lines' for semantic layout building
        lines = ocr_lines
        # optionally save the rasterized page image for debugging
        saved_img_path = os.path.join(images_dir, f"page{page_index+1}_raster.png")
        try:
            pil_img.save(saved_img_path)
            images.append({"path": saved_img_path, "bbox": (0,0,pil_img.width, pil_img.height)})
        except Exception:
            pass
    # 6. Optional: improved block detection via layoutparser if available
    layout_blocks = []
    if USE_LAYOUTPARSER:
        try:
            pil_img = rasterize_page_image(doc_fitz, page_index, zoom=1.5)
            layout_blocks = detect_layout_with_layoutparser(pil_img)
            # We are not strictly depending on layoutparser output, but we could use it to refine title/figure detection.
        except Exception:
            layout_blocks = []
    # 7. build semantic layout
    semantic = build_layout_and_semantics(lines, images, real_tables, spec_tables)
    # 8. OCR images if requested
    if do_ocr:
        for block in semantic:
            if block["type"]=="figure":
                try:
                    block["ocr_text"] = pytesseract.image_to_string(Image.open(block["image"])).strip()
                except Exception:
                    block["ocr_text"] = ""
    return {
        "page_index": page_index,
        "used_ocr_fallback": used_ocr,
        "semantic_blocks": semantic,
        "raw_lines": lines,
        "images": images,
        "real_tables": real_tables,
        "spec_tables": spec_tables,
        "layoutparser_blocks": layout_blocks
    }

# ------------------ CLI main ------------------
def pdf_content_summary(pdf_path: str, client_id: str, domain_name: str, file_id: str = None, doc_hash: str = None, do_ocr: bool = False, output_dir: str = None):
    """
    Extracts all pages from a PDF, aggregates semantic data, and ingests into ChromaDB using ingest_extracted_pdf_output.
    Returns ingestion summary.
    """
    #rom .multi_tenant_router import ingest_extracted_pdf_output, get_embedder, _sanitize_metadata, collection_lock, _get_collection, _exists_by_doc_hash
    import fitz
    import os
    from pathlib import Path
    import hashlib
    import asyncio
    import json

    # Helper to hash file if not provided
    def file_hash(p: str) -> str:
        try:
            st = os.stat(p)
            base = f"{str(p)}::{st.st_size}::{int(st.st_mtime)}"
            return hashlib.sha1(base.encode("utf-8")).hexdigest()
        except FileNotFoundError:
            return hashlib.sha1(str(p).encode("utf-8")).hexdigest()


    if not os.path.isfile(pdf_path):
        raise FileNotFoundError(f"PDF not found: {pdf_path}")
    if doc_hash is None:
        doc_hash = file_hash(pdf_path)
    # Assign file_id if not provided
    if file_id is None:
        file_id = Path(pdf_path).stem
    if output_dir is None:
        output_dir = os.path.join(os.path.dirname(pdf_path), "output_scanned")
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    images_dir = os.path.join(output_dir, "images")
    Path(images_dir).mkdir(parents=True, exist_ok=True)

    doc = fitz.open(pdf_path)
    pages = len(doc)
    all_semantic_blocks = []
    all_metas = []
    c_text = c_table = c_image = 0
    pages_out = []   # collect extract_page() results for each page
    pdf_name = os.path.basename(pdf_path)  # Extract PDF filename
    final_dict = {"pdf_name": pdf_name, "pages": []}  # page-wise structure with pdf_name

    # Collect all page-wise semantic blocks
    for p in range(pages):

        res = extract_page(pdf_path, doc, p, images_dir, do_ocr=do_ocr)
        pages_out.append(res)   # store page-level result
        
        # Initialize page-wise data structure
        page_data = {
            "page": p + 1,
            "Text": [],
            "images": [],
            "real_table_text": [],
            "real_image": []
        }
        
        # ===== RENAME IMAGES WITH TITLE PREFIX =====
        # Extract title from semantic blocks for this page
        page_title = None
        for block in res.get("semantic_blocks", []):
            if block.get("type") == "title":
                page_title = block.get("text", "").strip()
                break
        
        # Clean title for filename - remove all spaces and special characters
        if page_title:
            clean_title = "".join(c for c in page_title if c.isalnum())
        else:
            clean_title = f"page{p+1}"
        
        # Rename images with title prefix
        for block in res.get("semantic_blocks", []):
            if block.get("type") == "figure":
                old_path = block.get("image", "")
                if old_path and os.path.isfile(old_path):
                    dir_path = os.path.dirname(old_path)
                    filename = os.path.basename(old_path)
                    new_filename = f"{clean_title}_{filename}"
                    new_path = os.path.join(dir_path, new_filename)
                    try:
                        os.rename(old_path, new_path)
                        block["image"] = new_path
                    except Exception as e:
                        print(f"Could not rename image {old_path}: {e}")
        
        # For ingestion, treat each block as a chunk
        for i, block in enumerate(res.get("semantic_blocks", [])):
            chunk_type = block.get("type")
            if chunk_type in {"title", "subtitle", "paragraph"} and block.get("text"):
                # Clean the text to fix spaced-out characters
                cleaned_text = clean_text(block["text"])
                if cleaned_text and len(cleaned_text.strip()) > 2:  # Only add meaningful text
                    page_data["Text"].append(cleaned_text)
                    all_semantic_blocks.append({"text": cleaned_text})
                    meta = {
                        "type": "text",
                        "idx": i,
                        "block_type": chunk_type,
                        "client_id": client_id,
                        "domain_name": domain_name,
                        "file_id": file_id,
                        "doc_hash": doc_hash,
                        "page_index": p,
                    }
                    all_metas.append(_sanitize_metadata(meta))
                    c_text += 1
            elif chunk_type == "figure" and block.get("image"):
                page_data["images"].append(block['image'])
                all_semantic_blocks.append({"images": f"Figure:{block['image']}"})
                meta = {
                    "type": "figure",
                    "idx": i,
                    "client_id": client_id,
                    "domain_name": domain_name,
                    "file_id": file_id,
                    "doc_hash": doc_hash,
                    "page_index": p,
                    "image": block.get("image"),
                    "caption": block.get("caption"),
                    "related_text": block.get("related_text"),
                }
                all_metas.append(_sanitize_metadata(meta))
                c_image += 1
            elif chunk_type == "table_spec":
                table_text = json.dumps(block.get("rows", []), ensure_ascii=False)
                all_semantic_blocks.append({"table":table_text})
                meta = {
                    "type": "table",
                    "table_type": "spec",
                    "idx": i,
                    "client_id": client_id,
                    "domain_name": domain_name,
                    "file_id": file_id,
                    "doc_hash": doc_hash,
                    "page_index": p,
                    "bbox": block.get("bbox"),
                    "kv": block.get("kv"),
                }
                all_metas.append(_sanitize_metadata(meta))
                c_table += 1
            elif chunk_type == "table_real":
                table_text = json.dumps(block.get("data", []), ensure_ascii=False)
                page_data["real_table_text"].append(table_text)
                all_semantic_blocks.append({"real_table_text":table_text})
                meta = {
                    "type": "table",
                    "table_type": "real",
                    "idx": i,
                    "client_id": client_id,
                    "domain_name": domain_name,
                    "file_id": file_id,
                    "doc_hash": doc_hash,
                    "page_index": p,
                }
                all_metas.append(_sanitize_metadata(meta))
                c_table += 1

        # Also add images from res["images"]
        for im_idx, im in enumerate(res.get("images", [])):
            page_data["real_image"].append(im.get('path'))
            all_semantic_blocks.append({"real_image":f"Image:{im.get('path')}"})
            meta = {
                "type": "image",
                "idx": im_idx,
                "client_id": client_id,
                "domain_name": domain_name,
                "file_id": file_id,
                "doc_hash": doc_hash,
                "page_index": p,
                "path": im.get("path"),
                "bbox": im.get("bbox"),
            }
            all_metas.append(_sanitize_metadata(meta))
            c_image += 1
        
        # Add page data to final_dict
        final_dict["pages"].append(page_data)



    print("Raw final_dict built successfully.")
    print("---------------")

    print("---------------")
    with open(os.path.join(output_dir, "final_dict.json"), "w", encoding="utf-8") as f:
        json.dump(final_dict, f, indent=2, ensure_ascii=False)
    print("final_dict saved to final_dict.json")
    
    print("---------------")
    # Process the final_dict to create clean chunks for vector ingestion
    all_text_content = []
    
    def clean_content(final_dict):
        """Clean text content in final_dict page-wise using LLM."""
        print("Starting text cleaning process for all pages...")
        pages = final_dict.get("pages", [])
        
        for page_idx, page in enumerate(pages, 1):
            try:
                text_items = page.get("Text", [])
                if not text_items:
                    print(f"Page {page_idx}: No text to clean")
                    continue
                
                # Combine all text items for this page
                combined_text = " ".join(str(item) for item in text_items if item)
                
                if not combined_text.strip():
                    print(f"Page {page_idx}: Empty combined text after joining")
                    continue
                
                print(f"Cleaning text for page {page_idx}... ({len(combined_text)} chars)")
                
                # Send to LLM for cleaning via beautify_text
                cleaned_text = beautify_text(combined_text)
                print(f"Cleaned text for page {page_idx}: {cleaned_text}")
                # Update page with cleaned text
                page["Text"] = [cleaned_text]
                print(f"Page {page_idx}: Text cleaned successfully ({len(cleaned_text)} chars)")
                
            except Exception as e:
                print(f"Error cleaning text for page {page_idx}: {e}")
                # Keep original text on error
                continue
        
        print("Text cleaning completed for all pages")
        return final_dict

    
    cleaned_dict = clean_content(final_dict)
    output_path = os.path.join(output_dir, "processed_chunks.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump({
            "cleaned_dict": cleaned_dict,
        }, f, indent=2, ensure_ascii=False)
    print(f"Processed data saved → {output_path}")

    

    # Return structured extraction result with extracted data only (no embeddings/vector DB operations)
    return {
        "client_id": client_id,
        "domain_name": domain_name,
        "file_id": file_id,
        "doc_hash": doc_hash,
        "pages_count": pages,
        "pages": pages_out,                 # page-wise structure with semantic_blocks
        "final_dict": cleaned_dict,           # raw categorized data (text, table, images, etc.)
        "semantic_blocks_flat": {"clean_data": cleaned_dict},  # processed and chunked text
        "metadatas": all_metas,
        "chunks_total": len(cleaned_dict),
        "chunks_by_type": {"text": c_text, "table": c_table, "image": c_image},
        "skipped": False,
    }

def format_page_output(page_index: int, semantic_blocks: List[Dict], images: List[Dict]) -> Dict[str, Any]:
    """
    Format page extraction output into the desired structure:
    {
        "page": "1",
        "formatted_content": extracted data from the page,
        "images": [image_path_1, image_path_2, ...]
    }
    
    Args:
        page_index: Zero-based page index
        semantic_blocks: List of semantic blocks from extract_page
        images: List of image metadata from extract_page
        
    Returns:
        Formatted dictionary with page data
    """
    # Format content from semantic blocks
    formatted_content = {
        "text": [],
        "tables": [],
        "figures": []
    }
    
    # Extract formatted content from semantic blocks
    for block in semantic_blocks:
        block_type = block.get("type", "")
        
        if block_type in {"title", "subtitle", "paragraph"}:
            if block.get("text"):
                formatted_content["text"].append({
                    "type": block_type,
                    "content": block["text"]
                })
        
        elif block_type == "table_spec":
            formatted_content["tables"].append({
                "type": "spec_table",
                "data": block.get("rows", []),
                "bbox": block.get("bbox")
            })
        
        elif block_type == "table_real":
            formatted_content["tables"].append({
                "type": "real_table",
                "data": block.get("data", [])
            })
        
        elif block_type == "figure":
            figure_info = {
                "type": "figure",
                "image": block.get("image"),
                "caption": block.get("caption"),
                "related_text": block.get("related_text")
            }
            formatted_content["figures"].append(figure_info)
    
    # Extract image paths
    image_paths = []
    for img in images:
        if img.get("path"):
            image_paths.append(img["path"])
    
    return {
        "page": str(page_index + 1),
        "formatted_content": formatted_content,
        "images": image_paths
    }

def main():
    if len(sys.argv) < 3:
        print("Usage: python3 pdf_universal_extractor_layout.py input.pdf output_folder [--ocr]")
        sys.exit(1)
    pdf_path = sys.argv[1]; out_dir = sys.argv[2]; do_ocr = ("--ocr" in sys.argv[3:])
    if not os.path.isfile(pdf_path):
        print("Input PDF not found:", pdf_path); sys.exit(1)
    ensure_dir(out_dir); images_dir = os.path.join(out_dir, "images"); ensure_dir(images_dir)
    doc = fitz.open(pdf_path); pages = len(doc)
    combined = {
        "source": os.path.abspath(pdf_path),
        "total_pages": pages,
        "pages": []
    }
    
    for p in range(pages):
        print(f"[{p+1}/{pages}] processing...")
        try:
            res = extract_page(pdf_path, doc, p, images_dir, do_ocr=do_ocr)
            # Format page output
            formatted_page = format_page_output(
                page_index=p,
                semantic_blocks=res.get("semantic_blocks", []),
                images=res.get("images", [])
            )
        except Exception as e:
            print("Error processing page", p+1, e)
            traceback.print_exc()
            formatted_page = {
                "page": str(p + 1),
                "error": str(e),
                "formatted_content": {},
                "images": []
            }
        
        # Write per-page JSON with new format
        page_path = os.path.join(out_dir, f"page_{p+1}.json")
        with open(page_path, "w", encoding="utf-8") as f:
            json.dump(formatted_page, f, indent=2, ensure_ascii=False)
        combined["pages"].append(formatted_page)
    
    # Write combined extraction
    combined_path = os.path.join(out_dir, "extraction.json")
    with open(combined_path, "w", encoding="utf-8") as f:
        json.dump(combined, f, indent=2, ensure_ascii=False)
    print("Done. Results in", out_dir)

if __name__ == "__main__":
    main()





# def add_chunks_to_chromadb(chunks, all_metas, client_id, domain_name, file_id, doc_hash, chroma_db_dir):
#     """
#     Generate embeddings for chunks and add them to ChromaDB vector DB.
#     Args:
#         chunks (List[str]): List of text chunks to embed.
#         all_metas (List[dict]): List of metadata dicts for each chunk.
#         client_id, domain_name, file_id, doc_hash: Metadata for DB.
#         chroma_db_dir (str): Path to ChromaDB persistent directory.
#     Returns:
#         dict: Summary of ingestion.
#     """
#     import asyncio
#     from chromadb import PersistentClient
#     embeds = []
#     try:
#         if chunks is not None and len(chunks) > 0:
#             print("Generating embeddings for", len(chunks), "chunks...")
#             embeds = asyncio.run(asyncio.to_thread(get_embedder().encode, chunks))
#             print(f"Generated {len(embeds)} embeddings of dimension {len(embeds[0]) if embeds else 0}.")
#     except Exception as e:
#         print("Warning: embedding generation failed:", e)
#         embeds = []

#     ids = [f"{doc_hash}:{file_id}:{i}" for i in range(len(chunks))]
#     client = PersistentClient(path=chroma_db_dir)
#     coll_name = f"{domain_name}" if domain_name else "default"
#     coll = client.get_or_create_collection(coll_name)
#     try:
#         if embeds:
#             coll.add(documents=chunks, embeddings=embeds, metadatas=all_metas, ids=ids)
#         else:
#             coll.add(documents=chunks, metadatas=all_metas, ids=ids)
#         print(f"Added {len(chunks)} chunks to ChromaDB collection '{coll_name}'.")
#     except Exception as e:
#         print("Error adding to ChromaDB:", e)
#         return {
#             "client_id": client_id,
#             "domain_name": domain_name,
#             "file_id": file_id,
#             "doc_hash": doc_hash,
#             "chunks_total": len(chunks),
#             "chunks_by_type": {},
#             "skipped": True,
#             "reason": str(e),
#         }
#     return {
#         "client_id": client_id,
#         "domain_name": domain_name,
#         "file_id": file_id,
#         "doc_hash": doc_hash,
#         "chunks_total": len(chunks),
#         "chunks_by_type": {},
#         "skipped": False,
#         "reason": "success",
#     }
# """
# pdf_universal_extractor_layout.py

# Universal PDF extractor (Option C: both formats) — robust open-source solution.

# Outputs:
#  - output_folder/images/...
#  - output_folder/page_{n}.json
#  - output_folder/extraction.json

# Optional: uses layoutparser if installed (automatic).
# """

# import os, sys, json, math, traceback, re
# from pathlib import Path
# from typing import List, Dict, Tuple, Optional
# from langchain.text_splitter import RecursiveCharacterTextSplitter
# # Core libs
# import pdfplumber
# import fitz
# from PIL import Image
# import numpy as np
# import pytesseract
# import cv2
# import sys


# # add these imports at top if not already present
# import json
# from typing import Any, Dict

# # local metadata sanitiser (same behaviour as multi_tenant_router._sanitize_metadata)
# def _sanitize_metadata(meta: Dict[str, Any]) -> Dict[str, Any]:
#     """
#     Convert metadata values into JSON-safe/primitive types for downstream storage.
#     Mirrors the implementation used in multi_tenant_router.py to avoid cross-imports.
#     """
#     out: Dict[str, Any] = {}
#     for k, v in (meta or {}).items():
#         if v is None:
#             out[k] = ""
#         elif isinstance(v, (str, int, float, bool)):
#             out[k] = v
#         else:
#             try:
#                 out[k] = json.dumps(v, ensure_ascii=False)
#             except Exception:
#                 out[k] = str(v)
#     return out

#     # embedding helper (copy of multi_tenant_router.get_embedder to avoid circular imports)
# try:
#     from FlagEmbedding import FlagAutoModel
# except Exception:
#     FlagAutoModel = None

# _text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
# def chunk_text(s: str) -> List[str]:
#     s = (s or "").strip()
#     if not s:
#         return []
#     return _text_splitter.split_text(s)


# def clean_text(s: str) -> str:
#     """Clean text by removing excessive spaces and fixing spaced-out characters."""
#     if not s:
#         return ""
    
#     # First, handle spaced-out characters (like "P r o d u c t" -> "Product")
#     # Remove single spaces between single characters, but preserve normal word spacing
#     text = re.sub(r'\b([a-zA-Z])\s+(?=[a-zA-Z]\s+[a-zA-Z])', r'\1', s)
#     text = re.sub(r'\b([a-zA-Z])\s+([a-zA-Z])\b', r'\1\2', text)
    
#     # More aggressive approach for heavily spaced text
#     # If we have more than 3 single-character words in a row, remove spaces between them
#     words = text.split()
#     cleaned_words = []
#     i = 0
#     while i < len(words):
#         if (i < len(words) - 2 and 
#             len(words[i]) == 1 and len(words[i+1]) == 1 and len(words[i+2]) == 1):
#             # Found sequence of single characters, combine them
#             combined = words[i]
#             j = i + 1
#             while j < len(words) and len(words[j]) == 1:
#                 combined += words[j]
#                 j += 1
#             cleaned_words.append(combined)
#             i = j
#         else:
#             cleaned_words.append(words[i])
#             i += 1
    
#     text = ' '.join(cleaned_words)
    
#     # Clean up multiple spaces and normalize whitespace
#     text = re.sub(r"[ \t]+", " ", text).strip()
    
#     # Remove spaces around common punctuation
#     text = re.sub(r'\s*([,.;:!?])\s*', r'\1 ', text)
#     text = re.sub(r'\s+', ' ', text).strip()
    
#     return text


# _embedder = None
# def get_embedder():
#     """
#     Lazily instantiate the embedder (FlagAutoModel) — same behaviour as multi_tenant_router.
#     Keeps the extractor self-contained so we don't need to import multi_tenant_router.
#     """
#     global _embedder
#     if _embedder is None:
#         if FlagAutoModel is None:
#             raise RuntimeError("FlagAutoModel not available; ensure FlagEmbedding is importable")
#         # model name + fp16 are copied from multi_tenant_router
#         _embedder = FlagAutoModel.from_finetuned("BAAI/bge-base-en-v1.5", use_fp16=True)
#     return _embedder



# # Optional improved layout detection
# USE_LAYOUTPARSER = False
# try:
#     import layoutparser as lp
#     # If import succeeded, try to initialize a Detectron2-based model (will be lazy)
#     USE_LAYOUTPARSER = True
# except Exception:
#     USE_LAYOUTPARSER = False

# # ------------------ Settings (tune if needed) ------------------
# LINE_MERGE_TOL = 6.0          # merge words into lines tolerance (pdfplumber)
# GAP_THRESHOLD = 40            # min horizontal gap to consider key/value split (pts)
# X_ALIGN_TOL = 15              # x alignment tolerance for spec-table grouping (pts)
# VERTICAL_ROW_TOL = 25         # vertical adjacency tolerance for spec-table grouping (pts)
# IMAGE_TEXT_DIST_THRESH = 200  # px distance to associate text with image
# OCR_ZOOM = 3.0                # rasterization scale for OCR fallback (3.0 => ~300 DPI)
# # ----------------------------------------------------------------

# def ensure_dir(path: str):
#     Path(path).mkdir(parents=True, exist_ok=True)

# # ------------------ PDFplumber text -> lines ------------------
# def extract_lines_with_words(pdf_path: str, page_index: int, line_merge_tol:float=LINE_MERGE_TOL):
#     lines = []
#     with pdfplumber.open(pdf_path) as pdf:
#         page = pdf.pages[page_index]
#         words = page.extract_words(extra_attrs=["x0","x1","top","bottom"])
#         if not words:
#             return lines
#         words = sorted(words, key=lambda w: (float(w["top"]), float(w["x0"])))
#         current = [words[0]]
#         last_top = float(words[0]["top"])
#         for w in words[1:]:
#             top = float(w["top"])
#             if abs(top - last_top) <= line_merge_tol:
#                 current.append(w)
#             else:
#                 txt = " ".join([c["text"] for c in current]).strip()
#                 x0 = min(float(c["x0"]) for c in current)
#                 x1 = max(float(c["x1"]) for c in current)
#                 topv = min(float(c["top"]) for c in current)
#                 bottomv = max(float(c["bottom"]) for c in current)
#                 words_list = [{"text": c["text"], "x0": float(c["x0"]), "x1": float(c["x1"]), "top": float(c["top"]), "bottom": float(c["bottom"])} for c in current]
#                 lines.append({"text": txt, "bbox": (x0, topv, x1, bottomv), "words": words_list})
#                 current = [w]
#                 last_top = top
#         if current:
#             txt = " ".join([c["text"] for c in current]).strip()
#             x0 = min(float(c["x0"]) for c in current)
#             x1 = max(float(c["x1"]) for c in current)
#             topv = min(float(c["top"]) for c in current)
#             bottomv = max(float(c["bottom"]) for c in current)
#             words_list = [{"text": c["text"], "x0": float(c["x0"]), "x1": float(c["x1"]), "top": float(c["top"]), "bottom": float(c["bottom"])} for c in current]
#             lines.append({"text": txt, "bbox": (x0, topv, x1, bottomv), "words": words_list})
#     return lines

# # ------------------ PyMuPDF image extraction ------------------
# def extract_images_with_fitz(doc: fitz.Document, page_index: int, out_dir: str):
#     images = []
#     page = doc.load_page(page_index)
#     page_dict = page.get_text("dict")
#     idx = 1
#     for block in page_dict.get("blocks", []):
#         if block.get("type") == 1:
#             bbox = tuple(block.get("bbox", (0,0,0,0)))
#             if bbox[2] - bbox[0] <= 0 or bbox[3] - bbox[1] <= 0:
#                 continue
#             clip = fitz.Rect(bbox)
#             try:
#                 pix = page.get_pixmap(clip=clip, alpha=False)
#             except Exception:
#                 pix = page.get_pixmap(alpha=False)
#             out_path = os.path.join(out_dir, f"page{page_index+1}_img{idx}.png")
#             try:
#                 pix.save(out_path)
#             except Exception:
#                 tmp = out_path + ".full.png"
#                 pix.save(tmp)
#                 img = Image.open(tmp)
#                 left, top, right, bottom = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
#                 img.crop((left, top, right, bottom)).save(out_path)
#                 os.remove(tmp)
#             images.append({"path": out_path, "bbox": bbox})
#             idx += 1
#     return images

# # ------------------ pdfplumber real table extraction ------------------
# def extract_real_tables(pdf_path: str, page_index: int):
#     tables = []
#     with pdfplumber.open(pdf_path) as pdf:
#         page = pdf.pages[page_index]
#         try:
#             found = page.find_tables()
#         except Exception:
#             found = []
#         if found:
#             for t in found:
#                 try:
#                     data = t.extract()
#                     if data:
#                         tables.append(data)
#                         continue
#                 except Exception:
#                     pass
#         # fallback
#         try:
#             tbl = page.extract_table()
#             if tbl:
#                 tables.append(tbl)
#         except Exception:
#             pass
#     return tables

# # ------------------ spec (fake table) detection ------------------
# def detect_spec_tables_from_lines(lines: List[Dict], min_rows=2, gap_threshold=GAP_THRESHOLD, x_align_tol=X_ALIGN_TOL):
#     candidates = []
#     for ln in lines:
#         words = ln.get("words", [])
#         if len(words) < 2:
#             continue
#         gaps = []
#         for i in range(len(words)-1):
#             gap = words[i+1]["x0"] - words[i]["x1"]
#             gaps.append((gap, i))
#         if not gaps:
#             continue
#         largest_gap, idx = sorted(gaps, key=lambda x: x[0], reverse=True)[0]
#         if largest_gap < gap_threshold:
#             continue
#         left_words = words[:idx+1]
#         right_words = words[idx+1:]
#         left_text = " ".join([w["text"] for w in left_words]).strip()
#         right_text = " ".join([w["text"] for w in right_words]).strip()
#         left_x0 = min(w["x0"] for w in left_words)
#         right_x0 = min(w["x0"] for w in right_words)
#         candidates.append({"line": ln, "left": left_text, "right": right_text, "left_x0": left_x0, "right_x0": right_x0})
#     # cluster consecutive rows by alignment & vertical adjacency
#     tables = []
#     i = 0
#     while i < len(candidates):
#         cluster = [candidates[i]]
#         j = i + 1
#         while j < len(candidates):
#             prev = candidates[j-1]; cur = candidates[j]
#             left_ok = abs(cur["left_x0"] - prev["left_x0"]) <= x_align_tol
#             right_ok = abs(cur["right_x0"] - prev["right_x0"]) <= x_align_tol
#             prev_top = prev["line"]["bbox"][1]; cur_top = cur["line"]["bbox"][1]
#             vert_gap = abs(cur_top - prev_top)
#             if left_ok and right_ok and vert_gap < VERTICAL_ROW_TOL:
#                 cluster.append(cur); j += 1
#             else:
#                 break
#         if len(cluster) >= min_rows:
#             rows = []; kv = {}
#             x0s = [c["line"]["bbox"][0] for c in cluster]; x1s = [c["line"]["bbox"][2] for c in cluster]
#             top = min(c["line"]["bbox"][1] for c in cluster); bottom = max(c["line"]["bbox"][3] for c in cluster)
#             bbox = (min(x0s), top, max(x1s), bottom)
#             for c in cluster:
#                 rows.append([c["left"], c["right"]])
#                 if c["left"] not in kv:
#                     kv[c["left"]] = c["right"]
#             tables.append({"rows": rows, "kv": kv, "bbox": bbox})
#         i = j if j>i else i+1
#     return tables

# # ------------------ OCR fallback helpers ------------------
# def rasterize_page_image(doc: fitz.Document, page_index: int, zoom=OCR_ZOOM):
#     page = doc.load_page(page_index)
#     mat = fitz.Matrix(zoom, zoom)
#     pix = page.get_pixmap(matrix=mat, alpha=False)
#     img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
#     return img

# def ocr_image_to_words(pil_img: Image.Image):
#     d = pytesseract.image_to_data(pil_img, output_type=pytesseract.Output.DICT)
#     words = []
#     n = len(d['level'])
#     for i in range(n):
#         txt = d['text'][i].strip()
#         if txt == "":
#             continue
#         x = int(d['left'][i]); y = int(d['top'][i]); w = int(d['width'][i]); h = int(d['height'][i])
#         conf = -1
#         try:
#             conf = int(d['conf'][i])
#         except:
#             try:
#                 conf = int(float(d['conf'][i]))
#             except:
#                 conf = -1
#         words.append({"text": txt, "x0": x, "y0": y, "x1": x+w, "y1": y+h, "conf": conf})
#     return words

# def ocr_words_to_lines(words, y_tol=10):
#     if not words:
#         return []
#     words_sorted = sorted(words, key=lambda w: (w['y0'], w['x0']))
#     lines = []
#     current = [words_sorted[0]]; last_y = words_sorted[0]['y0']
#     for w in words_sorted[1:]:
#         if abs(w['y0'] - last_y) <= y_tol:
#             current.append(w)
#         else:
#             txt = " ".join([cw['text'] for cw in current])
#             x0 = min(cw['x0'] for cw in current); x1 = max(cw['x1'] for cw in current)
#             y0 = min(cw['y0'] for cw in current); y1 = max(cw['y1'] for cw in current)
#             words_list = [{"text":cw['text'],"x0":cw['x0'],"x1":cw['x1'],"top":cw['y0'],"bottom":cw['y1']} for cw in current]
#             lines.append({"text": txt, "bbox": (x0, y0, x1, y1), "words": words_list})
#             current = [w]; last_y = w['y0']
#     if current:
#         txt = " ".join([cw['text'] for cw in current])
#         x0 = min(cw['x0'] for cw in current); x1 = max(cw['x1'] for cw in current)
#         y0 = min(cw['y0'] for cw in current); y1 = max(cw['y1'] for cw in current)
#         words_list = [{"text":cw['text'],"x0":cw['x0'],"x1":cw['x1'],"top":cw['y0'],"bottom":cw['y1']} for cw in current]
#         lines.append({"text": txt, "bbox": (x0, y0, x1, y1), "words": words_list})
#     return lines

# # ------------------ OpenCV table grid detection ------------------
# def detect_table_grid_opencv_gray(np_gray):
#     blur = cv2.GaussianBlur(np_gray, (3,3), 0)
#     thr = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 15, 9)
#     horizontal = thr.copy(); vertical = thr.copy()
#     cols = horizontal.shape[1]; horizontal_size = max(10, cols // 30)
#     hor_struct = cv2.getStructuringElement(cv2.MORPH_RECT, (horizontal_size, 1))
#     horizontal = cv2.erode(horizontal, hor_struct, iterations=1); horizontal = cv2.dilate(horizontal, hor_struct, iterations=1)
#     rows = vertical.shape[0]; vertical_size = max(8, rows // 30)
#     ver_struct = cv2.getStructuringElement(cv2.MORPH_RECT, (1, vertical_size))
#     vertical = cv2.erode(vertical, ver_struct, iterations=1); vertical = cv2.dilate(vertical, ver_struct, iterations=1)
#     grid = cv2.add(horizontal, vertical)
#     contours, _ = cv2.findContours(grid, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
#     rects = []
#     for cnt in contours:
#         x,y,w,h = cv2.boundingRect(cnt)
#         if w < 30 or h < 10: continue
#         rects.append((x,y,w,h))
#     if not rects: return []
#     rects = sorted(rects, key=lambda r: (r[1], r[0]))
#     merged = []
#     for r in rects:
#         if not merged:
#             merged.append(r); continue
#         px,py,pw,ph = merged[-1]; x,y,w,h = r
#         if (x <= px+pw+8 and y <= py+ph+8):
#             nx = min(px,x); ny = min(py,y); nw = max(px+pw, x+w) - nx; nh = max(py+ph, y+h) - ny
#             merged[-1] = (nx,ny,nw,nh)
#         else:
#             merged.append(r)
#     merged = sorted(merged, key=lambda r: (r[1], r[0]))
#     return merged

# def ocr_table_cells_from_grid(pil_img, cell_rects):
#     rows_map = {}
#     cells = []
#     for (x,y,w,h) in cell_rects:
#         crop = pil_img.crop((x,y,x+w,y+h))
#         txt = pytesseract.image_to_string(crop).strip()
#         cells.append({"bbox":(x,y,w,h), "text": txt})
#     for c in cells:
#         cy = c["bbox"][1]; found = None
#         for key in list(rows_map.keys()):
#             if abs(key - cy) < 10: found = key; break
#         if found is None: rows_map[cy] = [c]
#         else: rows_map[found].append(c)
#     rows_sorted = []
#     for yk in sorted(rows_map.keys()):
#         row_cells = sorted(rows_map[yk], key=lambda r: r["bbox"][0])
#         rows_sorted.append([c["text"] for c in row_cells])
#     return rows_sorted

# # ------------------ LayoutParser optional block detection ------------------
# def detect_layout_with_layoutparser(pil_img):
#     """
#     If layoutparser is available, attempt to detect blocks (title/text/table/figure).
#     Returns list of blocks: {'type','bbox','score'}
#     This is optional; script falls back gracefully if layoutparser unavailable.
#     """
#     if not USE_LAYOUTPARSER:
#         return []
#     try:
#         # Lazy init of a Detectron2 model from layoutparser zoo (PubLayNet)
#         model = lp.Detectron2LayoutModel(
#             config_path='lp://PubLayNet/faster_rcnn_R_50_FPN_3x/config',
#             model_path='lp://PubLayNet/faster_rcnn_R_50_FPN_3x/model',
#             label_map={0:"Text", 1:"Title", 2:"List", 3:"Table", 4:"Figure"}
#         )
#         image_np = np.array(pil_img)
#         layout = model.detect(image_np)
#         result = []
#         for b in layout:
#             x0,y0,x1,y1 = int(b.block.x_1), int(b.block.y_1), int(b.block.x_2), int(b.block.y_2) if False else (int(b.coordinates[0]), int(b.coordinates[1]), int(b.coordinates[2]), int(b.coordinates[3])) if False else (int(b.x_1), int(b.y_1), int(b.x_2), int(b.y_2))
#             # above coordinate access may vary across versions; use b.coordinates if present:
#             try:
#                 coords = b.coordinates
#                 x0,y0,x1,y1 = int(coords[0]), int(coords[1]), int(coords[2]), int(coords[3])
#             except:
#                 try:
#                     x0,y0,x1,y1 = int(b.x_1), int(b.y_1), int(b.x_2), int(b.y_2)
#                 except:
#                     continue
#             result.append({"type": b.type, "bbox": (x0,y0,x1,y1), "score": float(b.score) if hasattr(b,"score") else None})
#         return result
#     except Exception:
#         # Any error -> return empty and fallback
#         return []

# # ------------------ Combine into semantic page ------------------
# def build_layout_and_semantics(lines, images, real_tables, spec_tables):
#     blocks = []
#     for l in lines:
#         blocks.append({"type":"text", "text": l["text"], "bbox": l["bbox"], "line": l})
#     for img in images:
#         blocks.append({"type":"image", "image": img["path"], "bbox": img["bbox"]})
#     for st in spec_tables:
#         blocks.append({"type":"table_spec", "data": st, "bbox": st.get("bbox")})
#     for rt in real_tables:
#         blocks.append({"type":"table_real", "data": rt, "bbox": None})
#     blocks = sorted(blocks, key=lambda b: (b["bbox"][1] if b.get("bbox") else 1e9))
#     # interpret semantics
#     semantic = []
#     title_found=False; subtitle_found=False
#     text_blocks_only = [b for b in blocks if b["type"]=="text"]
#     for b in blocks:
#         if b["type"]=="text":
#             txt = b["text"].strip()
#             if not title_found:
#                 semantic.append({"type":"title","text":txt}); title_found=True; continue
#             if not subtitle_found:
#                 semantic.append({"type":"subtitle","text":txt}); subtitle_found=True; continue
#             if txt and (txt[0].isdigit() and (len(txt)>1 and txt[1] in ['.',')'])):
#                 semantic.append({"type":"list_item","text":txt})
#             else:
#                 semantic.append({"type":"paragraph","text":txt})
#         elif b["type"]=="image":
#             img_cx = ((b["bbox"][0]+b["bbox"][2])/2.0, (b["bbox"][1]+b["bbox"][3])/2.0)
#             scored = []
#             for t in text_blocks_only:
#                 tcx = ((t["bbox"][0]+t["bbox"][2])/2.0, (t["bbox"][1]+t["bbox"][3])/2.0)
#                 dist = math.hypot(img_cx[0]-tcx[0], img_cx[1]-tcx[1])
#                 scored.append((dist, t["text"]))
#             scored.sort(key=lambda x: x[0])
#             related = [s[1] for s in scored if s[0] < IMAGE_TEXT_DIST_THRESH][:6]
#             caption = ""
#             for r in related:
#                 low=r.lower()
#                 if low.startswith("fig") or ("fig" in low and len(r)<40):
#                     caption = r; break
#             semantic.append({"type":"figure","image":b["image"], "caption":caption, "related_text":[r for r in related if r!=caption]})
#         elif b["type"]=="table_spec":
#             semantic.append({"type":"table_spec","rows":b["data"]["rows"], "kv":b["data"]["kv"], "bbox":b["data"].get("bbox")})
#         elif b["type"]=="table_real":
#             semantic.append({"type":"table_real","data":b["data"]})
#     return semantic

# # ------------------ per-page pipeline ------------------
# def extract_page(pdf_path, doc_fitz, page_index, images_dir, do_ocr=False):
#     # 1. try pdfplumber text extraction
#     lines = extract_lines_with_words(pdf_path, page_index)
#     # 2. try image extraction via fitz
#     images = extract_images_with_fitz(doc_fitz, page_index, images_dir)
#     # 3. real tables via pdfplumber
#     real_tables = extract_real_tables(pdf_path, page_index)
#     # 4. spec tables from lines
#     spec_tables = detect_spec_tables_from_lines(lines)
#     # 5. If lines empty (pdfplumber failed) OR no useful data -> OCR fallback
#     used_ocr = False
#     if (not lines) or (not spec_tables and not real_tables and not images):
#         used_ocr = True
#         pil_img = rasterize_page_image(doc_fitz, page_index, zoom=OCR_ZOOM)
#         ocr_words = ocr_image_to_words(pil_img)
#         ocr_lines = ocr_words_to_lines(ocr_words)
#         # detect grid with OpenCV
#         np_gray = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2GRAY)
#         cell_rects = detect_table_grid_opencv_gray(np_gray)
#         image_table_rows = []
#         if cell_rects:
#             image_table_rows = ocr_table_cells_from_grid(pil_img, cell_rects)
#             if image_table_rows:
#                 real_tables = real_tables + [image_table_rows]
#         # spec tables from OCR lines
#         spec_from_ocr = detect_spec_tables_from_lines(ocr_lines)
#         if spec_from_ocr:
#             spec_tables = spec_tables + spec_from_ocr
#         # use OCR lines as 'lines' for semantic layout building
#         lines = ocr_lines
#         # optionally save the rasterized page image for debugging
#         saved_img_path = os.path.join(images_dir, f"page{page_index+1}_raster.png")
#         try:
#             pil_img.save(saved_img_path)
#             images.append({"path": saved_img_path, "bbox": (0,0,pil_img.width, pil_img.height)})
#         except Exception:
#             pass
#     # 6. Optional: improved block detection via layoutparser if available
#     layout_blocks = []
#     if USE_LAYOUTPARSER:
#         try:
#             pil_img = rasterize_page_image(doc_fitz, page_index, zoom=1.5)
#             layout_blocks = detect_layout_with_layoutparser(pil_img)
#             # We are not strictly depending on layoutparser output, but we could use it to refine title/figure detection.
#         except Exception:
#             layout_blocks = []
#     # 7. build semantic layout
#     semantic = build_layout_and_semantics(lines, images, real_tables, spec_tables)
#     # 8. OCR images if requested
#     if do_ocr:
#         for block in semantic:
#             if block["type"]=="figure":
#                 try:
#                     block["ocr_text"] = pytesseract.image_to_string(Image.open(block["image"])).strip()
#                 except Exception:
#                     block["ocr_text"] = ""
#     return {
#         "page_index": page_index,
#         "used_ocr_fallback": used_ocr,
#         "semantic_blocks": semantic,
#         "raw_lines": lines,
#         "images": images,
#         "real_tables": real_tables,
#         "spec_tables": spec_tables,
#         "layoutparser_blocks": layout_blocks
#     }

# # ------------------ CLI main ------------------
# def pdf_content_summary(pdf_path: str, client_id: str, domain_name: str, file_id: str = None, doc_hash: str = None, do_ocr: bool = False, output_dir: str = None):
#     """
#     Extracts all pages from a PDF, aggregates semantic data, and ingests into ChromaDB using ingest_extracted_pdf_output.
#     Returns ingestion summary.
#     """
#     #rom .multi_tenant_router import ingest_extracted_pdf_output, get_embedder, _sanitize_metadata, collection_lock, _get_collection, _exists_by_doc_hash
#     import fitz
#     import os
#     from pathlib import Path
#     import hashlib
#     import asyncio
#     import json

#     # Helper to hash file if not provided
#     def file_hash(p: str) -> str:
#         try:
#             st = os.stat(p)
#             base = f"{str(p)}::{st.st_size}::{int(st.st_mtime)}"
#             return hashlib.sha1(base.encode("utf-8")).hexdigest()
#         except FileNotFoundError:
#             return hashlib.sha1(str(p).encode("utf-8")).hexdigest()


#     if not os.path.isfile(pdf_path):
#         raise FileNotFoundError(f"PDF not found: {pdf_path}")
#     if doc_hash is None:
#         doc_hash = file_hash(pdf_path)
#     # Assign file_id if not provided
#     if file_id is None:
#         file_id = Path(pdf_path).stem
#     if output_dir is None:
#         output_dir = os.path.join(os.path.dirname(pdf_path), "output_scanned")
#     Path(output_dir).mkdir(parents=True, exist_ok=True)
#     images_dir = os.path.join(output_dir, "images")
#     Path(images_dir).mkdir(parents=True, exist_ok=True)

#     doc = fitz.open(pdf_path)
#     pages = len(doc)
#     all_semantic_blocks = []
#     all_metas = []
#     c_text = c_table = c_image = 0
#     pages_out = []   # collect extract_page() results for each page
#     final_dict = {"text": [], "table": [], "images": [],"real_table_text": [] ,"real_image": []  }

#     # Collect all page-wise semantic blocks
#     for p in range(pages):

#         res = extract_page(pdf_path, doc, p, images_dir, do_ocr=do_ocr)
#         pages_out.append(res)   # store page-level result
#         # For ingestion, treat each block as a chunk
#         for i, block in enumerate(res.get("semantic_blocks", [])):
#             chunk_type = block.get("type")
#             if chunk_type in {"title", "subtitle", "paragraph"} and block.get("text"):
#                 # Clean the text to fix spaced-out characters
#                 cleaned_text = clean_text(block["text"])
#                 if cleaned_text and len(cleaned_text.strip()) > 2:  # Only add meaningful text
#                     all_semantic_blocks.append({"text": cleaned_text})
#                     meta = {
#                         "type": "text",
#                         "idx": i,
#                         "block_type": chunk_type,
#                         "client_id": client_id,
#                         "domain_name": domain_name,
#                         "file_id": file_id,
#                         "doc_hash": doc_hash,
#                         "page_index": p,
#                     }
#                     all_metas.append(_sanitize_metadata(meta))
#                     c_text += 1
#             elif chunk_type == "figure" and block.get("image"):
#                 all_semantic_blocks.append({"images": f"Figure:{block['image']}"})
#                 meta = {
#                     "type": "figure",
#                     "idx": i,
#                     "client_id": client_id,
#                     "domain_name": domain_name,
#                     "file_id": file_id,
#                     "doc_hash": doc_hash,
#                     "page_index": p,
#                     "image": block.get("image"),
#                     "caption": block.get("caption"),
#                     "related_text": block.get("related_text"),
#                 }
#                 all_metas.append(_sanitize_metadata(meta))
#                 c_image += 1
#             elif chunk_type == "table_spec":
#                 table_text = json.dumps(block.get("rows", []), ensure_ascii=False)
#                 all_semantic_blocks.append({"table":table_text})
#                 meta = {
#                     "type": "table",
#                     "table_type": "spec",
#                     "idx": i,
#                     "client_id": client_id,
#                     "domain_name": domain_name,
#                     "file_id": file_id,
#                     "doc_hash": doc_hash,
#                     "page_index": p,
#                     "bbox": block.get("bbox"),
#                     "kv": block.get("kv"),
#                 }
#                 all_metas.append(_sanitize_metadata(meta))
#                 c_table += 1
#             elif chunk_type == "table_real":
#                 table_text = json.dumps(block.get("data", []), ensure_ascii=False)
#                 all_semantic_blocks.append({"real_table_text":table_text})
#                 meta = {
#                     "type": "table",
#                     "table_type": "real",
#                     "idx": i,
#                     "client_id": client_id,
#                     "domain_name": domain_name,
#                     "file_id": file_id,
#                     "doc_hash": doc_hash,
#                     "page_index": p,
#                 }
#                 all_metas.append(_sanitize_metadata(meta))
#                 c_table += 1

#         # Also add images from res["images"]
#         for im_idx, im in enumerate(res.get("images", [])):
#             all_semantic_blocks.append({"real_image":f"Image:{im.get('path')}"})
#             meta = {
#                 "type": "image",
#                 "idx": im_idx,
#                 "client_id": client_id,
#                 "domain_name": domain_name,
#                 "file_id": file_id,
#                 "doc_hash": doc_hash,
#                 "page_index": p,
#                 "path": im.get("path"),
#                 "bbox": im.get("bbox"),
#             }
#             all_metas.append(_sanitize_metadata(meta))
#             c_image += 1

#     for d in all_semantic_blocks:
#         for key in final_dict:
#             if key in d:
#                 final_dict[key].append(d[key])

#     # ========== NEW: ADD 100% OCR RAW TEXT ==========
#     final_dict["ocr_raw"] = []  # New category for raw OCR
#     print("----------------")
#     print(f"Final dict keys before OCR_RAW addition: {list(final_dict.keys())}")

    

#     # Collect ALL raw OCR text from pages (used_ocr=True pages)
#     for p in range(pages):
#         page_res = pages_out[p]  # From earlier extraction
#         if page_res.get("used_ocr_fallback", False):
#             # Raw OCR lines (before ANY cleaning/chunking)
#             raw_ocr_lines = []
#             for line in page_res.get("raw_lines", []):
#                 raw_ocr_lines.append(line.get("text", ""))
#             if raw_ocr_lines:
#                 final_dict["ocr_raw"].append({
#                     "page": p+1,
#                     "used_ocr": True,
#                     "lines": raw_ocr_lines,
#                     "full_text": " ".join(raw_ocr_lines),
#                     "char_count": len(" ".join(raw_ocr_lines))
#                 })
        
#         # ALSO add native text pages (for 100% coverage)
#         else:
#             raw_lines = page_res.get("raw_lines", [])
#             if raw_lines:
#                 final_dict["ocr_raw"].append({
#                     "page": p+1,
#                     "used_ocr": False,
#                     "lines": [line.get("text", "") for line in raw_lines],
#                     "full_text": " ".join([line.get("text", "") for line in raw_lines]),
#                     "char_count": len(" ".join([line.get("text", "") for line in raw_lines]))
#                 })

#     print(f"✅ Added OCR_RAW: {len(final_dict['ocr_raw'])} pages")
#     print("OCR_RAW sample (first 3 pages): ")
#     print(json.dumps(final_dict['ocr_raw'][:3], indent=2, ensure_ascii=False) )
#     print(f"📊 Coverage: Native={sum(1 for x in final_dict['ocr_raw'] if not x['used_ocr'])} | OCR={sum(1 for x in final_dict['ocr_raw'] if x['used_ocr'])}")            

#     print("final_dict keys after OCR_RAW addition:", list(final_dict.keys()))
#     print("---------------")
#     with open(os.path.join(output_dir, "final_dict.json"), "w", encoding="utf-8") as f:
#         json.dump(final_dict, f, indent=2, ensure_ascii=False)
#     print("final_dict saved to final_dict.json")
    
#     print("---------------")
    
#     print("Raw final_dict built successfully.")
#     print("---------------")

#     # Process the final_dict to create clean chunks for vector ingestion
#     all_text_content = []
    
#     # Collect and clean all text content from final_dict
#     for text_item in final_dict.get("text", []):
#         if text_item and text_item.strip():
#             # Apply aggressive text cleaning to fix spaced-out characters
#             cleaned_item = clean_text(text_item.strip())
#             if cleaned_item and len(cleaned_item) > 2:  # Only add meaningful text
#                 all_text_content.append(cleaned_item)
    
#     for table_item in final_dict.get("table", []):
#         if table_item and table_item.strip():
#             cleaned_item = clean_text(str(table_item).strip())
#             if cleaned_item:
#                 all_text_content.append(cleaned_item)
    
#     for real_table_item in final_dict.get("real_table_text", []):
#         if real_table_item and real_table_item.strip():
#             cleaned_item = clean_text(str(real_table_item).strip())
#             if cleaned_item:
#                 all_text_content.append(cleaned_item)
    
#     # Clean and chunk the combined text content
#     chunks = []
#     for content in all_text_content:
#         if content and len(content.strip()) > 2:  # Skip very short content
#             content_chunks = chunk_text(content)
#             # Filter out chunks that are too short or seem like OCR errors
#             valid_chunks = [chunk for chunk in content_chunks 
#                           if len(chunk.strip()) > 10 and not re.match(r'^[\s\W]*$', chunk)]
#             chunks.extend(valid_chunks)
    
#     print(f"Generated {len(chunks)} text chunks from final_dict")

#     # Optionally save the processed data for debugging
#     output_path = os.path.join(output_dir, "processed_chunks.json")
#     with open(output_path, "w", encoding="utf-8") as f:
#         json.dump({
#             "final_dict": final_dict,
#             "processed_chunks": chunks,
#             "chunk_count": len(chunks)
#         }, f, indent=2, ensure_ascii=False)
#     print(f"Processed data saved → {output_path}")

#     if not chunks:
#         print("No chuncks")
#         return {
#             "client_id": client_id,
#             "domain_name": domain_name,
#             "file_id": file_id,
#             "doc_hash": doc_hash,
#             "chunks_total": 0,
#             "chunks_by_type": {"text": 0, "table": 0, "image": 0},
#             "skipped": True,
#             "reason": "no content",
#         }

#     # Embed all chunks at once
#     # ---------------------- produce embeddings (optional) ----------------------
#     embeds = []
#     # try:
#     #     if chunks:
#     #         # Guarded call to the embedder; if it fails we continue and return structured output without embeddings.
#     #         print("----------##########----------------")
#     #         print("generating embeddings for", len(chunks), "chunks...")
#     #         embeds = asyncio.run(asyncio.to_thread(get_embedder().encode, chunks))
#     #         print(f"Generated {len(embeds)} embeddings of dimension {len(embeds[0]) if embeds else 0}.")
#     #         print("embeddings generated successfully.")
#     #         print("----------##########----------------")
#     # except Exception as e:
#     #     # don't fail the extraction just because embedding failed
#     #     print("Warning: embedding generation failed in pdf_universal_extractor_layout:", e)
#     #     embeds = []

#     ids = [f"{doc_hash}:{file_id}:{i}" for i in range(len(chunks))]
#     print("semantic chunks prepared for ingestion.")
#     print("---------------")
#     #print("semantic chunks :", chunks)
    

#     # Return structured extraction result with both raw data and processed chunks
#     # The ingest_extracted_pdf_output function can handle both structured pages and flat chunks
#     return {
#         "client_id": client_id,
#         "domain_name": domain_name,
#         "file_id": file_id,
#         "doc_hash": doc_hash,
#         "pages_count": pages,
#         "pages": pages_out,                 # <-- preserve page-wise structure with semantic_blocks as dicts
#         "final_dict": final_dict,           # <-- raw categorized data (text, table, images, etc.)
#         "semantic_blocks_flat": {"clean_data": chunks},  # <-- processed and chunked text for embedding
#         "metadatas": all_metas,
#         "embeddings_ids": ids,
#         "embeddings": embeds,               # may be empty if embedder failed
#         "chunks_total": len(chunks),
#         "chunks_by_type": {"text": c_text, "table": c_table, "image": c_image},
#         "skipped": False,
#     }

#     return asyncio.run(ingest())

# def main():
#     if len(sys.argv) < 3:
#         print("Usage: python3 pdf_universal_extractor_layout.py input.pdf output_folder [--ocr]")
#         sys.exit(1)
#     pdf_path = sys.argv[1]; out_dir = sys.argv[2]; do_ocr = ("--ocr" in sys.argv[3:])
#     if not os.path.isfile(pdf_path):
#         print("Input PDF not found:", pdf_path); sys.exit(1)
#     ensure_dir(out_dir); images_dir = os.path.join(out_dir, "images"); ensure_dir(images_dir)
#     doc = fitz.open(pdf_path); pages = len(doc)
#     combined = {"source": os.path.abspath(pdf_path), "pages": []}
#     for p in range(pages):
#         print(f"[{p+1}/{pages}] processing...")
#         try:
#             res = extract_page(pdf_path, doc, p, images_dir, do_ocr=do_ocr)
#             if p==6:
#                 print(res)
#                 print("---------------")
#                 print(type(res))
#                 print("Done with page", p+1)
#                 print(res.keys())
#                 print("-----------")
#                 for k,v in res.items():
#                     print(f"{k}: {v}")
#                     print("-------------------")
#                 sys.exit(0)
#         except Exception as e:
#             print("Error processing page", p+1, e)
#             traceback.print_exc()
#             res = {"page_index": p, "error": str(e)}
#         # write per-page json
#         page_path = os.path.join(out_dir, f"page_{p+1}.json")
#         with open(page_path, "w", encoding="utf-8") as f:
#             json.dump(res, f, indent=2, ensure_ascii=False)
#         combined["pages"].append(res)
#     combined_path = os.path.join(out_dir, "extraction.json")
#     with open(combined_path, "w", encoding="utf-8") as f:
#         json.dump(combined, f, indent=2, ensure_ascii=False)
#     print("Done. Results in", out_dir)

# if __name__ == "__main__":
#     main()
