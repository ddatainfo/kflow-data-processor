import os
import fitz  # PyMuPDF
import torch
import pytesseract
import json
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps, ImageDraw
from transformers import DetrImageProcessor, TableTransformerForObjectDetection
from shapely.geometry import box as shapely_box
import re
import logging
from typing import List, Dict, Tuple, Any
from pathlib import Path
#from typing  import List, Dict, Any
from common_io import flatten_table   # ← from common_io.py


# Setup logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

class TableDetector:
    def __init__(self, pdf_path: str, output_root: str, zoom: int = 3, min_table_threshold: float = 0.45, iou_merge_threshold: float = 0.5):
        self.pdf_path = pdf_path
        self.output_root = output_root
        os.makedirs(output_root, exist_ok=True)
        self.zoom = zoom
        self.min_table_threshold = min_table_threshold
        self.iou_merge_threshold = iou_merge_threshold
        logging.info("🔍 Loading detection model...")
        self.det_proc = DetrImageProcessor.from_pretrained("microsoft/table-transformer-detection")
        self.det_model = TableTransformerForObjectDetection.from_pretrained("microsoft/table-transformer-detection")

    def convert_pdf_to_images(self) -> List[Tuple[int, Image.Image]]:
        doc = fitz.open(self.pdf_path)
        images = []
        for page_num in range(len(doc)):
            mat = fitz.Matrix(self.zoom, self.zoom)
            pix = doc.load_page(page_num).get_pixmap(matrix=mat)
            img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            images.append((page_num + 1, img))
        doc.close()
        return images

    def is_valid_table_shape(self, box: List[int], min_ar: float = 0.5, max_ar: float = 5.0, min_area: int = 5000) -> bool:
        x0, y0, x1, y1 = box
        width = x1 - x0
        height = y1 - y0
        if height == 0 or width == 0:
            return False
        ar = width / height
        area = width * height
        return min_ar <= ar <= max_ar and area >= min_area

    def is_text_dense_enough(self, image: Image.Image, box: List[int], min_lines: int = 2, min_words: int = 3) -> bool:
        crop = image.crop(box)
        text = pytesseract.image_to_string(crop, config="--psm 6")
        lines = [l.strip() for l in text.splitlines() if l.strip()]
        word_count = sum(len(l.split()) for l in lines)
        return len(lines) >= min_lines and word_count >= min_words

    def is_not_a_real_table(self, image: Image.Image, box: List[int]) -> bool:
        crop = image.crop(box)
        text = pytesseract.image_to_string(crop, config="--psm 6")
        lines = [l.strip() for l in text.splitlines() if l.strip()]
        if len(lines) < 2:
            return True
        word_counts = [len(l.split()) for l in lines]
        avg_wc = sum(word_counts) / len(word_counts) if word_counts else 0
        wc_std = np.std(word_counts) if word_counts else 0
        unique_words = set(word for l in lines for word in l.split())
        is_code_like = all(len(set(l)) < 15 for l in lines[:4])
        is_bullet_like = sum(l.startswith(("-", "*", "•")) for l in lines) > len(lines) * 0.5
        high_repetition = len(unique_words) < avg_wc * 1.5
        bullet_or_code = is_bullet_like or is_code_like
        extremely_uniform = wc_std < 1 and avg_wc > 6
        short_and_repetitive = avg_wc < 3 and high_repetition
        #header_miss = not self.looks_like_table_header(lines[0]) if lines else True
        #return bullet_or_code or extremely_uniform or short_and_repetitive or header_miss
        return bullet_or_code or extremely_uniform or short_and_repetitive



    def score_table_confidence(self, image: Image.Image, box: List[int]) -> int:
        crop = image.crop(box)
        text = pytesseract.image_to_string(crop, config="--psm 6")
        lines = [l.strip() for l in text.splitlines() if l.strip()]
        word_counts = [len(l.split()) for l in lines]
        avg_wc = sum(word_counts) / len(word_counts) if word_counts else 0
        wc_std = np.std(word_counts) if word_counts else 0
        unique_words = set(word for l in lines for word in l.split())

        score = 0
        if len(lines) >= 2 and avg_wc >= 2:
            score += 1
        if wc_std >= 1.0:
            score += 1
        if len([l for l in lines if len(l.split()) > 6]) < len(lines) * 0.7:
            score += 1
        if all(len(set(l)) > 10 for l in lines[:3]):
            score += 1
        if self.has_clear_grid_lines(crop):
            score += 1  # New: bonus for grid-based layout
        if lines and self.looks_like_table_header(lines[0]):
            score += 1  # New: bonus for header keyword match
        return score

    def merge_overlapping_boxes(self, boxes: List[List[int]]) -> List[List[int]]:
        merged = []
        for box in boxes:
            new_box = shapely_box(*box)
            merged_flag = False
            for i, existing in enumerate(merged):
                iou = new_box.intersection(existing).area / new_box.union(existing).area
                if iou > self.iou_merge_threshold or new_box.distance(existing) < 40:
                    merged[i] = merged[i].union(new_box)
                    merged_flag = True
                    break
            if not merged_flag:
                merged.append(new_box)
        return [list(map(int, b.bounds)) for b in merged]
    
    def expand_box(self, box: List[int], image: Image.Image, pad_w: int = 20, pad_h: int = 10) -> List[int]:
        x0, y0, x1, y1 = box
        w, h = image.size
        return [
            max(0, x0 - pad_w),
            max(0, y0 - pad_h),
            min(w, x1 + pad_w),
            min(h, y1 + pad_h)
        ]



    def detect_tables(self, table_count: int) -> Tuple[List[Tuple[int, Image.Image, List[int], int]], int]:
        pdf_images = self.convert_pdf_to_images()
        all_tables = []
        
        for page_num, image in pdf_images:
            logging.info(f"📄 Detecting tables on Page {page_num}...")
            inputs = self.det_proc(images=image, return_tensors="pt")
            #print the output here compare here and remove here 
            with torch.no_grad():
                outputs = self.det_model(**inputs)
            
            w, h = image.size
            results = self.det_proc.post_process_object_detection(outputs, threshold=self.min_table_threshold, target_sizes=[(h, w)])[0]
            raw_boxes = [
                list(map(int, box.tolist()))
                for score, label, box in zip(results["scores"], results["labels"], results["boxes"])
                if self.det_model.config.id2label[label.item()] == "table" and score >= self.min_table_threshold
            ]
            
            filtered_boxes = []
            for box in raw_boxes:
                score = self.score_table_confidence(image, box)
                if (
                    self.is_valid_table_shape(box)
                    and self.is_text_dense_enough(image, box, min_lines=1, min_words=2)
                    #and not self.is_not_a_real_table(image, box)
                    and score >= 3  # Accepts wider range of valid-looking tables
                ):
                    logging.info(f"✅ Accepted box {box} with score {score}")
                    filtered_boxes.append(box)
                else:
                    logging.info(f"❌ Rejected box {box} with score {score}")

            
            final_boxes = self.merge_overlapping_boxes(filtered_boxes)
            
            for box in final_boxes:
                table_count += 1
                expanded_box = self.expand_box(box, image)
                cropped = image.crop(expanded_box)
                padded = self.pad_image(cropped)
                crop_fname = f"image_{table_count}_cropped.png"
                padded.save(os.path.join(self.output_root, crop_fname))
                logging.info(f"💾 Saved cropped table image: {crop_fname}")
                all_tables.append((page_num, padded, box, table_count))
        
        return all_tables, table_count

    def pad_image(self, image: Image.Image, padding_px: int = 80) -> Image.Image:
        w, h = image.size
        new_img = Image.new("RGB", (w + 2*padding_px, h + 2*padding_px), "white")
        new_img.paste(image, (padding_px, padding_px))
        return new_img
    
    
    def has_clear_grid_lines(self, image: Image.Image, threshold: float = 0.1) -> bool:
        np_img = np.array(image.convert("L"))
        horizontal_edges = np.sum(np.abs(np.diff(np_img, axis=1)) > 30, axis=1)
        vertical_edges = np.sum(np.abs(np.diff(np_img, axis=0)) > 30, axis=0)
        h_density = np.sum(horizontal_edges > np.mean(horizontal_edges)) / len(horizontal_edges)
        v_density = np.sum(vertical_edges > np.mean(vertical_edges)) / len(vertical_edges)
        return h_density > threshold and v_density > threshold


    def looks_like_table_header(self, text: str) -> bool:
        keywords = ["qty", "quantity", "rate", "amount", "unit", "description", "total", "cost", "sr.", "no.", "price", "charge", "date", "item"]
        text = text.lower()
        return any(kw in text for kw in keywords)



class TableStructureRecognizer:
    def __init__(self, output_root: str, snap_threshold_scale: float = 0.015):
        self.output_root = output_root
        self.snap_threshold_scale = snap_threshold_scale
        logging.info("🔍 Loading structure recognition model...")
        self.struct_proc = DetrImageProcessor.from_pretrained("microsoft/table-transformer-structure-recognition")
        self.struct_model = TableTransformerForObjectDetection.from_pretrained("microsoft/table-transformer-structure-recognition")

    def enhance_low_quality_image(self, crop: Image.Image) -> Image.Image:
        # crop = crop.convert("L")
        # crop = ImageOps.invert(crop)
        # crop = ImageEnhance.Contrast(crop).enhance(2.5)
        # crop = ImageEnhance.Sharpness(crop).enhance(2.0)
        # crop = crop.filter(ImageFilter.MedianFilter(size=3))
        # return crop
        crop = crop.convert("L")  # Grayscale
        crop = ImageOps.autocontrast(crop)
        crop = ImageEnhance.Contrast(crop).enhance(1.8)
        crop = ImageEnhance.Sharpness(crop).enhance(2.5)
        crop = crop.filter(ImageFilter.MedianFilter(size=3))
        return crop

    def clean_ocr_text(self, text: str) -> str:
        text = re.sub(r"(\d)([a-zA-Z])", r"\1 \2", text)
        text = re.sub(r"[|*\"\u00a2'()\[\]{}®]", "", text)
        text = re.sub(r"\s{2,}", " ", text).strip()
        return text

    def extract_ocr_text(self, crop: Image.Image) -> str:
        try:
            # crop = self.enhance_low_quality_image(crop)
            # text = pytesseract.image_to_string(crop, config="--psm 6 --oem 3")
            # text = re.sub(r"\n+", " ", text)
            # return self.clean_ocr_text(text)
            crop = self.enhance_low_quality_image(crop)

            w, h = crop.size
            aspect_ratio = w / h if h != 0 else 1
            psm_mode = "7" if aspect_ratio > 2.5 or w < 120 else "6"
            config = f"--psm {psm_mode} --oem 3"
            text = pytesseract.image_to_string(crop, config=config)
            text = re.sub(r"\n+", " ", text)
            return self.clean_ocr_text(text)
        except Exception as e:
            logging.warning(f"OCR failed: {e}")
            return ""

    def snap_to_nearest(self, pixel: int, anchors: List[int], threshold: int) -> int:
        if not anchors:
            return pixel
        closest = min(anchors, key=lambda a: abs(a - pixel))
        if abs(pixel - closest) <= threshold:
            return closest
        return pixel

    def iou(self, boxA: List[int], boxB: List[int]) -> float:
        bA = shapely_box(*boxA)
        bB = shapely_box(*boxB)
        return bA.intersection(bB).area / bA.union(bB).area

    def remove_duplicate_boxes(self, boxes: List[List[int]], iou_threshold: float = 0.98) -> List[List[int]]:
        final = []
        for b in boxes:
            if not final:
                final.append(b)
                continue
            is_duplicate = False
            for f in final:
                iou_val = self.iou(b, f)
                b_area = (b[2] - b[0]) * (b[3] - b[1])
                f_area = (f[2] - f[0]) * (f[3] - f[1])
                area_ratio = min(b_area, f_area) / max(b_area, f_area)
                if iou_val > iou_threshold and area_ratio > 0.85:
                    is_duplicate = True
                    break
            if not is_duplicate:
                final.append(b)
        return final

    def is_within_spanning_cell(self, x0: int, y0: int, x1: int, y1: int, spanning_cells: List[List[int]]) -> Tuple[bool, List[int], List[int]]:
        for span_box in spanning_cells:
            sx0, sy0, sx1, sy1 = span_box
            if x0 >= sx0 and x1 <= sx1 and y0 >= sy0 and y1 <= sy1:
                return True, span_box, [sx0, sy0, sx1, sy1]
        return False, None, None

    def merge_cells_in_row(self, row: List[str], col_boxes: List[List[int]], spanning_cells: List[List[int]], image: Image.Image) -> List[str]:
        merged_row = []
        col_idx = 0
        while col_idx < len(row):
            x0, y0 = col_boxes[col_idx][0], col_boxes[col_idx][1]
            x1, y1 = col_boxes[col_idx][2], col_boxes[col_idx][3]
            is_spanning, span_box, span_coords = self.is_within_spanning_cell(x0, y0, x1, y1, spanning_cells)
            if is_spanning:
                crop = image.crop(span_coords)
                text = self.extract_ocr_text(crop)
                merged_row.append(text)
                while col_idx + 1 < len(row) and col_boxes[col_idx + 1][0] < span_coords[2]:
                    col_idx += 1
            else:
                if col_idx + 1 < len(row) and "pere" in row[col_idx + 1].lower():
                    combined_text = f"{row[col_idx]} {row[col_idx + 1].replace('pere', 'Ampere')}"
                    merged_row.append(self.clean_ocr_text(combined_text))
                    col_idx += 1
                else:
                    merged_row.append(row[col_idx])
            col_idx += 1
        return merged_row

    def draw_table_structure(self, image: Image.Image, row_boxes: List[List[int]], col_boxes: List[List[int]], spanning_cells: List[List[int]]) -> Image.Image:
        img_draw = image.copy()
        draw = ImageDraw.Draw(img_draw)
        for row_box in row_boxes:
            for col_box in col_boxes:
                x0 = max(row_box[0], col_box[0])
                y0 = max(row_box[1], col_box[1])
                x1 = min(row_box[2], col_box[2])
                y1 = min(row_box[3], col_box[3])
                if x1 - x0 < 2 or y1 - y0 < 2:
                    continue
                draw.rectangle((x0, y0, x1, y1), outline="green", width=1)
        for span_box in spanning_cells:
            draw.rectangle(span_box, outline="red", width=2)
        return img_draw
    
    def detect_alignment(self, image: Image.Image) -> str:
        """Detect horizontal text alignment: left, center, or right."""
        np_img = np.array(image.convert("L"))
        threshold = 180
        binary = np.where(np_img < threshold, 1, 0)

        col_sums = binary.sum(axis=0)
        total = col_sums.sum()

        if total == 0:
            return "unknown"

        left = col_sums[:len(col_sums)//3].sum()
        center = col_sums[len(col_sums)//3:2*len(col_sums)//3].sum()
        right = col_sums[2*len(col_sums)//3:].sum()

        max_zone = max(left, center, right)
        if max_zone == left:
            return "left"
        elif max_zone == center:
            return "center"
        else:
            return "right"


    def extract_table_structure(self, image: Image.Image, box: List[int], page_num: int, table_idx: int) -> Tuple[Dict[str, List[str]], Image.Image]:
        w, h = image.size
        encoding = self.struct_proc(images=image, return_tensors="pt")
        with torch.no_grad():
            outputs = self.struct_model(**encoding)
        
        table_area = w * h
        label_thresholds = {
            "table row": max(0.50, 0.55 - (table_area / 1e6)),
            "table column": max(0.60, 0.65 - (table_area / 1e6)),
            "table column header": max(0.65, 0.70 - (table_area / 1e6)),
            "table spanning cell": max(0.35, 0.40 - (table_area / 1e6))
        }
        
        results = self.struct_proc.post_process_object_detection(
            outputs, threshold=min(label_thresholds.values()), target_sizes=[(h, w)]
        )[0]
        
        initial_row_anchors, initial_col_anchors = [], []
        anchor_boxes = []
        for score, label, box in zip(results["scores"], results["labels"], results["boxes"]):
            label_name = self.struct_model.config.id2label[int(label)]
            if label_name not in label_thresholds or score < label_thresholds[label_name]:
                continue
            box = list(map(int, box.tolist()))
            anchor_boxes.append((score, label_name, box))
            if label_name == "table row":
                initial_row_anchors.append(box[1])
                initial_row_anchors.append(box[3])
            elif label_name == "table column":
                initial_col_anchors.append(box[0])
                initial_col_anchors.append(box[2])
        
        initial_row_anchors = sorted(list(set(initial_row_anchors)))
        initial_col_anchors = sorted(list(set(initial_col_anchors)))
        
        snap_threshold = int(max(5, min(w, h) * self.snap_threshold_scale))
        
        row_boxes, col_boxes, spanning_cells = [], [], []
        for score, label_name, box in anchor_boxes:
            if label_name not in label_thresholds or score < label_thresholds[label_name]:
                continue
            box = list(map(int, box))
            box[0] = self.snap_to_nearest(box[0], initial_col_anchors, snap_threshold)
            box[2] = self.snap_to_nearest(box[2], initial_col_anchors, snap_threshold)
            box[1] = self.snap_to_nearest(box[1], initial_row_anchors, snap_threshold)
            box[3] = self.snap_to_nearest(box[3], initial_row_anchors, snap_threshold)
            if label_name == "table row":
                row_boxes.append(box)
            elif label_name == "table column":
                col_boxes.append(box)
            elif label_name == "table spanning cell":
                spanning_cells.append(box)
        
        row_boxes = self.remove_duplicate_boxes(row_boxes)
        col_boxes = self.remove_duplicate_boxes(col_boxes)
        row_boxes.sort(key=lambda b: b[1])
        col_boxes.sort(key=lambda b: b[0])
        
        if not row_boxes or not col_boxes:
            logging.warning("No valid rows or columns detected. Returning empty table.")
            return {}, image
        
        grid = []
        spanning_cell_texts = {}

        for row_box in row_boxes:
            row = []
            for col_box in col_boxes:
                x0 = max(row_box[0], col_box[0])
                y0 = max(row_box[1], col_box[1])
                x1 = min(row_box[2], col_box[2])
                y1 = min(row_box[3], col_box[3])
                if x1 - x0 < 2 or y1 - y0 < 2:
                    row.append({"text": "", "align": "unknown"})
                    continue

                is_spanning, span_box, span_coords = self.is_within_spanning_cell(x0, y0, x1, y1, spanning_cells)
                if is_spanning:
                    span_key = tuple(span_box)
                    if span_key not in spanning_cell_texts:
                        crop = image.crop(span_box)
                        text = self.extract_ocr_text(crop)
                        spanning_cell_texts[span_key] = text
                    row.append({
                        "text": spanning_cell_texts[span_key],
                        "align": self.detect_alignment(image.crop(span_coords))
                    })
                else:
                    crop = image.crop((x0, y0, x1, y1))
                    text = self.extract_ocr_text(crop)
                    row.append({
                        "text": text,
                        "align": self.detect_alignment(crop)
                    })
            grid.append(row)
            #grid.append(self.merge_cells_in_row(row, col_boxes, spanning_cells, image))
        boxed_image = self.draw_table_structure(image, row_boxes, col_boxes, spanning_cells)
        return {f"row_{i:02}": row for i, row in enumerate(grid)}, boxed_image
    

def extract_tables(pdf_path: Path, work_dir: Path) -> List[Dict[str, Any]]:
    """
    Detect tables in *pdf_path*.  All intermediate PNGs go into *work_dir*.
    Returns a list of dicts ready for Chroma embedding:
      [
        {"page": 1, "bbox": [...], "png": "assets/my.pdf/table_1.png", "text": "row0 | row0\nrow1 | …"},
        ...
      ]
    """
    work_dir.mkdir(parents=True, exist_ok=True)

    detector   = TableDetector(str(pdf_path), str(work_dir))
    recogniser = TableStructureRecognizer(str(work_dir))

    table_cnt       = 0
    detected, _     = detector.detect_tables(table_cnt)
    extracted: List[Dict[str, Any]] = []

    for page, crop, bbox, idx in detected:
        grid, boxed = recogniser.extract_table_structure(crop, bbox, page, idx)

        png_name = f"table_{idx}.png"
        png_path = work_dir / png_name
        boxed.save(png_path)

        extracted.append({
            "page": page,
            "bbox": bbox,
            "png":  str(png_path.relative_to(work_dir.parent)),
            "text": flatten_table(grid)
        })

    return extracted




# import os, sys, json, math, traceback
# from pathlib import Path
# from typing import List, Dict, Tuple, Optional, Any

# # Core libs
# import pdfplumber
# import fitz
# from PIL import Image
# import numpy as np
# import pytesseract
# import cv2

# # Reuse flatten_table from your existing common_io.py
# from common_io import flatten_table

# # Optional improved layout detection
# USE_LAYOUTPARSER = False
# try:
#     import layoutparser as lp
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
# def extract_lines_with_words(pdf_path: str, page_index: int, line_merge_tol: float = LINE_MERGE_TOL):
#     lines = []
#     with pdfplumber.open(pdf_path) as pdf:
#         page = pdf.pages[page_index]
#         words = page.extract_words(extra_attrs=["x0", "x1", "top", "bottom"])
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
#                 words_list = [
#                     {
#                         "text": c["text"],
#                         "x0": float(c["x0"]),
#                         "x1": float(c["x1"]),
#                         "top": float(c["top"]),
#                         "bottom": float(c["bottom"]),
#                     }
#                     for c in current
#                 ]
#                 lines.append({"text": txt, "bbox": (x0, topv, x1, bottomv), "words": words_list})
#                 current = [w]
#                 last_top = top
#         if current:
#             txt = " ".join([c["text"] for c in current]).strip()
#             x0 = min(float(c["x0"]) for c in current)
#             x1 = max(float(c["x1"]) for c in current)
#             topv = min(float(c["top"]) for c in current)
#             bottomv = max(float(c["bottom"]) for c in current)
#             words_list = [
#                 {
#                     "text": c["text"],
#                     "x0": float(c["x0"]),
#                     "x1": float(c["x1"]),
#                     "top": float(c["top"]),
#                     "bottom": float(c["bottom"]),
#                 }
#                 for c in current
#             ]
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
#             bbox = tuple(block.get("bbox", (0, 0, 0, 0)))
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
# def detect_spec_tables_from_lines(
#     lines: List[Dict], min_rows=2, gap_threshold=GAP_THRESHOLD, x_align_tol=X_ALIGN_TOL
# ):
#     candidates = []
#     for ln in lines:
#         words = ln.get("words", [])
#         if len(words) < 2:
#             continue
#         gaps = []
#         for i in range(len(words) - 1):
#             gap = words[i + 1]["x0"] - words[i]["x1"]
#             gaps.append((gap, i))
#         if not gaps:
#             continue
#         largest_gap, idx = sorted(gaps, key=lambda x: x[0], reverse=True)[0]
#         if largest_gap < gap_threshold:
#             continue
#         left_words = words[: idx + 1]
#         right_words = words[idx + 1 :]
#         left_text = " ".join([w["text"] for w in left_words]).strip()
#         right_text = " ".join([w["text"] for w in right_words]).strip()
#         left_x0 = min(w["x0"] for w in left_words)
#         right_x0 = min(w["x0"] for w in right_words)
#         candidates.append(
#             {
#                 "line": ln,
#                 "left": left_text,
#                 "right": right_text,
#                 "left_x0": left_x0,
#                 "right_x0": right_x0,
#             }
#         )
#     # cluster consecutive rows by alignment & vertical adjacency
#     tables = []
#     i = 0
#     while i < len(candidates):
#         cluster = [candidates[i]]
#         j = i + 1
#         while j < len(candidates):
#             prev = candidates[j - 1]
#             cur = candidates[j]
#             left_ok = abs(cur["left_x0"] - prev["left_x0"]) <= x_align_tol
#             right_ok = abs(cur["right_x0"] - prev["right_x0"]) <= x_align_tol
#             prev_top = prev["line"]["bbox"][1]
#             cur_top = cur["line"]["bbox"][1]
#             vert_gap = abs(cur_top - prev_top)
#             if left_ok and right_ok and vert_gap < VERTICAL_ROW_TOL:
#                 cluster.append(cur)
#                 j += 1
#             else:
#                 break
#         if len(cluster) >= min_rows:
#             rows = []
#             kv = {}
#             x0s = [c["line"]["bbox"][0] for c in cluster]
#             x1s = [c["line"]["bbox"][2] for c in cluster]
#             top = min(c["line"]["bbox"][1] for c in cluster)
#             bottom = max(c["line"]["bbox"][3] for c in cluster)
#             bbox = (min(x0s), top, max(x1s), bottom)
#             for c in cluster:
#                 rows.append([c["left"], c["right"]])
#                 if c["left"] not in kv:
#                     kv[c["left"]] = c["right"]
#             tables.append({"rows": rows, "kv": kv, "bbox": bbox})
#         i = j if j > i else i + 1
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
#     n = len(d["level"])
#     for i in range(n):
#         txt = d["text"][i].strip()
#         if txt == "":
#             continue
#         x = int(d["left"][i])
#         y = int(d["top"][i])
#         w = int(d["width"][i])
#         h = int(d["height"][i])
#         conf = -1
#         try:
#             conf = int(d["conf"][i])
#         except Exception:
#             try:
#                 conf = int(float(d["conf"][i]))
#             except Exception:
#                 conf = -1
#         words.append({"text": txt, "x0": x, "y0": y, "x1": x + w, "y1": y + h, "conf": conf})
#     return words

# def ocr_words_to_lines(words, y_tol=10):
#     if not words:
#         return []
#     words_sorted = sorted(words, key=lambda w: (w["y0"], w["x0"]))
#     lines = []
#     current = [words_sorted[0]]
#     last_y = words_sorted[0]["y0"]
#     for w in words_sorted[1:]:
#         if abs(w["y0"] - last_y) <= y_tol:
#             current.append(w)
#         else:
#             txt = " ".join([cw["text"] for cw in current])
#             x0 = min(cw["x0"] for cw in current)
#             x1 = max(cw["x1"] for cw in current)
#             y0 = min(cw["y0"] for cw in current)
#             y1 = max(cw["y1"] for cw in current)
#             words_list = [
#                 {
#                     "text": cw["text"],
#                     "x0": cw["x0"],
#                     "x1": cw["x1"],
#                     "top": cw["y0"],
#                     "bottom": cw["y1"],
#                 }
#                 for cw in current
#             ]
#             lines.append({"text": txt, "bbox": (x0, y0, x1, y1), "words": words_list})
#             current = [w]
#             last_y = w["y0"]
#     if current:
#         txt = " ".join([cw["text"] for cw in current])
#         x0 = min(cw["x0"] for cw in current)
#         x1 = max(cw["x1"] for cw in current)
#         y0 = min(cw["y0"] for cw in current)
#         y1 = max(cw["y1"] for cw in current)
#         words_list = [
#             {
#                 "text": cw["text"],
#                 "x0": cw["x0"],
#                 "x1": cw["x1"],
#                 "top": cw["y0"],
#                 "bottom": cw["y1"],
#             }
#             for cw in current
#         ]
#         lines.append({"text": txt, "bbox": (x0, y0, x1, y1), "words": words_list})
#     return lines

# # ------------------ OpenCV table grid detection ------------------
# def detect_table_grid_opencv_gray(np_gray):
#     blur = cv2.GaussianBlur(np_gray, (3, 3), 0)
#     thr = cv2.adaptiveThreshold(
#         blur, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 15, 9
#     )
#     horizontal = thr.copy()
#     vertical = thr.copy()
#     cols = horizontal.shape[1]
#     horizontal_size = max(10, cols // 30)
#     hor_struct = cv2.getStructuringElement(cv2.MORPH_RECT, (horizontal_size, 1))
#     horizontal = cv2.erode(horizontal, hor_struct, iterations=1)
#     horizontal = cv2.dilate(horizontal, hor_struct, iterations=1)
#     rows = vertical.shape[0]
#     vertical_size = max(8, rows // 30)
#     ver_struct = cv2.getStructuringElement(cv2.MORPH_RECT, (1, vertical_size))
#     vertical = cv2.erode(vertical, ver_struct, iterations=1)
#     vertical = cv2.dilate(vertical, ver_struct, iterations=1)
#     grid = cv2.add(horizontal, vertical)
#     contours, _ = cv2.findContours(grid, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
#     rects = []
#     for cnt in contours:
#         x, y, w, h = cv2.boundingRect(cnt)
#         if w < 30 or h < 10:
#             continue
#         rects.append((x, y, w, h))
#     if not rects:
#         return []
#     rects = sorted(rects, key=lambda r: (r[1], r[0]))
#     merged = []
#     for r in rects:
#         if not merged:
#             merged.append(r)
#             continue
#         px, py, pw, ph = merged[-1]
#         x, y, w, h = r
#         if (x <= px + pw + 8) and (y <= py + ph + 8):
#             nx = min(px, x)
#             ny = min(py, y)
#             nw = max(px + pw, x + w) - nx
#             nh = max(py + ph, y + h) - ny
#             merged[-1] = (nx, ny, nw, nh)
#         else:
#             merged.append(r)
#     merged = sorted(merged, key=lambda r: (r[1], r[0]))
#     return merged

# def ocr_table_cells_from_grid(pil_img, cell_rects):
#     rows_map = {}
#     cells = []
#     for (x, y, w, h) in cell_rects:
#         crop = pil_img.crop((x, y, x + w, y + h))
#         txt = pytesseract.image_to_string(crop).strip()
#         cells.append({"bbox": (x, y, w, h), "text": txt})
#     for c in cells:
#         cy = c["bbox"][1]
#         found = None
#         for key in list(rows_map.keys()):
#             if abs(key - cy) < 10:
#                 found = key
#                 break
#         if found is None:
#             rows_map[cy] = [c]
#         else:
#             rows_map[found].append(c)
#     rows_sorted = []
#     for yk in sorted(rows_map.keys()):
#         row_cells = sorted(rows_map[yk], key=lambda r: r["bbox"][0])
#         rows_sorted.append([c["text"] for c in row_cells])
#     return rows_sorted

# # ------------------ LayoutParser optional block detection ------------------
# def detect_layout_with_layoutparser(pil_img):
#     if not USE_LAYOUTPARSER:
#         return []
#     try:
#         model = lp.Detectron2LayoutModel(
#             config_path="lp://PubLayNet/faster_rcnn_R_50_FPN_3x/config",
#             model_path="lp://PubLayNet/faster_rcnn_R_50_FPN_3x/model",
#             label_map={0: "Text", 1: "Title", 2: "List", 3: "Table", 4: "Figure"},
#         )
#         image_np = np.array(pil_img)
#         layout = model.detect(image_np)
#         result = []
#         for b in layout:
#             try:
#                 coords = b.coordinates
#                 x0, y0, x1, y1 = int(coords[0]), int(coords[1]), int(coords[2]), int(coords[3])
#             except Exception:
#                 try:
#                     x0, y0, x1, y1 = int(b.x_1), int(b.y_1), int(b.x_2), int(b.y_2)
#                 except Exception:
#                     continue
#             result.append(
#                 {
#                     "type": b.type,
#                     "bbox": (x0, y0, x1, y1),
#                     "score": float(b.score) if hasattr(b, "score") else None,
#                 }
#             )
#         return result
#     except Exception:
#         return []

# # ------------------ Combine into semantic page ------------------
# def build_layout_and_semantics(lines, images, real_tables, spec_tables):
#     blocks = []
#     for l in lines:
#         blocks.append({"type": "text", "text": l["text"], "bbox": l["bbox"], "line": l})
#     for img in images:
#         blocks.append({"type": "image", "image": img["path"], "bbox": img["bbox"]})
#     for st in spec_tables:
#         blocks.append({"type": "table_spec", "data": st, "bbox": st.get("bbox")})
#     for rt in real_tables:
#         blocks.append({"type": "table_real", "data": rt, "bbox": None})
#     blocks = sorted(blocks, key=lambda b: (b["bbox"][1] if b.get("bbox") else 1e9))

#     semantic = []
#     title_found = False
#     subtitle_found = False
#     text_blocks_only = [b for b in blocks if b["type"] == "text"]
#     for b in blocks:
#         if b["type"] == "text":
#             txt = b["text"].strip()
#             if not title_found:
#                 semantic.append({"type": "title", "text": txt})
#                 title_found = True
#                 continue
#             if not subtitle_found:
#                 semantic.append({"type": "subtitle", "text": txt})
#                 subtitle_found = True
#                 continue
#             if txt and (txt[0].isdigit() and (len(txt) > 1 and txt[1] in [".", ")"])):
#                 semantic.append({"type": "list_item", "text": txt})
#             else:
#                 semantic.append({"type": "paragraph", "text": txt})
#         elif b["type"] == "image":
#             img_cx = ((b["bbox"][0] + b["bbox"][2]) / 2.0, (b["bbox"][1] + b["bbox"][3]) / 2.0)
#             scored = []
#             for t in text_blocks_only:
#                 tcx = ((t["bbox"][0] + t["bbox"][2]) / 2.0, (t["bbox"][1] + t["bbox"][3]) / 2.0)
#                 dist = math.hypot(img_cx[0] - tcx[0], img_cx[1] - tcx[1])
#                 scored.append((dist, t["text"]))
#             scored.sort(key=lambda x: x[0])
#             related = [s[1] for s in scored if s[0] < IMAGE_TEXT_DIST_THRESH][:6]
#             caption = ""
#             for r in related:
#                 low = r.lower()
#                 if low.startswith("fig") or ("fig" in low and len(r) < 40):
#                     caption = r
#                     break
#             semantic.append(
#                 {
#                     "type": "figure",
#                     "image": b["image"],
#                     "caption": caption,
#                     "related_text": [r for r in related if r != caption],
#                 }
#             )
#         elif b["type"] == "table_spec":
#             semantic.append(
#                 {
#                     "type": "table_spec",
#                     "rows": b["data"]["rows"],
#                     "kv": b["data"]["kv"],
#                     "bbox": b["data"].get("bbox"),
#                 }
#             )
#         elif b["type"] == "table_real":
#             semantic.append({"type": "table_real", "data": b["data"]})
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
#         np_gray = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2GRAY)
#         cell_rects = detect_table_grid_opencv_gray(np_gray)
#         image_table_rows = []
#         if cell_rects:
#             image_table_rows = ocr_table_cells_from_grid(pil_img, cell_rects)
#             if image_table_rows:
#                 real_tables = real_tables + [image_table_rows]
#         spec_from_ocr = detect_spec_tables_from_lines(ocr_lines)
#         if spec_from_ocr:
#             spec_tables = spec_tables + spec_from_ocr
#         lines = ocr_lines
#         saved_img_path = os.path.join(images_dir, f"page{page_index+1}_raster.png")
#         try:
#             pil_img.save(saved_img_path)
#             images.append(
#                 {"path": saved_img_path, "bbox": (0, 0, pil_img.width, pil_img.height)}
#             )
#         except Exception:
#             pass
#     # 6. Optional: improved block detection via layoutparser if available
#     layout_blocks = []
#     if USE_LAYOUTPARSER:
#         try:
#             pil_img = rasterize_page_image(doc_fitz, page_index, zoom=1.5)
#             layout_blocks = detect_layout_with_layoutparser(pil_img)
#         except Exception:
#             layout_blocks = []
#     # 7. build semantic layout
#     semantic = build_layout_and_semantics(lines, images, real_tables, spec_tables)
#     # 8. OCR images if requested
#     if do_ocr:
#         for block in semantic:
#             if block["type"] == "figure":
#                 try:
#                     block["ocr_text"] = (
#                         pytesseract.image_to_string(Image.open(block["image"])).strip()
#                     )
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
#         "layoutparser_blocks": layout_blocks,
#     }

# # ------------------ NEW: adapter for multi_tenant_router ------------------
# def extract_tables(pdf_path: Path, work_dir: Path) -> List[Dict[str, Any]]:
#     """
#     Adapter to match your old API:
#     - pdf_path: Path to PDF
#     - work_dir: directory under ASSET_DIR / <pdf_stem>
#     Returns: list of dicts:
#       { "page": int, "bbox": ..., "png": "relative/path.png", "text": "flattened table" }
#     """
#     work_dir.mkdir(parents=True, exist_ok=True)
#     images_dir = work_dir / "images"
#     images_dir.mkdir(parents=True, exist_ok=True)

#     doc = fitz.open(str(pdf_path))
#     tables: List[Dict[str, Any]] = []

#     # For each page, render a single PNG and reuse for all its tables
#     page_png_map: Dict[int, Path] = {}

#     for p in range(len(doc)):
#         page_num = p + 1
#         # Run our universal extractor on this page
#         res = extract_page(str(pdf_path), doc, p, str(images_dir), do_ocr=False)

#         # Ensure we have a PNG representing this page
#         if p not in page_png_map:
#             page_img = rasterize_page_image(doc, p, zoom=OCR_ZOOM)
#             page_png = work_dir / f"page_{page_num}.png"
#             page_img.save(page_png)
#             page_png_map[p] = page_png
#         else:
#             page_png = page_png_map[p]

#         # Path relative to work_dir.parent, like old version
#         png_rel = str(page_png.relative_to(work_dir.parent))

#         # 1) Real tables (pdfplumber / OpenCV OCR tables)
#         for tbl in res.get("real_tables", []):
#             # tbl is a list of rows; each row is a list of cell strings
#             grid = {f"row_{i:02}": (row or []) for i, row in enumerate(tbl)}
#             text = flatten_table(grid)
#             tables.append(
#                 {
#                     "page": page_num,
#                     "bbox": None,   # no bbox info from pdfplumber; stored as ""
#                     "png": png_rel,
#                     "text": text,
#                 }
#             )

#         # 2) Spec tables (key-value style)
#         for spec in res.get("spec_tables", []):
#             rows = spec.get("rows", [])
#             grid = {f"row_{i:02}": (row or []) for i, row in enumerate(rows)}
#             text = flatten_table(grid)
#             bbox = spec.get("bbox")
#             tables.append(
#                 {
#                     "page": page_num,
#                     "bbox": bbox,  # this is in PDF coords; still useful metadata
#                     "png": png_rel,
#                     "text": text,
#                 }
#             )

#     doc.close()
#     return tables

# # ------------------ Optional CLI (debug) ------------------
# def main():
#     if len(sys.argv) < 3:
#         print("Usage: python3 pdf_extract.py input.pdf output_folder [--ocr]")
#         sys.exit(1)
#     pdf_path = sys.argv[1]
#     out_dir = sys.argv[2]
#     do_ocr = "--ocr" in sys.argv[3:]
#     if not os.path.isfile(pdf_path):
#         print("Input PDF not found:", pdf_path)
#         sys.exit(1)
#     ensure_dir(out_dir)
#     images_dir = os.path.join(out_dir, "images")
#     ensure_dir(images_dir)
#     doc = fitz.open(pdf_path)
#     pages = len(doc)
#     combined = {"source": os.path.abspath(pdf_path), "pages": []}
#     for p in range(pages):
#         print(f"[{p+1}/{pages}] processing...")
#         try:
#             res = extract_page(pdf_path, doc, p, images_dir, do_ocr=do_ocr)
#         except Exception as e:
#             print("Error processing page", p + 1, e)
#             traceback.print_exc()
#             res = {"page_index": p, "error": str(e)}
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
