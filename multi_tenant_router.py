# # multi_tenant_router.py
# from fastapi import APIRouter, HTTPException
# from typing import Optional, List, Dict, Any
# from pathlib import Path
# import os, re, json, hashlib, asyncio, logging, sys
# from collections import defaultdict

# from langchain.text_splitter import RecursiveCharacterTextSplitter
# from FlagEmbedding import FlagAutoModel
# from chromadb import PersistentClient
# from sqlalchemy import text

# # ---- import DB session factory only (no ORM models) ----
# sys.path.append("/home/ddata/development/apidev.ddatatechnologies.com/KFlow/kflow_api")
# from app.db.database import SessionLocal
# from pdf_universal_extractor_layout import pdf_content_summary

# logger = logging.getLogger(__name__)
# router = APIRouter()

# # ====== CONFIG ======
# KFLOW_UPLOAD_ROOT = Path(
#     "/home/ddata/development/apidev.ddatatechnologies.com/KFlow/kflow_api/uploads"
# ).resolve()

# WORK_ROOT     = (Path(__file__).resolve().parent / "kflowdb").resolve()
# ASSET_DIR     = WORK_ROOT / "assets"
# CHROMA_DB_DIR = str(WORK_ROOT / "chroma_db")

# SUPPORTED_EXTS = {".pdf", ".txt", ".docx", ".csv", ".xlsx", ".png", ".jpg", ".jpeg"}

# # ---- per-collection async locks (serialize writes by DOMAIN collection) ----
# _collection_locks = defaultdict(asyncio.Lock)
# def collection_lock(domain_name: str) -> asyncio.Lock:
#     key = re.sub(r"[^A-Za-z0-9_\-.]+", "_", (domain_name or "").strip()) or "default"
#     return _collection_locks[key]

# # ====== UTILS ======
# def _sanitize(s: str) -> str:
#     return re.sub(r"[^A-Za-z0-9_\-.]+", "_", (s or "").strip()) or "default"

# def _file_hash(p: Path) -> str:
#     try:
#         st = p.stat()
#         base = f"{str(p)}::{st.st_size}::{int(st.st_mtime)}"
#         return hashlib.sha1(base.encode("utf-8")).hexdigest()
#     except FileNotFoundError:
#         return hashlib.sha1(str(p).encode("utf-8")).hexdigest()

# def _list_supported(root: Path, recursive: bool = True) -> List[Path]:
#     if not root.exists():
#         return []
#     it = root.rglob("*") if recursive else root.glob("*")
#     out: List[Path] = []
#     for p in it:
#         if not p.is_file():
#             continue
#         if "processed" in p.parts:
#             continue
#         if p.suffix.lower() in SUPPORTED_EXTS:
#             out.append(p)
#     return out

# # ---- text split + embed ----
# _text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
# _embedder = None
# def get_embedder():
#     global _embedder
#     if _embedder is None:
#         _embedder = FlagAutoModel.from_finetuned("BAAI/bge-base-en-v1.5", use_fp16=True)
#     return _embedder

# 
# (s: str) -> List[str]:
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

# def _sanitize_metadata(meta: Dict[str, Any]) -> Dict[str, Any]:
#     out: Dict[str, Any] = {}
#     for k, v in meta.items():
#         if v is None:
#             out[k] = ""
#         elif isinstance(v, (str, int, float, bool)):
#             out[k] = v
#         else:
#             out[k] = json.dumps(v, ensure_ascii=False)
#     return out

# # ---- optional extractors for non-PDF types ----
# try:
#     from docx import Document as _DocxDocument
# except Exception:
#     _DocxDocument = None

# try:
#     import pandas as _pd
# except Exception:
#     _pd = None

# try:
#     import pytesseract as _pyt
#     from PIL import Image as _PILImage
# except Exception:
#     _pyt = None
#     _PILImage = None

# def _extract_txt(path: Path) -> str:
#     try:
#         return path.read_text(encoding="utf-8", errors="ignore")
#     except Exception:
#         return ""

# def _extract_docx(path: Path) -> str:
#     if _DocxDocument is None:
#         return ""
#     try:
#         d = _DocxDocument(str(path))
#         return "\n".join(p.text for p in d.paragraphs)
#     except Exception:
#         return ""

# def _extract_csv(path: Path) -> str:
#     if _pd is None:
#         return ""
#     try:
#         df = _pd.read_csv(path)
#         return df.to_csv(index=False)
#     except Exception:
#         return ""

# def _extract_xlsx(path: Path) -> str:
#     if _pd is None:
#         return ""
#     try:
#         xls = _pd.ExcelFile(path)
#         parts = []
#         for sheet in xls.sheet_names:
#             df = xls.parse(sheet)
#             parts.append(f"### Sheet: {sheet}\n{df.to_csv(index=False)}")
#         return "\n\n".join(parts)
#     except Exception:
#         return ""

# def _extract_image_ocr(path: Path) -> str:
#     if _pyt is None or _PILImage is None:
#         return ""
#     try:
#         img = _PILImage.open(path)
#         return _pyt.image_to_string(img)
#     except Exception:
#         return ""

# def _extract_plain_text(path: Path) -> str:
#     ext = path.suffix.lower()
#     if ext == ".pdf":   return extract_text_from_pdf(str(path))
#     if ext == ".txt":   return _extract_txt(path)
#     if ext == ".docx":  return _extract_docx(path)
#     if ext == ".csv":   return _extract_csv(path)
#     if ext == ".xlsx":  return _extract_xlsx(path)
#     if ext in {".png", ".jpg", ".jpeg"}: return _extract_image_ocr(path)

#     logger.warning(f"Unsupported file type: {ext} - skipping extraction")
#     return ""

# # ---- Reuse your extractors (in repo) ----
# from upload_pdf import extract_text_from_pdf
# from pdf_extract import extract_tables
# from image_test import extract_images

# # ======================= Chroma helpers (DOMAIN collections) =======================
# def _coll_name(domain_name: str) -> str:
#     # collection == sanitized domain (e.g., mydomain_com)
#     return _sanitize(domain_name)

# def _get_collection(domain_name: str):
#     client = PersistentClient(path=CHROMA_DB_DIR)
#     return client.get_or_create_collection(name=_coll_name(domain_name))

# # def _exists_by_doc_hash(coll, doc_hash: str) -> bool:
# #     try:
# #         where = _where_filter(doc_hash=doc_hash) or None
# #         res = coll.get(where=where, include=[], limit=1)
# #         ids = res.get("ids") or []
# #         return len(ids) > 0
# #     except Exception:
# #         return False

# def _exists_by_doc_hash(coll, doc_hash: str) -> bool:
#     try:
#         where = {"doc_hash": doc_hash}   # FIXED
#         logger.debug("_exists_by_doc_hash: where=%s doc_hash=%s", where, doc_hash)

#         res = coll.get(where=where, include=[], limit=1)
#         logger.debug("_exists_by_doc_hash: coll.get returned keys=%s", list(res.keys()) if isinstance(res, dict) else type(res))

#         ids = res.get("ids") or []
#         logger.debug("_exists_by_doc_hash: ids=%s", ids)

#         return len(ids) > 0

#     except Exception as e:
#         logger.exception("exists_by_doc_hash error: %s", e)
#         return False



# # ---- Chroma filter helper (put near the top of multi_tenant_router.py) ----
# def _where_filter(*, file_id=None, client_id=None, domain_name=None, doc_hash=None) -> dict:
#     clauses = []
#     if file_id:
#         clauses.append({"file_id": file_id})
#     if client_id:
#         clauses.append({"client_id": client_id})
#     if domain_name:
#         clauses.append({"domain_name": domain_name})
#     if doc_hash:
#         clauses.append({"doc_hash": doc_hash})
#     if not clauses:
#         return {}  # caller can omit 'where' if this is empty
#     return {"$and": clauses}  # Chroma v0.5+ requires a single top-level operator


# # ======================= DELETE =======================
# # ---- shared delete helper (used by daemon + route) ----
# async def _delete_chunks(domain_name: str, file_id: str, *, client_id: str, doc_hash: Optional[str] = None) -> Dict[str, Any]:
#     """
#     Delete chunks for one (client_id, domain_name, file_id), and optionally a specific doc_hash.
#     The collection name is the domain_name.
#     """
#     async with collection_lock(domain_name):  # <-- use collection_lock here
#         coll = _get_collection(domain_name)

#         where = _where_filter(
#             file_id=file_id,
#             client_id=client_id,
#             domain_name=domain_name,
#             doc_hash=doc_hash,
#         ) or None

#         to_del = coll.get(where=where, include=[], limit=200_000).get("ids", []) or []
#         if to_del:
#             coll.delete(ids=to_del)

#         return {
#             "status": "success" if to_del else "noop",
#             "domain_name": domain_name,
#             "client_id": client_id,
#             "file_id": file_id,
#             "doc_hash": doc_hash,
#             "deleted": len(to_del),
#             "remaining": coll.count(),
#         }



# # ======================= INGEST (directory by domain) =======================
# async def _ingest_domain_dir(client_id: str, domain_name: str, mode: str = "incremental") -> Dict[str, Any]:
#     """
#     Optional one-off to ingest a whole domain folder on disk:
#     uploads/<client_id>/<domain_name>/*
#     """
#     domain_dir = (KFLOW_UPLOAD_ROOT / _sanitize(client_id) / _sanitize(domain_name)).resolve()
#     if not domain_dir.exists():
#         raise HTTPException(404, f"Uploads folder not found for domain={domain_name}: {domain_dir}")

#     Path(CHROMA_DB_DIR).mkdir(parents=True, exist_ok=True)
#     ASSET_DIR.mkdir(parents=True, exist_ok=True)

#     if mode == "full":
#         async with collection_lock(domain_name):
#             client = PersistentClient(path=CHROMA_DB_DIR)
#             try:
#                 client.delete_collection(name=_coll_name(domain_name))
#             except Exception:
#                 pass
#             _ = _get_collection(domain_name)

#     files = _list_supported(domain_dir, recursive=True)

#     file_summaries: List[Dict[str, Any]] = []
#     added_files, skipped_files = [], []
#     added_chunks = 0

#     for fp in files:
#         # run pdf extractor in a thread and write assets into kflowdb/assets/<pdf-stem>:
#         output_dir = ASSET_DIR / fp.stem
#         output_dir.mkdir(parents=True, exist_ok=True)

#         try:
#             # call the extractor in a thread (this returns either a summary or a structured dict)
#             res = await asyncio.to_thread(
#                 pdf_content_summary,
#                 str(fp),             # pdf_path (use the file path from FS)
#                 client_id,           # client_id passed into _ingest_domain_dir
#                 domain_name,         # domain_name passed into _ingest_domain_dir
#                 None,                # file_id (unknown in FS-walk)
#                 None,                # doc_hash (let function compute if desired)
#                 False,               # do_ocr
#                 str(output_dir)      # output_dir -> kflowdb/assets/<pdf-stem>
#             )
#         except Exception as e:
#             logger.exception("FS-ingest failed for %s: %s", fp, e)
#             file_summaries.append({"file": str(fp), "error": str(e)})
#             skipped_files.append(str(fp))
#             continue

#         # append extractor result (may be structured or simple summary)
#         file_summaries.append(res)

#         # Robust detection for structured extractor output:
#         structured_keys = {"semantic_blocks", "pages", "semantic_blocks_flat", "real_tables", "spec_tables", "images", "metadatas", "embeddings"}
#         if isinstance(res, dict) and any(k in res for k in structured_keys):
#             try:
#                 # doc_hash: let extractor supply it or compute from file
#                 doc_hash = res.get("doc_hash") or _file_hash(fp)
#                 logger.info("FS-ingest: structured output detected for %s doc_hash=%s — calling ingestextracted_pdf_output; result_keys=%s",
#                             fp, doc_hash, list(res.keys()))
#                 ingest_res = await ingest_extracted_pdf_output(client_id, domain_name, None, doc_hash, res)
#                 logger.info("FS-ingest: ingestextracted_pdf_output returned: %s", ingest_res)
#                 # replace res with the final ingest result for summary bookkeeping
#                 res = ingest_res
#             except Exception:
#                 logger.exception("FS-ingest: ingestextracted_pdf_output failed for %s", fp)

#         # keep existing bookkeeping (works for both extractor-summary and ingest result)
#         if res.get("skipped"):
#             skipped_files.append(str(fp))
#         else:
#             added_files.append(str(fp))
#             added_chunks += res.get("chunks_total", 0)




#     return {
#         "status": "success",
#         "collection": _coll_name(domain_name),
#         "client_id": client_id,
#         "domain_name": domain_name,
#         "mode": mode,
#         "added_files": added_files,
#         "skipped_files": skipped_files,
#         "added_chunks": added_chunks,
#         "files": file_summaries
#     }

# # ======================= PUBLIC ROUTES (optional) =======================
# @router.post("/rag/ingest/domain/{client_id}/{domain_name}")
# async def ingest_domain(client_id: str, domain_name: str, mode: Optional[str] = "incremental"):
#     return await _ingest_domain_dir(client_id=client_id, domain_name=domain_name, mode=mode)

# @router.get("/rag/collections/{domain_name}")
# def collection_info(domain_name: str):
#     coll = _get_collection(domain_name)
#     return {"collection": _coll_name(domain_name), "count": coll.count()}

# # ====== STATE (for auto-cleanup of deletions) ======
# STATE_FILE = WORK_ROOT / "ingest_state.json"

# def _load_state() -> Dict[str, Any]:
#     if not STATE_FILE.exists():
#         return {"processed": {}}
#     try:
#         return json.loads(STATE_FILE.read_text())
#     except Exception:
#         return {"processed": {}}

# def _save_state(s: Dict[str, Any]) -> None:
#     STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
#     STATE_FILE.write_text(json.dumps(s, indent=2))

# def _normalize_processed_map(proc: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
#     out: Dict[str, Dict[str, Any]] = {}
#     for k, v in (proc or {}).items():
#         if isinstance(v, dict):
#             out[k] = {
#                 "client_id":  v.get("client_id"),
#                 "domain_name": v.get("domain_name"),
#                 "doc_hash":   v.get("doc_hash"),
#                 "file_path":  v.get("file_path"),
#             }
#         elif isinstance(v, str):
#             out[k] = {"doc_hash": v}
#         else:
#             out[k] = {}
#     return out

# # ======================= DB-DRIVEN INGEST + AUTO-DELETE =======================
# # @router.post("/rag/ingest/all-new")
# # async def ingest_all_new():
# #     """
# #     Drive from MySQL `knowledge_base`:
# #       - Collection is per `domain_name`
# #       - Each row ingests its file (if new/changed)
# #       - Deletions: if a row disappears from DB (hard delete), remove its chunks
# #     """
# #     state = _load_state()
# #     processed: Dict[str, Dict[str, str]] = _normalize_processed_map(state.get("processed", {}))
# #     results = {"ingested": [], "skipped": [], "errors": [], "deleted": []}

# #     try:
# #         with SessionLocal() as db:
# #             active_rows = db.execute(
# #                 text("SELECT id, client_id, domain_name, file_path FROM knowledge_base WHERE is_active = 1")
# #             ).fetchall()
# #             all_rows = db.execute(
# #                 text("SELECT id FROM knowledge_base")
# #             ).fetchall()
# #     except Exception as e:
# #         raise HTTPException(503, f"DB access failed: {e}")

# #     # Build active snapshot
# #     current_active: Dict[str, Dict[str, str]] = {}
# #     for row in active_rows:
# #         file_id = str(row.id)
# #         cid     = str(row.client_id)
# #         dom     = str(row.domain_name or "")
# #         rel     = str(row.file_path or "")

# #         abs_path = (Path("/home/ddata/development/apidev.ddatatechnologies.com/KFlow/kflow_api") / rel)
# #         if not abs_path.exists():
# #             alt = Path(rel)
# #             abs_path = alt if alt.exists() else abs_path

# #         current_active[file_id] = {
# #             "client_id": cid,
# #             "domain_name": dom,
# #             "file_path": str(abs_path),
# #             "rel_path": rel
# #         }

# #     present_ids = {str(r.id) for r in all_rows}

# #     # A) hard deletions from DB
# #     removed_ids = set(processed.keys()) - present_ids
# #     for file_id in removed_ids:
# #         info = processed.get(file_id, {})
# #         cid  = info.get("client_id")
# #         dom  = info.get("domain_name")
# #         if dom:
# #             del_res = await _delete_chunks(dom, file_id, client_id=cid)
# #             results["deleted"].append(del_res)
# #         processed.pop(file_id, None)

# #     # B) additions/changes for active rows
# #     for file_id, info in current_active.items():
# #         cid = info["client_id"]
# #         dom = info["domain_name"]
# #         abs_path = Path(info["file_path"])

# #         if not abs_path.exists():
# #             # results["errors"].append({"file_id": file_id, "file": info["rel_path"], "error": "missing file"})
# #             err = "missing file"
# #             logger.error("ingest_all_new: missing file for file_id=%s rel_path=%s abs_path=%s", file_id, info.get("rel_path"), abs_path)
# #             results["errors"].append({"file_id": file_id, "file": info.get("rel_path"), "error": err})

# #             continue

# #         new_hash = _file_hash(abs_path)
# #         prev = processed.get(file_id)

# #         # if domain or content changed, remove the old version
# #         if prev:
# #             prev_cid  = prev.get("client_id")
# #             prev_dom  = prev.get("domain_name")
# #             prev_hash = prev.get("doc_hash")
# #             if (prev_dom and prev_dom != dom) or (prev_cid and prev_cid != cid) or (prev_hash and prev_hash != new_hash):
# #                 try:
# #                     del_res = await _delete_chunks(prev_dom or dom, file_id, client_id=prev_cid, doc_hash=prev_hash)
# #                     results["deleted"].append(del_res)
# #                 except Exception as e:
# #                     results["errors"].append({"file_id": file_id, "file": str(abs_path), "error": f"cleanup old version failed: {e}"})

# #         # ingest if new or changed
# #         if (not prev) or (prev.get("doc_hash") != new_hash) or (prev.get("domain_name") != dom) or (prev.get("client_id") != cid):
# #             try:
# #                 # ensure asset dir exists
# #                 output_dir = ASSET_DIR / abs_path.stem
# #                 output_dir.mkdir(parents=True, exist_ok=True)

# #                 # call the extractor in a thread (returns either a simple summary dict or structured dict)
# #                 print("----************--------")
# #                 print("called ingest_all_new")
# #                 print("-------************-----")
# #                 res = await asyncio.to_thread(
# #                     pdf_content_summary,
# #                     str(abs_path),   # pdf_path (absolute)
# #                     cid,             # client_id
# #                     dom,             # domain_name
# #                     file_id,         # file_id (from DB)
# #                     new_hash,        # doc_hash (we computed above)
# #                     False,           # do_ocr
# #                     str(output_dir)  # output_dir -> kflowdb/assets/<pdf-stem>
# #                 )

# #                 # If extractor returned structured output, ingest that into Chroma
# #                 structured_keys = {"semantic_blocks", "pages", "semantic_blocks_flat", "final_dict", "metadatas", "embeddings"}
# #                 if isinstance(res, dict) and any(k in res for k in structured_keys):
# #                     try:
# #                         doc_hash = res.get("doc_hash") or new_hash
# #                         logger.info(
# #                             "DB-ingest: structured output detected for file_id=%s abs_path=%s doc_hash=%s — calling ingest_extracted_pdf_output; result_keys=%s",
# #                             file_id, abs_path, doc_hash, list(res.keys())
# #                         )
# #                         ingest_res = await ingest_extracted_pdf_output(cid, dom, file_id, doc_hash, res)
# #                         logger.info("DB-ingest: ingest_extracted_pdf_output returned for file_id=%s: %s", file_id, ingest_res)
# #                         # replace res with final ingest result for consistent bookkeeping
# #                         res = ingest_res
# #                     except Exception:
# #                         logger.exception("DB-ingest: ingest_extracted_pdf_output failed for file_id=%s abs_path=%s", file_id, abs_path)

# #                 # keep existing bookkeeping (works for both extractor-summary and ingest result)
# #                 if res.get("skipped"):
# #                     results["skipped"].append({"file_id": file_id, "file": str(abs_path), "reason": res.get("reason")})
# #                 else:
# #                     results["ingested"].append(res)
# #                     processed[file_id] = {
# #                         "client_id": cid,
# #                         "domain_name": dom,
# #                         "doc_hash": res.get("doc_hash") or new_hash,
# #                         "file_path": str(abs_path)
# #                     }

# #             # except Exception as e:
# #             #     # record error for this file
# #             #     results["errors"].append({"file_id": file_id, "file": str(abs_path), "error": str(e)})
# #             except Exception as e:
# #                 # log full stacktrace so uvicorn logs show what failed
# #                 logger.exception("ingest_all_new: error processing file_id=%s abs_path=%s", file_id, abs_path)
# #                 results["errors"].append({"file_id": file_id, "file": str(abs_path), "error": str(e)})


# #         else:
# #             results["skipped"].append({"file_id": file_id, "file": str(abs_path), "reason": "already up-to-date"})

# #     state["processed"] = processed
# #     _save_state(state)
# #     return results

# from typing import Dict

# import asyncio, logging

# from docx import Document


# # --- DOCX extractor ---
# def docx_content_summary(file_path, client_id, domain_name, file_id, doc_hash, do_ocr=False, output_dir=None):
#     """
#     Extracts text from DOCX files and returns a dict compatible with ingestion.
#     """
#     doc = Document(file_path)
#     full_text = [p.text.strip() for p in doc.paragraphs if p.text.strip()]

#     from langchain.text_splitter import RecursiveCharacterTextSplitter
#     splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=0)
#     chunks = splitter.split_text("\n".join(full_text))

#     return {
#         "client_id": client_id,
#         "domain_name": domain_name,
#         "file_id": file_id,
#         "doc_hash": doc_hash,
#         "pages_count": len(chunks),
#         "pages": chunks,
#         "final_dict": {"text": chunks, "table": [], "images": []},
#         "semantic_blocks_flat": {"clean_data": chunks},
#         "metadatas": [{"type": "text", "idx": i} for i in range(len(chunks))],
#         "embeddings_ids": [],
#         "embeddings": [],
#         "chunks_total": len(chunks),
#         "chunks_by_type": {"text": len(chunks), "table": 0, "image": 0},
#         "skipped": False
#     }


# @router.post("/rag/ingest/all-new")
# async def ingest_all_new():
#     state = _load_state()
#     processed: Dict[str, Dict[str, str]] = _normalize_processed_map(state.get("processed", {}))
#     results = {"ingested": [], "skipped": [], "errors": [], "deleted": []}

#     try:
#         with SessionLocal() as db:
#             active_rows = db.execute(
#                 text("SELECT id, client_id, domain_name, file_path FROM knowledge_base WHERE is_active = 1")
#             ).fetchall()
#             all_rows = db.execute(text("SELECT id FROM knowledge_base")).fetchall()
#     except Exception as e:
#         raise HTTPException(503, f"DB access failed: {e}")

#     # Build active snapshot
#     current_active: Dict[str, Dict[str, str]] = {}
#     for row in active_rows:
#         file_id = str(row.id)
#         cid = str(row.client_id)
#         dom = str(row.domain_name or "")
#         rel = str(row.file_path or "")

#         abs_path = (Path("/home/ddata/development/apidev.ddatatechnologies.com/KFlow/kflow_api") / rel)
#         if not abs_path.exists():
#             alt = Path(rel)
#             abs_path = alt if alt.exists() else abs_path

#         current_active[file_id] = {
#             "client_id": cid,
#             "domain_name": dom,
#             "file_path": str(abs_path),
#             "rel_path": rel
#         }

#     present_ids = {str(r.id) for r in all_rows}

#     # --- A) hard deletions ---
#     removed_ids = set(processed.keys()) - present_ids
#     for file_id in removed_ids:
#         info = processed.get(file_id, {})
#         cid = info.get("client_id")
#         dom = info.get("domain_name")
#         if dom:
#             del_res = await _delete_chunks(dom, file_id, client_id=cid)
#             results["deleted"].append(del_res)
#         processed.pop(file_id, None)

#     # --- B) additions/changes ---
#     for file_id, info in current_active.items():
#         cid = info["client_id"]
#         dom = info["domain_name"]
#         abs_path = Path(info["file_path"])

#         if not abs_path.exists():
#             err = "missing file"
#             logger.error("ingest_all_new: missing file for file_id=%s rel_path=%s abs_path=%s", file_id, info.get("rel_path"), abs_path)
#             results["errors"].append({"file_id": file_id, "file": info.get("rel_path"), "error": err})
#             continue

#         new_hash = _file_hash(abs_path)
#         prev = processed.get(file_id)

#         # Remove old version if domain/content changed
#         if prev:
#             prev_cid = prev.get("client_id")
#             prev_dom = prev.get("domain_name")
#             prev_hash = prev.get("doc_hash")
#             if (prev_dom and prev_dom != dom) or (prev_cid and prev_cid != cid) or (prev_hash and prev_hash != new_hash):
#                 try:
#                     del_res = await _delete_chunks(prev_dom or dom, file_id, client_id=prev_cid, doc_hash=prev_hash)
#                     results["deleted"].append(del_res)
#                 except Exception as e:
#                     results["errors"].append({"file_id": file_id, "file": str(abs_path), "error": f"cleanup old version failed: {e}"})

#         # Ingest if new or changed
#         if (not prev) or (prev.get("doc_hash") != new_hash) or (prev.get("domain_name") != dom) or (prev.get("client_id") != cid):
#             try:
#                 output_dir = ASSET_DIR / abs_path.stem
#                 output_dir.mkdir(parents=True, exist_ok=True)

#                 # --- Choose extractor by file type ---
#                 file_ext = abs_path.suffix.lower()
#                 if file_ext == ".pdf":
#                     extractor_func = pdf_content_summary
#                 elif file_ext in [".docx", ".doc"]:
#                     extractor_func = docx_content_summary
#                 else:
#                     logger.error("Unsupported file type for file_id=%s abs_path=%s", file_id, abs_path)
#                     results["errors"].append({"file_id": file_id, "file": str(abs_path), "error": f"unsupported file type {file_ext}"})
#                     continue

#                 # Run extractor in a thread
#                 res = await asyncio.to_thread(
#                     extractor_func,
#                     str(abs_path),
#                     cid,
#                     dom,
#                     file_id,
#                     new_hash,
#                     False,
#                     str(output_dir)
#                 )

#                 # Ingest structured output
#                 structured_keys = {"semantic_blocks", "pages", "semantic_blocks_flat", "final_dict", "metadatas", "embeddings"}
#                 if isinstance(res, dict) and any(k in res for k in structured_keys):
#                     try:
#                         doc_hash = res.get("doc_hash") or new_hash
#                         logger.info(
#                             "DB-ingest: structured output detected for file_id=%s abs_path=%s doc_hash=%s — calling ingest_extracted_pdf_output; result_keys=%s",
#                             file_id, abs_path, doc_hash, list(res.keys())
#                         )
#                         ingest_res = await ingest_extracted_pdf_output(cid, dom, file_id, doc_hash, res)
#                         logger.info("DB-ingest: ingest_extracted_pdf_output returned for file_id=%s: %s", file_id, ingest_res)
#                         res = ingest_res
#                     except Exception:
#                         logger.exception("DB-ingest: ingest_extracted_pdf_output failed for file_id=%s abs_path=%s", file_id, abs_path)

#                 # Bookkeeping - ALWAYS update processed state to prevent re-ingestion
#                 processed[file_id] = {
#                     "client_id": cid,
#                     "domain_name": dom,
#                     "doc_hash": res.get("doc_hash") or new_hash,
#                     "file_path": str(abs_path)
#                 }
                
#                 if res.get("skipped"):
#                     results["skipped"].append({"file_id": file_id, "file": str(abs_path), "reason": res.get("reason")})
#                 else:
#                     results["ingested"].append(res)

#             except Exception as e:
#                 logger.exception("ingest_all_new: error processing file_id=%s abs_path=%s", file_id, abs_path)
#                 results["errors"].append({"file_id": file_id, "file": str(abs_path), "error": str(e)})
#         else:
#             results["skipped"].append({"file_id": file_id, "file": str(abs_path), "reason": "already up-to-date"})

#     state["processed"] = processed
#     _save_state(state)
#     return results


# # ====== Delete by file_id (DB lookup -> right domain) ======
# @router.delete("/rag/file/{file_id}")
# async def delete_file_by_id(file_id: str, doc_hash: Optional[str] = None):
#     """
#     Resolve (domain_name, client_id) via DB, then delete from that collection.
#     """
#     try:
#         with SessionLocal() as db:
#             row = db.execute(
#                 text("SELECT client_id, domain_name FROM knowledge_base WHERE id = :fid LIMIT 1"),
#                 {"fid": file_id},
#             ).fetchone()
#     except Exception as e:
#         raise HTTPException(503, f"DB access failed: {e}")

#     if not row:
#         # Fallback: if row was deleted already, try state file
#         state = _load_state()
#         prev = (state.get("processed", {}) or {}).get(file_id, {})
#         dom = prev.get("domain_name")
#         cid = prev.get("client_id")
#         if not dom:
#             raise HTTPException(404, "file_id not found in DB or state")
#         return await _delete_chunks(dom, file_id, client_id=cid, doc_hash=doc_hash)

#     cid  = str(row.client_id)
#     dom  = str(row.domain_name or "")
#     if not dom:
#         raise HTTPException(400, "Row has empty domain_name; cannot resolve collection")
#     return await _delete_chunks(dom, file_id, client_id=cid, doc_hash=doc_hash)

# # ====== Debug search (by domain collection + fence by client_id) ======
# @router.get("/rag/debug/search/{domain_name}")
# def debug_search(domain_name: str, client_id: str, q: str, k: int = 5):
#     coll = _get_collection(domain_name)
#     res = coll.query(
#         query_texts=[q],
#         n_results=k,
#         include=["ids", "metadatas", "documents", "distances"],
#         where=_where_filter(client_id=client_id) or None,  # <-- wrap with helper
#     )
#     out = []
#     for i in range(len(res["ids"][0])):
#         meta = (res["metadatas"][0][i] or {})
#         out.append({
#             "id": res["ids"][0][i],
#             "distance": res["distances"][0][i],
#             "client_id": meta.get("client_id"),
#             "domain_name": meta.get("domain_name"),
#             "file_id": meta.get("file_id"),
#             "doc_hash": meta.get("doc_hash"),
#             "source_file": meta.get("source_file"),
#             "type": meta.get("type"),
#             "snippet": (res["documents"][0][i] or "")[:200]
#         })
#     return {"domain_name": domain_name, "collection": _coll_name(domain_name), "results": out, "collection_count": coll.count()}


# def _to_pylist_embeddings(embs):
#     """Convert numpy/torch arrays into plain python lists"""
#     out = []
#     if embs is None:
#         return []

#     for e in embs:
#         try:
#             import numpy as _np
#             if isinstance(e, _np.ndarray):
#                 out.append(e.astype(float).tolist())
#                 continue
#         except Exception:
#             pass
#         try:
#             import torch as _torch
#             if isinstance(e, _torch.Tensor):
#                 out.append(e.detach().cpu().numpy().astype(float).tolist())
#                 continue
#         except Exception:
#             pass
#         try:
#             # if it's already list-like
#             out.append([float(x) for x in e])
#         except Exception:
#             # last resort: pad with empty list to keep indexing consistent
#             out.append([])
#     return out


# def _format_table_for_embedding(block: dict) -> str:
#     """Format table structure for better embedding quality.
    
#     Converts table rows and key-value pairs into natural language text
#     that preserves semantic relationships while being embedding-friendly.
    
#     Args:
#         block: Table block with 'rows' and/or 'kv' fields
    
#     Returns:
#         Formatted table text for embedding
#     """
#     parts = []
    
#     # Process key-value pairs (most important for structured data retrieval)
#     kv = block.get('kv', {})
#     if isinstance(kv, dict) and kv:
#         parts.append("Table Specifications:")
#         for key, value in kv.items():
#             # Clean spaced-out text in keys and values
#             clean_key = clean_text(str(key))
#             clean_val = clean_text(str(value))
#             parts.append(f"{clean_key}: {clean_val}")
    
#     # Process table rows as structured text
#     rows = block.get('rows', [])
#     if isinstance(rows, list) and rows:
#         if not kv:  # Only add header if we haven't added kv pairs
#             parts.append("Table Data:")
        
#         # First row might be headers
#         if rows and len(rows) > 0:
#             headers = rows[0] if isinstance(rows[0], list) else []
#             data_rows = rows[1:] if len(rows) > 1 else []
            
#             # If we have clear headers and data
#             if headers and data_rows:
#                 for data_row in data_rows:
#                     if isinstance(data_row, list) and len(data_row) == len(headers):
#                         row_parts = []
#                         for header, value in zip(headers, data_row):
#                             if header and value:
#                                 clean_h = clean_text(str(header))
#                                 clean_v = clean_text(str(value))
#                                 row_parts.append(f"{clean_h}: {clean_v}")
#                         if row_parts:
#                             parts.append(", ".join(row_parts))
#             else:
#                 # Fallback: just join all rows
#                 for row in rows:
#                     if isinstance(row, list):
#                         row_text = " | ".join(clean_text(str(cell)) for cell in row if cell)
#                         if row_text:
#                             parts.append(row_text)
    
#     # Get text content if available
#     text = block.get('text', '')
#     if text:
#         parts.insert(0, clean_text(text))
    
#     return " ".join(parts) if parts else ""


# def _get_importance_score(block_type: str) -> float:
#     """Calculate importance score based on semantic block type.
    
#     Scoring hierarchy:
#     - title: 1.0 (highest priority - document structure)
#     - subtitle: 0.95 (section headers)
#     - table_spec: 0.9 (structured data - high value for RAG)
#     - figure: 0.7 (visual content with captions)
#     - paragraph: 0.5 (standard content)
#     - list_item: 0.4 (enumerated content)
#     - unknown: 0.3 (fallback)
    
#     Args:
#         block_type: Type of semantic block
    
#     Returns:
#         Importance score between 0.0 and 1.0
#     """
#     scores = {
#         'title': 1.0,
#         'subtitle': 0.95,
#         'table_spec': 0.9,
#         'figure': 0.7,
#         'paragraph': 0.5,
#         'list_item': 0.4,
#     }
#     return scores.get(block_type, 0.3)


# def _process_semantic_blocks(pages: list, client_id: str, domain_name: str, file_id: str, doc_hash: str) -> tuple:
#     """Process semantic_blocks from pages structure to create enriched documents.
    
#     This is the PREFERRED approach for hybrid multi-modal RAG as it:
#     - Preserves document structure (titles, subtitles, paragraphs, tables, figures)
#     - Maintains spatial context (bbox coordinates)
#     - Links images to related text
#     - Preserves table structure (rows, kv pairs)
#     - Enables hierarchical context (section tracking)
#     - Supports importance-based retrieval
    
#     Args:
#         pages: List of page dictionaries with semantic_blocks
#         client_id: Client identifier
#         domain_name: Domain name
#         file_id: File identifier
#         doc_hash: Document hash
    
#     Returns:
#         Tuple of (corpus, metadata_list, text_count, table_count, image_count)
#     """
#     corpus = []
#     metadata_list = []
#     c_text = c_table = c_image = 0
    
#     logger.info("🔍 Processing semantic_blocks for file_id=%s from %d pages", file_id, len(pages))
    
#     for page in pages:
#         page_idx = page.get('page_index', 0)
#         semantic_blocks = page.get('semantic_blocks', [])
        
#         # Track hierarchy within page
#         current_title = ""
#         current_subtitle = ""
        
#         for block_idx, block in enumerate(semantic_blocks):
#             if not isinstance(block, dict):
#                 continue
            
#             block_type = block.get('type', 'unknown')
            
#             # Update hierarchical context
#             if block_type == 'title':
#                 current_title = clean_text(block.get('text', ''))
#             elif block_type == 'subtitle':
#                 current_subtitle = clean_text(block.get('text', ''))
            
#             # Generate unique document ID
#             doc_id = f"{file_id}_p{page_idx}_b{block_idx}"
            
#             # Base metadata common to all blocks
#             base_metadata = {
#                 "client_id": client_id,
#                 "domain_name": domain_name,
#                 "file_id": file_id,
#                 "doc_hash": doc_hash,
#                 "page_index": page_idx,
#                 "block_index": block_idx,
#                 "type": block_type,
#                 "source": "semantic_blocks",
#                 "parent_title": current_title,
#                 "section_title": current_subtitle,
#                 "importance_score": _get_importance_score(block_type),
#             }
            
#             # Process based on block type
#             if block_type == 'table_spec':
#                 # TABLE: Preserve structure while making it embedding-friendly
#                 content = _format_table_for_embedding(block)
#                 if content and len(content.strip()) > 10:
#                     corpus.append(content)
                    
#                     metadata = base_metadata.copy()
#                     metadata.update({
#                         "table_rows": json.dumps(block.get('rows', [])),
#                         "table_kv": json.dumps(block.get('kv', {})),
#                         "bbox": json.dumps(block.get('bbox', [])),
#                     })
#                     metadata_list.append(_sanitize_metadata(metadata))
#                     c_table += 1
            
#             elif block_type == 'figure':
#                 # FIGURE: Link image to caption and related text
#                 image_path = block.get('image', '')
#                 caption = clean_text(block.get('caption', ''))
#                 related_text = block.get('related_text', [])
                
#                 # Build embedding content from caption + related context
#                 content_parts = []
#                 if caption:
#                     content_parts.append(f"Figure: {caption}")
#                 if related_text:
#                     # Join related text snippets
#                     context = " ".join(clean_text(str(t)) for t in related_text if t)
#                     if context:
#                         content_parts.append(f"Context: {context}")
                
#                 content = " ".join(content_parts)
#                 if content and len(content.strip()) > 10:
#                     corpus.append(content)
                    
#                     metadata = base_metadata.copy()
#                     metadata.update({
#                         "image_path": image_path,
#                         "caption": caption,
#                         "related_text": json.dumps(related_text),
#                     })
#                     metadata_list.append(_sanitize_metadata(metadata))
#                     c_image += 1
            
#             elif block_type in {'title', 'subtitle', 'paragraph', 'list_item'}:
#                 # TEXT BLOCKS: Clean and potentially chunk
#                 text_content = clean_text(block.get('text', ''))
                
#                 if text_content and len(text_content.strip()) > 10:
#                     # For very long paragraphs, split into chunks
#                     if len(text_content) > 1000:
#                         chunks = chunk_text(text_content)
#                         for chunk_idx, chunk in enumerate(chunks):
#                             if chunk.strip():
#                                 corpus.append(chunk)
                                
#                                 metadata = base_metadata.copy()
#                                 metadata.update({
#                                     "chunk_index": chunk_idx,
#                                     "total_chunks": len(chunks),
#                                     "original_text": text_content[:200] + "..." if len(text_content) > 200 else text_content,
#                                 })
#                                 metadata_list.append(_sanitize_metadata(metadata))
#                                 c_text += 1
#                     else:
#                         corpus.append(text_content)
                        
#                         metadata = base_metadata.copy()
#                         if 'bbox' in block:
#                             metadata['bbox'] = json.dumps(block['bbox'])
                        
#                         metadata_list.append(_sanitize_metadata(metadata))
#                         c_text += 1
    
#     logger.info("✅ Processed semantic_blocks: %d text, %d tables, %d figures", c_text, c_table, c_image)
#     return corpus, metadata_list, c_text, c_table, c_image


# async def ingest_extracted_pdf_output(client_id: str, domain_name: str, file_id: str, doc_hash: str, res: dict) -> dict:
#     """
#     Ingest structured PDF extraction output (from pdf_universal_extractor_layout.py) into ChromaDB.
#     Processes final_dict and semantic_blocks_flat to create embeddings and store in vector DB.
#     """
#     corpus: list = []
#     metas: list = []
#     c_text = c_table = c_image = 0

#     logger.debug("ingest_extracted_pdf_output called: client_id=%s domain_name=%s file_id=%s doc_hash=%s", 
#                  client_id, domain_name, file_id, doc_hash)
    
#     # Analyze available data sources
#     semantic_blocks_flat = res.get('semantic_blocks_flat', {})
#     clean_data = semantic_blocks_flat.get('clean_data', [])
#     final_dict = res.get('final_dict', {})
#     pages_data = res.get('pages', [])
    
#     # Determine which data source to use (prioritized approach - use ONLY ONE source)
#     # PRIORITY: pages (semantic_blocks) > clean_data > final_dict
#     # Rationale: semantic_blocks provide the richest structure for hybrid multi-modal RAG
#     use_pages = isinstance(pages_data, list) and len(pages_data) > 0 and any(
#         page.get('semantic_blocks') for page in pages_data if isinstance(page, dict)
#     )
#     use_clean_data = not use_pages and isinstance(clean_data, list) and len(clean_data) > 0
#     use_final_dict = not use_pages and not use_clean_data and isinstance(final_dict, dict) and any(
#         final_dict.get(k) for k in ['text', 'table', 'images', 'real_table_text', 'real_image']
#     )
    
#     logger.info("Data source selection for file_id=%s: pages=%s (%d pages), clean_data=%s (len=%d), final_dict=%s", 
#                 file_id, use_pages, len(pages_data) if use_pages else 0,
#                 use_clean_data, len(clean_data) if use_clean_data else 0, use_final_dict)
    
#     print("\n" + "="*80)
#     print("📊 CHROMADB STORAGE DEBUGGER - Data Source Analysis")
#     print("="*80)
#     print(f"File ID: {file_id}")
#     print(f"Doc Hash: {doc_hash}")
#     print(f"Client ID: {client_id}")
#     print(f"Domain: {domain_name}")
#     print(f"\nAvailable Data Sources (Priority Order):")
#     print(f"  1️⃣  pages (semantic_blocks): {use_pages} (pages: {len(pages_data) if use_pages else 0}) [HYBRID MULTI-MODAL RAG]")
#     print(f"  2️⃣  clean_data: {use_clean_data} (items: {len(clean_data) if use_clean_data else 0})")
#     print(f"  3️⃣  final_dict: {use_final_dict}")
#     print("="*80 + "\n")
    
#     # PRIMARY APPROACH: Use pages > semantic_blocks (HYBRID MULTI-MODAL RAG)
#     # This is the PREFERRED source as it preserves:
#     # - Document structure (titles, subtitles, paragraphs, tables, figures)
#     # - Spatial context (bbox coordinates)
#     # - Table structure (rows, kv pairs)
#     # - Image links and related text
#     # - Hierarchical context (sections)
#     if use_pages:
#         logger.info("Using PRIMARY source: pages > semantic_blocks for file_id=%s (HYBRID MULTI-MODAL RAG)", file_id)
        
#         corpus, metas, c_text, c_table, c_image = _process_semantic_blocks(
#             pages_data, client_id, domain_name, file_id, doc_hash
#         )
        
#         print("\n📦 PRIMARY SOURCE: semantic_blocks Processing Complete")
#         print(f"Pages processed: {len(pages_data)}")
#         print(f"Text blocks: {c_text}")
#         print(f"Table blocks: {c_table}")
#         print(f"Figure blocks: {c_image}")
#         print(f"Total corpus items: {len(corpus)}")
#         if corpus:
#             print(f"\nSample corpus items (first 3):")
#             for i, item in enumerate(corpus[:3]):
#                 meta = metas[i] if i < len(metas) else {}
#                 print(f"  [{i}] Type: {meta.get('type', 'unknown')} | Page: {meta.get('page_index', 'N/A')} | Importance: {meta.get('importance_score', 0)}")
#                 print(f"      Preview: {item[:100]}...")
#                 print(f"      Hierarchy: {meta.get('parent_title', 'N/A')} > {meta.get('section_title', 'N/A')}")
#         print()
    
#     # SECONDARY APPROACH: Use semantic_blocks_flat clean_data (pre-processed, optimized chunks)
#     # This is a fallback when pages structure is not available
#     elif use_clean_data:
#         logger.info("Using SECONDARY source: clean_data with %d pre-chunked items for file_id=%s", 
#                    len(clean_data), file_id)
        
#         for idx, chunk_text in enumerate(clean_data):
#             if isinstance(chunk_text, str) and chunk_text.strip():
#                 original_length = len(chunk_text)
#                 cleaned_chunk = clean_text(chunk_text)
#                 cleaned_length = len(cleaned_chunk)
                
#                 # Only add chunks with meaningful content (longer than 10 characters)
#                 if cleaned_chunk and len(cleaned_chunk.strip()) > 10:
#                     corpus.append(cleaned_chunk)
#                     meta = {
#                         "type": "text",
#                         "idx": idx,
#                         "client_id": client_id,
#                         "domain_name": domain_name,
#                         "file_id": file_id,
#                         "doc_hash": doc_hash,
#                         "source": "processed_chunks",
#                         "original_length": original_length,
#                         "cleaned_length": cleaned_length,
#                     }
#                     metas.append(_sanitize_metadata(meta))
#                     c_text += 1
        
#         logger.info("Processed %d chunks from clean_data: %d text items", len(clean_data), c_text)
        
#         print("\n📦 SECONDARY SOURCE: clean_data Processing Complete")
#         print(f"Total chunks processed: {len(clean_data)}")
#         print(f"Text items added to corpus: {c_text}")
#         if corpus:
#             print(f"\nSample corpus items (first 3):")
#             for i, item in enumerate(corpus[:3]):
#                 print(f"  [{i}] Length: {len(item)} chars")
#                 print(f"      Preview: {item[:100]}...")
#                 print(f"      Metadata: {metas[i]}")
#         print()
    
#     # TERTIARY APPROACH: Process final_dict for categorized content (ONLY if pages and clean_data unavailable)
#     # This contains separate arrays for different content types
#     elif use_final_dict:
#         logger.info("Using TERTIARY source: final_dict for file_id=%s", file_id)
        
#         # Process text items
#         text_items = final_dict.get('text', [])
#         if text_items:
#             logger.info("Processing %d text items from final_dict", len(text_items))
        
#         for idx, text_item in enumerate(text_items):
#             if text_item and isinstance(text_item, str) and text_item.strip():
#                 cleaned_text = clean_text(text_item)
                
#                 # Split into smaller chunks if the text is very long
#                 if len(cleaned_text) > 1000:
#                     text_chunks = chunk_text(cleaned_text)
#                     for chunk_idx, chunk in enumerate(text_chunks):
#                         if chunk.strip() and len(chunk.strip()) > 10:
#                             corpus.append(chunk.strip())
#                             meta = {
#                                 "type": "text",
#                                 "idx": len(corpus) - 1,
#                                 "client_id": client_id,
#                                 "domain_name": domain_name,
#                                 "file_id": file_id,
#                                 "doc_hash": doc_hash,
#                                 "source": "final_dict_text_chunked",
#                                 "content_index": idx,
#                                 "chunk_index": chunk_idx,
#                             }
#                             metas.append(_sanitize_metadata(meta))
#                             c_text += 1
#                 elif len(cleaned_text.strip()) > 10:
#                     corpus.append(cleaned_text)
#                     meta = {
#                         "type": "text",
#                         "idx": len(corpus) - 1,
#                         "client_id": client_id,
#                         "domain_name": domain_name,
#                         "file_id": file_id,
#                         "doc_hash": doc_hash,
#                         "source": "final_dict_text",
#                         "content_index": idx,
#                     }
#                     metas.append(_sanitize_metadata(meta))
#                     c_text += 1
        
#         # Process table content from final_dict
#         for idx, table_content in enumerate(final_dict.get('table', [])):
#             if table_content and str(table_content).strip():
#                 corpus.append(str(table_content))
#                 meta = {
#                     "type": "table",
#                     "table_type": "spec",
#                     "idx": len(corpus) - 1,
#                     "client_id": client_id,
#                     "domain_name": domain_name,
#                     "file_id": file_id,
#                     "doc_hash": doc_hash,
#                     "source": "final_dict_table",
#                     "content_index": idx,
#                 }
#                 metas.append(_sanitize_metadata(meta))
#                 c_table += 1
        
#         # Process real table content from final_dict
#         for idx, table_content in enumerate(final_dict.get('real_table_text', [])):
#             if table_content and str(table_content).strip():
#                 corpus.append(str(table_content))
#                 meta = {
#                     "type": "table",
#                     "table_type": "real",
#                     "idx": len(corpus) - 1,
#                     "client_id": client_id,
#                     "domain_name": domain_name,
#                     "file_id": file_id,
#                     "doc_hash": doc_hash,
#                     "source": "final_dict_real_table",
#                     "content_index": idx,
#                 }
#                 metas.append(_sanitize_metadata(meta))
#                 c_table += 1
        
#         # Process images from final_dict
#         for idx, img_content in enumerate(final_dict.get('images', [])):
#             if img_content and str(img_content).strip():
#                 corpus.append(str(img_content))
#                 meta = {
#                     "type": "image",
#                     "idx": len(corpus) - 1,
#                     "client_id": client_id,
#                     "domain_name": domain_name,
#                     "file_id": file_id,
#                     "doc_hash": doc_hash,
#                     "source": "final_dict_images",
#                     "content_index": idx,
#                 }
#                 metas.append(_sanitize_metadata(meta))
#                 c_image += 1
        
#         # Process real_image from final_dict
#         for idx, img_content in enumerate(final_dict.get('real_image', [])):
#             if img_content and str(img_content).strip():
#                 corpus.append(str(img_content))
#                 meta = {
#                     "type": "image",
#                     "idx": len(corpus) - 1,
#                     "client_id": client_id,
#                     "domain_name": domain_name,
#                     "file_id": file_id,
#                     "doc_hash": doc_hash,
#                     "source": "final_dict_real_image",
#                     "content_index": idx,
#                 }
#                 metas.append(_sanitize_metadata(meta))
#                 c_image += 1
        
#         logger.info("Processed final_dict: %d text, %d table, %d image items", c_text, c_table, c_image)
        
#         print("\n📦 TERTIARY SOURCE: final_dict Processing Complete")
#         print(f"Text items: {c_text}")
#         print(f"Table items: {c_table}")
#         print(f"Image items: {c_image}")
#         print(f"Total corpus items: {len(corpus)}")
#         if corpus:
#             print(f"\nSample corpus items (first 3):")
#             for i, item in enumerate(corpus[:3]):
#                 meta = metas[i] if i < len(metas) else {}
#                 print(f"  [{i}] Type: {meta.get('type', 'unknown')} | Length: {len(item)} chars")
#                 print(f"      Preview: {item[:100]}...")
#                 print(f"      Source: {meta.get('source', 'unknown')}")
#         print()
    
#     # Summary of data ingestion
#     data_source_used = "semantic_blocks" if use_pages else ("clean_data" if use_clean_data else ("final_dict" if use_final_dict else "none"))
#     logger.info("Prepared %d corpus items (text=%d table=%d image=%d) from source='%s' for file_id=%s", 
#                 len(corpus), c_text, c_table, c_image, data_source_used, file_id)
    
#     print("\n" + "="*80)
#     print("📊 CORPUS SUMMARY BEFORE EMBEDDING")
#     print("="*80)
#     print(f"Data Source Used: {data_source_used.upper()}")
#     print(f"Total Corpus Items: {len(corpus)}")
#     print(f"Total Metadata Items: {len(metas)}")
#     print(f"\nBreakdown by Type:")
#     print(f"  📝 Text: {c_text}")
#     print(f"  📊 Tables: {c_table}")
#     print(f"  🖼️  Images: {c_image}")
#     print("="*80 + "\n")

#     if not corpus:
#         logger.warning("No corpus items found for file_id=%s - nothing to ingest", file_id)
#         return {
#             "client_id": client_id,
#             "domain_name": domain_name,
#             "file_id": file_id,
#             "doc_hash": doc_hash,
#             "chunks_total": 0,
#             "chunks_by_type": {"text": 0, "table": 0, "image": 0},
#             "skipped": True,
#             "reason": "no content to ingest",
#         }

#     # Generate embeddings for all corpus items
#     embeddings = res.get("embeddings", [])
#     if not embeddings or len(embeddings) != len(corpus):
#         try:
#             logger.info("Generating embeddings for %d corpus items (file_id=%s)...", len(corpus), file_id)
#             print("\n🔄 Generating Embeddings...")
#             print(f"Input: {len(corpus)} text chunks")
#             print(f"Model: BAAI/bge-base-en-v1.5 (768-dimensional vectors)")
            
#             raw_embs = await asyncio.to_thread(get_embedder().encode, corpus)
#             embeddings = _to_pylist_embeddings(raw_embs)
            
#             logger.info("Generated %d embeddings successfully for file_id=%s", len(embeddings), file_id)
#             print(f"✅ Generated: {len(embeddings)} embeddings")
#             if embeddings:
#                 print(f"Sample embedding [0]: {embeddings[0][:5]}... (showing first 5 dimensions)")
#                 print(f"Embedding dimension: {len(embeddings[0])}")
#             print()
#         except Exception as e:
#             logger.exception("ingest_extracted_pdf_output: embedder.encode failed: %s", e)
#             embeddings = []
#             logger.warning("Proceeding without embeddings - ChromaDB will compute them later")

#     # Create unique IDs for each chunk
#     ids = [f"{doc_hash}:{file_id}:{i}" for i in range(len(corpus))]

#     # Add to ChromaDB with proper error handling
#     async with collection_lock(domain_name):
#         coll = _get_collection(domain_name)
        
#         # Check if already ingested
#         if _exists_by_doc_hash(coll, doc_hash):
#             logger.info("File already ingested: file_id=%s doc_hash=%s - skipping", file_id, doc_hash)
#             return {
#                 "client_id": client_id,
#                 "domain_name": domain_name,
#                 "file_id": file_id,
#                 "doc_hash": doc_hash,
#                 "chunks_total": 0,
#                 "chunks_by_type": {"text": 0, "table": 0, "image": 0},
#                 "skipped": True,
#                 "reason": "already ingested",
#             }

#         logger.info(
#             "ingest_extracted_pdf_output: adding to collection=%s file_id=%s doc_hash=%s chunks=%d (text=%d table=%d image=%d) embeds=%s",
#             _coll_name(domain_name), file_id, doc_hash, len(corpus), c_text, c_table, c_image,
#             ("present" if embeddings else "absent")
#         )
        
#         print("\n" + "="*80)
#         print("💾 CHROMADB STORAGE STRUCTURE")
#         print("="*80)
#         print(f"Collection Name: {_coll_name(domain_name)}")
#         print(f"Storage Path: {CHROMA_DB_DIR}")
#         print(f"\nData to be stored:")
#         print(f"  • Documents: {len(corpus)} items")
#         print(f"  • Embeddings: {len(embeddings)} vectors ({'✅ provided' if embeddings else '❌ will be computed by ChromaDB'})")
#         print(f"  • Metadata: {len(metas)} records")
#         print(f"  • IDs: {len(ids)} unique identifiers")
#         print(f"\nID Format: {ids[0] if ids else 'N/A'}")
#         print(f"  Pattern: {doc_hash}:{file_id}:<index>")
#         print("="*80 + "\n")

#         try:
#             # Add to ChromaDB with or without embeddings
#             if embeddings and len(embeddings) == len(corpus):
#                 coll.add(documents=corpus, embeddings=embeddings, metadatas=metas, ids=ids)
#                 logger.info("Successfully added %d items with embeddings to ChromaDB for file_id=%s", len(corpus), file_id)
#                 print("✅ Stored WITH embeddings")
#             else:
#                 # Add without embeddings - ChromaDB will compute them later if needed
#                 coll.add(documents=corpus, metadatas=metas, ids=ids)
#                 logger.info("Successfully added %d items without embeddings to ChromaDB for file_id=%s", len(corpus), file_id)
#                 print("✅ Stored WITHOUT embeddings (ChromaDB will compute)")
            
#             # Show sample of what was stored
#             print("\n" + "="*80)
#             print("✅ STORAGE COMPLETE - Sample Records in ChromaDB")
#             print("="*80)
            
#             # Show first 3 stored records
#             for i in range(min(3, len(corpus))):
#                 print(f"\n📄 Record #{i+1}:")
#                 print(f"  ID: {ids[i]}")
#                 print(f"  Document (first 100 chars): {corpus[i][:100]}...")
#                 if embeddings and i < len(embeddings):
#                     print(f"  Embedding: [{embeddings[i][:3]}...] (768-dim vector)")
#                 print(f"  Metadata:")
#                 for key, value in metas[i].items():
#                     if isinstance(value, str) and len(value) > 50:
#                         print(f"    - {key}: {value[:50]}...")
#                     else:
#                         print(f"    - {key}: {value}")
            
#             print(f"\n📊 Collection Stats After Insertion:")
#             print(f"  Total records in collection: {coll.count()}")
#             print(f"  Records added this session: {len(corpus)}")
#             print("="*80 + "\n")
#         except Exception as e:
#             logger.exception("ingest_extracted_pdf_output: coll.add failed for file_id=%s: %s", file_id, e)
#             raise

#     return {
#         "client_id": client_id,
#         "domain_name": domain_name,
#         "file_id": file_id,
#         "doc_hash": doc_hash,
#         "chunks_total": len(corpus),
#         "chunks_by_type": {"text": c_text, "table": c_table, "image": c_image},
#         "skipped": False,
#         "embeddings_generated": len(embeddings) if embeddings else 0,
#     }




# multi_tenant_router.py
from fastapi import APIRouter, HTTPException
from typing import Optional, List, Dict, Any
from pathlib import Path
import os, re, json, hashlib, asyncio, logging, sys
from collections import defaultdict

from langchain.text_splitter import RecursiveCharacterTextSplitter
from FlagEmbedding import FlagAutoModel
from pinecone import Pinecone
from sqlalchemy import text

# ---- import DB session factory only (no ORM models) ----
sys.path.append("/home/ddata/development/apidev.ddatatechnologies.com/KFlow/kflow_api")
from app.db.database import SessionLocal
from pdf_universal_extractor_layout import pdf_content_summary

logger = logging.getLogger(__name__)
router = APIRouter()

# ====== CONFIG ======
KFLOW_UPLOAD_ROOT = Path(
    "/home/ddata/development/apidev.ddatatechnologies.com/KFlow/kflow_api/uploads"
).resolve()

WORK_ROOT     = (Path(__file__).resolve().parent / "kflowdb").resolve()
ASSET_DIR     = WORK_ROOT / "assets"

# ====== PINECONE CONFIG ======
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY", "YOUR-PINECONE-API-KEY-HERE")
PINECONE_INDEX_NAME = "kflow-documents"

SUPPORTED_EXTS = {".pdf", ".txt", ".docx", ".csv", ".xlsx", ".png", ".jpg", ".jpeg"}

# ---- per-collection async locks (serialize writes by DOMAIN collection) ----
_collection_locks = defaultdict(asyncio.Lock)
def collection_lock(domain_name: str) -> asyncio.Lock:
    key = re.sub(r"[^A-Za-z0-9_\-.]+", "_", (domain_name or "").strip()) or "default"
    return _collection_locks[key]

# ====== UTILS ======
def _sanitize(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_\-.]+", "_", (s or "").strip()) or "default"

def _file_hash(p: Path) -> str:
    try:
        st = p.stat()
        base = f"{str(p)}::{st.st_size}::{int(st.st_mtime)}"
        return hashlib.sha1(base.encode("utf-8")).hexdigest()
    except FileNotFoundError:
        return hashlib.sha1(str(p).encode("utf-8")).hexdigest()

def _list_supported(root: Path, recursive: bool = True) -> List[Path]:
    if not root.exists():
        return []
    it = root.rglob("*") if recursive else root.glob("*")
    out: List[Path] = []
    for p in it:
        if not p.is_file():
            continue
        if "processed" in p.parts:
            continue
        if p.suffix.lower() in SUPPORTED_EXTS:
            out.append(p)
    return out

# def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 0) -> list[str]:
#     """
#     Fast, non-semantic chunking.
#     Use this for AI-generated or already-coherent text.
#     """
#     if not text:
#         return []

#     step = max(chunk_size - overlap, 1)
#     return [
#         text[i:i + chunk_size]
#         for i in range(0, len(text), step)
#     ]

# ---- text split + embed ----
_text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
_embedder = None
_semantic_chunker = None

def get_embedder():
    global _embedder
    if _embedder is None:
        _embedder = FlagAutoModel.from_finetuned("BAAI/bge-base-en-v1.5", use_fp16=True)
    return _embedder

def get_semantic_chunker():
    """Get or create semantic chunker with embedding model."""
    global _semantic_chunker
    if _semantic_chunker is None:
        from langchain_experimental.text_splitter import SemanticChunker
        from langchain_huggingface import HuggingFaceEmbeddings
        
        # Create embeddings model for semantic chunking
        embeddings = HuggingFaceEmbeddings(
            model_name="BAAI/bge-base-en-v1.5",
            model_kwargs={'device': 'cpu'},
            encode_kwargs={'normalize_embeddings': True}
        )
        
        # Create semantic chunker with breakpoint threshold
        _semantic_chunker = SemanticChunker(
            embeddings=embeddings,
            breakpoint_threshold_type="percentile",
            breakpoint_threshold_amount=85
        )
    
    return _semantic_chunker

def semantic_chunk_text(s: str) -> List[str]:
    """
    Chunk text using semantic chunking to create meaningful segments.
    Each chunk will be less than 500 words while respecting semantic boundaries.
    
    Args:
        s: Input text string to chunk
        
    Returns:
        List of text chunks, each under 500 words
    """
    s = (s or "").strip()
    if not s:
        return []
    
    try:
        # Use semantic chunker for better context preservation
        chunker = get_semantic_chunker()
        semantic_chunks = chunker.split_text(s)
        
        # Further split any chunks that exceed 500 words
        final_chunks = []
        for chunk in semantic_chunks:
            word_count = len(chunk.split())
            
            if word_count <= 500:
                final_chunks.append(chunk)
            else:
                # Split large chunks by words
                words = chunk.split()
                for i in range(0, len(words), 450):  # 450 words with 50 word overlap
                    sub_chunk = ' '.join(words[i:i+500])
                    if sub_chunk.strip():
                        final_chunks.append(sub_chunk)
        
        return final_chunks
    
    except Exception as e:
        print(f"⚠️ Semantic chunking failed: {e}. Falling back to character-based splitting.")
        # Fallback to character-based splitting if semantic chunking fails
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

def _sanitize_metadata(meta: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in meta.items():
        if v is None:
            out[k] = ""
        elif isinstance(v, (str, int, float, bool)):
            out[k] = v
        else:
            out[k] = json.dumps(v, ensure_ascii=False)
    return out

# ---- optional extractors for non-PDF types ----
try:
    from docx import Document as _DocxDocument
except Exception:
    _DocxDocument = None

try:
    import pandas as _pd
except Exception:
    _pd = None

try:
    import pytesseract as _pyt
    from PIL import Image as _PILImage
except Exception:
    _pyt = None
    _PILImage = None

def _extract_txt(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return ""

def _extract_docx(path: Path) -> str:
    if _DocxDocument is None:
        return ""
    try:
        d = _DocxDocument(str(path))
        return "\n".join(p.text for p in d.paragraphs)
    except Exception:
        return ""

def _extract_csv(path: Path) -> str:
    if _pd is None:
        return ""
    try:
        df = _pd.read_csv(path)
        return df.to_csv(index=False)
    except Exception:
        return ""

def _extract_xlsx(path: Path) -> str:
    if _pd is None:
        return ""
    try:
        xls = _pd.ExcelFile(path)
        parts = []
        for sheet in xls.sheet_names:
            df = xls.parse(sheet)
            parts.append(f"### Sheet: {sheet}\n{df.to_csv(index=False)}")
        return "\n\n".join(parts)
    except Exception:
        return ""

def _extract_image_ocr(path: Path) -> str:
    if _pyt is None or _PILImage is None:
        return ""
    try:
        img = _PILImage.open(path)
        return _pyt.image_to_string(img)
    except Exception:
        return ""

def _extract_plain_text(path: Path) -> str:
    ext = path.suffix.lower()
    if ext == ".pdf":   return extract_text_from_pdf(str(path))
    if ext == ".txt":   return _extract_txt(path)
    if ext == ".docx":  return _extract_docx(path)
    if ext == ".csv":   return _extract_csv(path)
    if ext == ".xlsx":  return _extract_xlsx(path)
    if ext in {".png", ".jpg", ".jpeg"}: return _extract_image_ocr(path)

    print(f"Unsupported file type: {ext} - skipping extraction")
    return ""

# ---- Reuse your extractors (in repo) ----
from upload_pdf import extract_text_from_pdf
from pdf_extract import extract_tables
from image_test import extract_images

# ======================= Pinecone helpers =======================
_pinecone_client = None

def _get_pinecone_client():
    """Get or initialize Pinecone client."""
    global _pinecone_client
    if _pinecone_client is None:
        _pinecone_client = Pinecone(api_key=PINECONE_API_KEY)
    return _pinecone_client

def _get_pinecone_index():
    """Get Pinecone index by name."""
    pc = _get_pinecone_client()
    return pc.Index(PINECONE_INDEX_NAME)

def _namespace_from_domain(domain_name: str) -> str:
    """Convert domain name to Pinecone namespace."""
    return _sanitize(domain_name)

def _exists_by_doc_hash(doc_hash: str, domain_name: str) -> bool:
    """Check if document already exists in Pinecone by doc_hash."""
    try:
        index = _get_pinecone_index()
        namespace = _namespace_from_domain(domain_name)
        
        # Query with metadata filter for doc_hash
        results = index.query(
            vector=[0.0] * 768,  # Dummy vector for metadata-only query
            top_k=1,
            namespace=namespace,
            filter={"doc_hash": {"$eq": doc_hash}},
            include_metadata=True
        )
        return len(results.get("matches", [])) > 0
    except Exception as e:
        print(f"⚠️ _exists_by_doc_hash error: {e}")
        return False

# ======================= DELETE =======================
# ---- shared delete helper (used by daemon + route) ----
async def _delete_chunks(domain_name: str, file_id: str, *, client_id: str, doc_hash: Optional[str] = None) -> Dict[str, Any]:
    """
    Delete chunks for one (client_id, domain_name, file_id) from Pinecone.
    """
    try:
        index = _get_pinecone_index()
        namespace = _namespace_from_domain(domain_name)
        
        # Build filter for deletion
        filter_conditions = {
            "file_id": {"$eq": file_id},
            "client_id": {"$eq": client_id},
            "domain_name": {"$eq": domain_name},
        }
        
        if doc_hash:
            filter_conditions["doc_hash"] = {"$eq": doc_hash}
        
        # Delete vectors matching the filter
        index.delete(
            filter={"$and": [filter_conditions]},
            namespace=namespace
        )
        
        print(f"Deleted chunks: domain={domain_name}, file_id={file_id}, client_id={client_id}")
        return {"status": "deleted", "file_id": file_id, "domain_name": domain_name}
    except Exception as e:
        print(f"❌ _delete_chunks error: {e}")
        raise

# ======================= INGEST (directory by domain) =======================
async def _ingest_domain_dir(client_id: str, domain_name: str, mode: str = "incremental") -> Dict[str, Any]:
    """
    Optional one-off to ingest a whole domain folder on disk:
    uploads/<client_id>/<domain_name>/*
    """
    domain_dir = (KFLOW_UPLOAD_ROOT / _sanitize(client_id) / _sanitize(domain_name)).resolve()
    if not domain_dir.exists():
        raise HTTPException(404, f"Uploads folder not found for domain={domain_name}: {domain_dir}")

    ASSET_DIR.mkdir(parents=True, exist_ok=True)

    if mode == "full":
        async with collection_lock(domain_name):
            client = PersistentClient(path=CHROMA_DB_DIR)
            try:
                client.delete_collection(name=_coll_name(domain_name))
            except Exception:
                pass
            _ = _get_collection(domain_name)

    files = _list_supported(domain_dir, recursive=True)

    file_summaries: List[Dict[str, Any]] = []
    added_files, skipped_files = [], []
    added_chunks = 0

    for fp in files:
        # run pdf extractor in a thread and write assets into kflowdb/assets/<pdf-stem>:
        output_dir = ASSET_DIR / fp.stem
        output_dir.mkdir(parents=True, exist_ok=True)

        try:
            # call the extractor in a thread (this returns either a summary or a structured dict)
            res = await asyncio.to_thread(
                pdf_content_summary,
                str(fp),             # pdf_path (use the file path from FS)
                client_id,           # client_id passed into _ingest_domain_dir
                domain_name,         # domain_name passed into _ingest_domain_dir
                None,                # file_id (unknown in FS-walk)
                None,                # doc_hash (let function compute if desired)
                False,               # do_ocr
                str(output_dir)      # output_dir -> kflowdb/assets/<pdf-stem>
            )
        except Exception as e:
            print(f"❌ FS-ingest failed for {fp}: {e}")
            file_summaries.append({"file": str(fp), "error": str(e)})
            skipped_files.append(str(fp))
            continue

        # append extractor result (may be structured or simple summary)
        file_summaries.append(res)

        # Robust detection for structured extractor output:
        structured_keys = {"semantic_blocks", "pages", "semantic_blocks_flat", "real_tables", "spec_tables", "images", "metadatas", "embeddings"}
        if isinstance(res, dict) and any(k in res for k in structured_keys):
            try:
                # doc_hash: let extractor supply it or compute from file
                doc_hash = res.get("doc_hash") or _file_hash(fp)
                print(f"✅ FS-ingest: structured output detected for {fp} doc_hash={doc_hash}")
                ingest_res = await ingest_extracted_pdf_output(client_id, domain_name, None, doc_hash, res)
                print(f"✅ FS-ingest: ingestion completed")
                # replace res with the final ingest result for summary bookkeeping
                res = ingest_res
            except Exception:
                print(f"❌ FS-ingest: ingestion failed for {fp}")

        # keep existing bookkeeping (works for both extractor-summary and ingest result)
        if res.get("skipped"):
            skipped_files.append(str(fp))
        else:
            added_files.append(str(fp))
            added_chunks += res.get("chunks_total", 0)




    return {
        "status": "success",
        "collection": _coll_name(domain_name),
        "client_id": client_id,
        "domain_name": domain_name,
        "mode": mode,
        "added_files": added_files,
        "skipped_files": skipped_files,
        "added_chunks": added_chunks,
        "files": file_summaries
    }

# ======================= PUBLIC ROUTES (optional) =======================
@router.post("/rag/ingest/domain/{client_id}/{domain_name}")
async def ingest_domain(client_id: str, domain_name: str, mode: Optional[str] = "incremental"):
    return await _ingest_domain_dir(client_id=client_id, domain_name=domain_name, mode=mode)

@router.get("/rag/collections/{domain_name}")
def collection_info(domain_name: str):
    coll = _get_collection(domain_name)
    return {"collection": _coll_name(domain_name), "count": coll.count()}

# ====== STATE (for auto-cleanup of deletions) ======
STATE_FILE = WORK_ROOT / "ingest_state.json"

def _load_state() -> Dict[str, Any]:
    if not STATE_FILE.exists():
        return {"processed": {}}
    try:
        return json.loads(STATE_FILE.read_text())
    except Exception:
        return {"processed": {}}

def _save_state(s: Dict[str, Any]) -> None:
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    STATE_FILE.write_text(json.dumps(s, indent=2))

def _normalize_processed_map(proc: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for k, v in (proc or {}).items():
        if isinstance(v, dict):
            out[k] = {
                "client_id":  v.get("client_id"),
                "domain_name": v.get("domain_name"),
                "doc_hash":   v.get("doc_hash"),
                "file_path":  v.get("file_path"),
            }
        elif isinstance(v, str):
            out[k] = {"doc_hash": v}
        else:
            out[k] = {}
    return out

from typing import Dict

import asyncio, logging

from docx import Document


# --- DOCX extractor ---
def docx_content_summary(file_path, client_id, domain_name, file_id, doc_hash, do_ocr=False, output_dir=None):
    """
    Extracts text from DOCX files and returns a dict compatible with ingestion.
    """
    doc = Document(file_path)
    full_text = [p.text.strip() for p in doc.paragraphs if p.text.strip()]

    from langchain.text_splitter import RecursiveCharacterTextSplitter
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=0)
    chunks = splitter.split_text("\n".join(full_text))

    return {
        "client_id": client_id,
        "domain_name": domain_name,
        "file_id": file_id,
        "doc_hash": doc_hash,
        "pages_count": len(chunks),
        "pages": chunks,
        "final_dict": {"text": chunks, "table": [], "images": []},
        "semantic_blocks_flat": {"clean_data": chunks},
        "metadatas": [{"type": "text", "idx": i} for i in range(len(chunks))],
        "embeddings_ids": [],
        "embeddings": [],
        "chunks_total": len(chunks),
        "chunks_by_type": {"text": len(chunks), "table": 0, "image": 0},
        "skipped": False
    }


@router.post("/rag/ingest/all-new")
async def ingest_all_new():
    state = _load_state()
    processed: Dict[str, Dict[str, str]] = _normalize_processed_map(state.get("processed", {}))
    results = {"ingested": [], "skipped": [], "errors": [], "deleted": []}

    try:
        with SessionLocal() as db:
            active_rows = db.execute(
                text("SELECT id, client_id, domain_name, file_path FROM knowledge_base WHERE is_active = 1")
            ).fetchall()
            all_rows = db.execute(text("SELECT id FROM knowledge_base")).fetchall()
    except Exception as e:
        raise HTTPException(503, f"DB access failed: {e}")

    # Build active snapshot
    current_active: Dict[str, Dict[str, str]] = {}
    for row in active_rows:
        file_id = str(row.id)
        cid = str(row.client_id)
        dom = str(row.domain_name or "")
        rel = str(row.file_path or "")

        abs_path = (Path("/home/ddata/development/apidev.ddatatechnologies.com/KFlow/kflow_api") / rel)
        if not abs_path.exists():
            alt = Path(rel)
            abs_path = alt if alt.exists() else abs_path

        current_active[file_id] = {
            "client_id": cid,
            "domain_name": dom,
            "file_path": str(abs_path),
            "rel_path": rel
        }

    present_ids = {str(r.id) for r in all_rows}

    # --- A) hard deletions ---
    removed_ids = set(processed.keys()) - present_ids
    for file_id in removed_ids:
        info = processed.get(file_id, {})
        cid = info.get("client_id")
        dom = info.get("domain_name")
        if dom:
            del_res = await _delete_chunks(dom, file_id, client_id=cid)
            results["deleted"].append(del_res)
        processed.pop(file_id, None)

    # --- B) additions/changes ---
    for file_id, info in current_active.items():
        cid = info["client_id"]
        dom = info["domain_name"]
        abs_path = Path(info["file_path"])

        if not abs_path.exists():
            err = "missing file"
            print(f"❌ Missing file: file_id={file_id}")
            results["errors"].append({"file_id": file_id, "file": info.get("rel_path"), "error": err})
            continue

        new_hash = _file_hash(abs_path)
        prev = processed.get(file_id)

        # Remove old version if domain/content changed
        if prev:
            prev_cid = prev.get("client_id")
            prev_dom = prev.get("domain_name")
            prev_hash = prev.get("doc_hash")
            if (prev_dom and prev_dom != dom) or (prev_cid and prev_cid != cid) or (prev_hash and prev_hash != new_hash):
                try:
                    del_res = await _delete_chunks(prev_dom or dom, file_id, client_id=prev_cid, doc_hash=prev_hash)
                    results["deleted"].append(del_res)
                except Exception as e:
                    results["errors"].append({"file_id": file_id, "file": str(abs_path), "error": f"cleanup old version failed: {e}"})

        # Ingest if new or changed
        if (not prev) or (prev.get("doc_hash") != new_hash) or (prev.get("domain_name") != dom) or (prev.get("client_id") != cid):
            try:
                output_dir = ASSET_DIR / abs_path.stem
                output_dir.mkdir(parents=True, exist_ok=True)

                # --- Choose extractor by file type ---
                file_ext = abs_path.suffix.lower()
                if file_ext == ".pdf":
                    extractor_func = pdf_content_summary
                elif file_ext in [".docx", ".doc"]:
                    extractor_func = docx_content_summary
                else:
                    print(f"Unsupported file type for file_id={file_id} abs_path={abs_path}")
                    results["errors"].append({"file_id": file_id, "file": str(abs_path), "error": f"unsupported file type {file_ext}"})
                    continue

                # Run extractor in a thread
                res = await asyncio.to_thread(
                    extractor_func,
                    str(abs_path),
                    cid,
                    dom,
                    file_id,
                    new_hash,
                    False,
                    str(output_dir)
                )

                # Ingest structured output
                structured_keys = {"semantic_blocks", "pages", "semantic_blocks_flat", "final_dict", "metadatas", "embeddings"}
                if isinstance(res, dict) and any(k in res for k in structured_keys):
                    try:
                        doc_hash = res.get("doc_hash") or new_hash
                        print(f"DB-ingest: structured output detected for file_id={file_id} abs_path={abs_path} doc_hash={doc_hash} — calling ingest_extracted_pdf_output; result_keys={list(res.keys())}")
                        ingest_res = await ingest_extracted_pdf_output(cid, dom, file_id, doc_hash, res)
                        print(f"DB-ingest: ingest_extracted_pdf_output returned for file_id={file_id}: {ingest_res}")
                        res = ingest_res
                    except Exception as e:
                        print(f"DB-ingest: ingest_extracted_pdf_output failed for file_id={file_id} abs_path={abs_path}: {e}")

                # Bookkeeping - ALWAYS update processed state to prevent re-ingestion
                processed[file_id] = {
                    "client_id": cid,
                    "domain_name": dom,
                    "doc_hash": res.get("doc_hash") or new_hash,
                    "file_path": str(abs_path)
                }
                
                if res.get("skipped"):
                    results["skipped"].append({"file_id": file_id, "file": str(abs_path), "reason": res.get("reason")})
                else:
                    results["ingested"].append(res)

            except Exception as e:
                logger.exception("ingest_all_new: error processing file_id=%s abs_path=%s", file_id, abs_path)
                results["errors"].append({"file_id": file_id, "file": str(abs_path), "error": str(e)})
        else:
            results["skipped"].append({"file_id": file_id, "file": str(abs_path), "reason": "already up-to-date"})

    state["processed"] = processed
    _save_state(state)
    return results


# ====== Delete by file_id (DB lookup -> right domain) ======
@router.delete("/rag/file/{file_id}")
async def delete_file_by_id(file_id: str, doc_hash: Optional[str] = None):
    """
    Resolve (domain_name, client_id) via DB, then delete from that collection.
    """
    try:
        with SessionLocal() as db:
            row = db.execute(
                text("SELECT client_id, domain_name FROM knowledge_base WHERE id = :fid LIMIT 1"),
                {"fid": file_id},
            ).fetchone()
    except Exception as e:
        raise HTTPException(503, f"DB access failed: {e}")

    if not row:
        # Fallback: if row was deleted already, try state file
        state = _load_state()
        prev = (state.get("processed", {}) or {}).get(file_id, {})
        dom = prev.get("domain_name")
        cid = prev.get("client_id")
        if not dom:
            raise HTTPException(404, "file_id not found in DB or state")
        return await _delete_chunks(dom, file_id, client_id=cid, doc_hash=doc_hash)

    cid  = str(row.client_id)
    dom  = str(row.domain_name or "")
    if not dom:
        raise HTTPException(400, "Row has empty domain_name; cannot resolve collection")
    return await _delete_chunks(dom, file_id, client_id=cid, doc_hash=doc_hash)

# ====== Debug search (by domain collection + fence by client_id) ======
@router.get("/rag/debug/search/{domain_name}")
def debug_search(domain_name: str, client_id: str, q: str, k: int = 5):
    coll = _get_collection(domain_name)
    res = coll.query(
        query_texts=[q],
        n_results=k,
        include=["ids", "metadatas", "documents", "distances"],
        where=_where_filter(client_id=client_id) or None,  # <-- wrap with helper
    )
    out = []
    for i in range(len(res["ids"][0])):
        meta = (res["metadatas"][0][i] or {})
        out.append({
            "id": res["ids"][0][i],
            "distance": res["distances"][0][i],
            "client_id": meta.get("client_id"),
            "domain_name": meta.get("domain_name"),
            "file_id": meta.get("file_id"),
            "doc_hash": meta.get("doc_hash"),
            "source_file": meta.get("source_file"),
            "type": meta.get("type"),
            "snippet": (res["documents"][0][i] or "")[:200]
        })
    return {"domain_name": domain_name, "collection": _coll_name(domain_name), "results": out, "collection_count": coll.count()}


def _to_pylist_embeddings(embs):
    """Convert numpy/torch arrays into plain python lists"""
    out = []
    if embs is None:
        return []

    for e in embs:
        try:
            import numpy as _np
            if isinstance(e, _np.ndarray):
                out.append(e.astype(float).tolist())
                continue
        except Exception:
            pass
        try:
            import torch as _torch
            if isinstance(e, _torch.Tensor):
                out.append(e.detach().cpu().numpy().astype(float).tolist())
                continue
        except Exception:
            pass
        try:
            # if it's already list-like
            out.append([float(x) for x in e])
        except Exception:
            # last resort: pad with empty list to keep indexing consistent
            out.append([])
    return out


def _format_table_for_embedding(block: dict) -> str:
    """Format table structure for better embedding quality.
    
    Converts table rows and key-value pairs into natural language text
    that preserves semantic relationships while being embedding-friendly.
    
    Args:
        block: Table block with 'rows' and/or 'kv' fields
    
    Returns:
        Formatted table text for embedding
    """
    parts = []
    
    # Process key-value pairs (most important for structured data retrieval)
    kv = block.get('kv', {})
    if isinstance(kv, dict) and kv:
        parts.append("Table Specifications:")
        for key, value in kv.items():
            # Clean spaced-out text in keys and values
            clean_key = clean_text(str(key))
            clean_val = clean_text(str(value))
            parts.append(f"{clean_key}: {clean_val}")
    
    # Process table rows as structured text
    rows = block.get('rows', [])
    if isinstance(rows, list) and rows:
        if not kv:  # Only add header if we haven't added kv pairs
            parts.append("Table Data:")
        
        # First row might be headers
        if rows and len(rows) > 0:
            headers = rows[0] if isinstance(rows[0], list) else []
            data_rows = rows[1:] if len(rows) > 1 else []
            
            # If we have clear headers and data
            if headers and data_rows:
                for data_row in data_rows:
                    if isinstance(data_row, list) and len(data_row) == len(headers):
                        row_parts = []
                        for header, value in zip(headers, data_row):
                            if header and value:
                                clean_h = clean_text(str(header))
                                clean_v = clean_text(str(value))
                                row_parts.append(f"{clean_h}: {clean_v}")
                        if row_parts:
                            parts.append(", ".join(row_parts))
            else:
                # Fallback: just join all rows
                for row in rows:
                    if isinstance(row, list):
                        row_text = " | ".join(clean_text(str(cell)) for cell in row if cell)
                        if row_text:
                            parts.append(row_text)
    
    # Get text content if available
    text = block.get('text', '')
    if text:
        parts.insert(0, clean_text(text))
    
    return " ".join(parts) if parts else ""


def _get_importance_score(block_type: str) -> float:
    """Calculate importance score based on semantic block type.
    
    Scoring hierarchy:
    - title: 1.0 (highest priority - document structure)
    - subtitle: 0.95 (section headers)
    - table_spec: 0.9 (structured data - high value for RAG)
    - figure: 0.7 (visual content with captions)
    - paragraph: 0.5 (standard content)
    - list_item: 0.4 (enumerated content)
    - unknown: 0.3 (fallback)
    
    Args:
        block_type: Type of semantic block
    
    Returns:
        Importance score between 0.0 and 1.0
    """
    scores = {
        'title': 1.0,
        'subtitle': 0.95,
        'table_spec': 0.9,
        'figure': 0.7,
        'paragraph': 0.5,
        'list_item': 0.4,
    }
    return scores.get(block_type, 0.3)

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


def _process_semantic_blocks(pages: list, client_id: str, domain_name: str, file_id: str, doc_hash: str) -> tuple:
    """Process semantic_blocks from pages structure to create enriched documents.
    
    This is the PREFERRED approach for hybrid multi-modal RAG as it:
    - Preserves document structure (titles, subtitles, paragraphs, tables, figures)
    - Maintains spatial context (bbox coordinates)
    - Links images to related text
    - Preserves table structure (rows, kv pairs)
    - Enables hierarchical context (section tracking)
    - Supports importance-based retrieval
    
    Args:
        pages: List of page dictionaries with semantic_blocks
        client_id: Client identifier
        domain_name: Domain name
        file_id: File identifier
        doc_hash: Document hash
    
    Returns:
        Tuple of (corpus, metadata_list, text_count, table_count, image_count)
    """
    corpus = []
    metadata_list = []
    c_text = c_table = c_image = 0
    
    logger.info("🔍 Processing semantic_blocks for file_id=%s from %d pages", file_id, len(pages))
    
    for page in pages:
        page_idx = page.get('page_index', 0)
        semantic_blocks = page.get('semantic_blocks', [])
        
        # Track hierarchy within page
        current_title = ""
        current_subtitle = ""
        
        for block_idx, block in enumerate(semantic_blocks):
            if not isinstance(block, dict):
                continue
            
            block_type = block.get('type', 'unknown')
            
            # Update hierarchical context
            if block_type == 'title':
                current_title = clean_text(block.get('text', ''))
            elif block_type == 'subtitle':
                current_subtitle = clean_text(block.get('text', ''))
            
            # Generate unique document ID
            doc_id = f"{file_id}_p{page_idx}_b{block_idx}"
            
            # Base metadata common to all blocks
            base_metadata = {
                "client_id": client_id,
                "domain_name": domain_name,
                "file_id": file_id,
                "doc_hash": doc_hash,
                "page_index": page_idx,
                "block_index": block_idx,
                "type": block_type,
                "source": "semantic_blocks",
                "parent_title": current_title,
                "section_title": current_subtitle,
                "importance_score": _get_importance_score(block_type),
            }
            
            # Process based on block type
            if block_type == 'table_spec':
                # TABLE: Preserve structure while making it embedding-friendly
                content = _format_table_for_embedding(block)
                if content and len(content.strip()) > 10:
                    corpus.append(content)
                    
                    metadata = base_metadata.copy()
                    metadata.update({
                        "table_rows": json.dumps(block.get('rows', [])),
                        "table_kv": json.dumps(block.get('kv', {})),
                        "bbox": json.dumps(block.get('bbox', [])),
                    })
                    metadata_list.append(_sanitize_metadata(metadata))
                    c_table += 1
            
            elif block_type == 'figure':
                # FIGURE: Link image to caption and related text
                image_path = block.get('image', '')
                caption = clean_text(block.get('caption', ''))
                related_text = block.get('related_text', [])
                
                # Build embedding content from caption + related context
                content_parts = []
                if caption:
                    content_parts.append(f"Figure: {caption}")
                if related_text:
                    # Join related text snippets
                    context = " ".join(clean_text(str(t)) for t in related_text if t)
                    if context:
                        content_parts.append(f"Context: {context}")
                
                content = " ".join(content_parts)
                if content and len(content.strip()) > 10:
                    corpus.append(content)
                    
                    metadata = base_metadata.copy()
                    metadata.update({
                        "image_path": image_path,
                        "caption": caption,
                        "related_text": json.dumps(related_text),
                    })
                    metadata_list.append(_sanitize_metadata(metadata))
                    c_image += 1
            
            elif block_type in {'title', 'subtitle', 'paragraph', 'list_item'}:
                # TEXT BLOCKS: Clean and potentially chunk
                text_content = clean_text(block.get('text', ''))
                
                if text_content and len(text_content.strip()) > 10:
                    # For very long paragraphs, split into chunks

                    if len(text_content) > 1000:
                        chunks = chunk_text(text_content)
                        for chunk_idx, chunk in enumerate(chunks):
                            if chunk.strip():
                                corpus.append(chunk)
                                
                                metadata = base_metadata.copy()
                                metadata.update({
                                    "chunk_index": chunk_idx,
                                    "total_chunks": len(chunks),
                                    "original_text": text_content[:200] + "..." if len(text_content) > 200 else text_content,
                                })
                                metadata_list.append(_sanitize_metadata(metadata))
                                c_text += 1
                    else:
                        corpus.append(text_content)
                        
                        metadata = base_metadata.copy()
                        if 'bbox' in block:
                            metadata['bbox'] = json.dumps(block['bbox'])
                        
                        metadata_list.append(_sanitize_metadata(metadata))
                        c_text += 1
                        
                #     text_content = clean_text(block.get("text", ""))
                # if not text_content or len(text_content.strip()) < 50:
                #     continue
                # if len(text_content) <= 1800:
                #     corpus.append(text_content)
                # else:
                #     corpus.append(text_content[:1800])   
                # metadata = base_metadata.copy()
                # if 'bbox' in block:
                #     metadata['bbox'] = json.dumps(block['bbox'])                                     
                # metadata_list.append(_sanitize_metadata(metadata))
                # c_text += 1  
    
    logger.info("✅ Processed semantic_blocks: %d text, %d tables, %d figures", c_text, c_table, c_image)
    return corpus, metadata_list, c_text, c_table, c_image


def _to_pylist_embeddings(embs):
    """Convert numpy/torch arrays into plain python lists for Pinecone."""
    out = []
    if embs is None:
        return []

    for e in embs:
        try:
            import numpy as _np
            if isinstance(e, _np.ndarray):
                out.append(e.astype(float).tolist())
                continue
        except Exception:
            pass
        try:
            import torch as _torch
            if isinstance(e, _torch.Tensor):
                out.append(e.detach().cpu().numpy().astype(float).tolist())
                continue
        except Exception:
            pass
        try:
            # if it's already list-like
            out.append([float(x) for x in e])
        except Exception:
            # last resort: pad with empty list to keep indexing consistent
            out.append([])
    return out


def build_chunk_dict(pages_data: list, client_id: str, domain_name: str, file_id: str, doc_hash: str) -> list:
    """
    Build chunk_dict structure for Pinecone ingestion.
    Returns list of chunk dictionaries with structure:
    {page, chunk_index, total_chunks_in_page, chunk, images, real_table_text, real_image, metadata}
    """
    chunk_dicts = []
    
    for page in pages_data:
        page_idx = page.get('page_index', 0)
        semantic_blocks = page.get('semantic_blocks', [])
        images = page.get('images', [])
        
        # Create chunks from semantic blocks
        chunks_in_page = []
        for block_idx, block in enumerate(semantic_blocks):
            if isinstance(block, dict):
                block_type = block.get('type', 'text')
                text_content = block.get('text', '')
                
                # Use semantic chunking if text is long
                if len(text_content) > 500:
                    text_chunks = semantic_chunk_text(text_content)
                else:
                    text_chunks = [text_content] if text_content else []
                
                chunks_in_page.extend(text_chunks)
        
        # Build chunk dictionaries
        total_chunks = len(chunks_in_page)
        for chunk_idx, chunk_text in enumerate(chunks_in_page):
            chunk_dict = {
                "page": page_idx,
                "chunk_index": chunk_idx,
                "total_chunks_in_page": total_chunks,
                "chunk": clean_text(chunk_text),
                "images": images,
                "real_table_text": page.get('table_text', []),
                "real_image": page.get('real_image', []),
                "metadata": {
                    "client_id": client_id,
                    "domain_name": domain_name,
                    "file_id": file_id,
                    "doc_hash": doc_hash,
                    "page_index": page_idx,
                    "chunk_index": chunk_idx,
                    "type": "text_chunk",
                }
            }
            chunk_dicts.append(chunk_dict)
    
    return chunk_dicts


def display_chunk_dict(chunk_dicts: list) -> None:
    """Display chunk_dict structure for debugging."""
    print("\n" + "="*80)
    print("📊 CHUNK DICTIONARY STRUCTURE")
    print("="*80)
    
    pages_data = {}
    for cd in chunk_dicts:
        page = cd.get('page', 0)
        if page not in pages_data:
            pages_data[page] = []
        pages_data[page].append(cd)
    
    for page_idx in sorted(pages_data.keys()):
        chunks = pages_data[page_idx]
        print(f"\n📄 Page {page_idx}: {len(chunks)} chunks")
        for chunk in chunks[:2]:  # Show first 2 chunks per page
            print(f"  • Chunk {chunk['chunk_index']}/{chunk['total_chunks_in_page']}")
            print(f"    Text: {chunk['chunk'][:100]}...")
            print(f"    Images: {len(chunk['images'])} | Tables: {len(chunk['real_table_text'])} | Real Images: {len(chunk['real_image'])}")


async def upsert_to_pinecone(chunk_dicts: list, embeddings: list, domain_name: str, batch_size: int = 100) -> dict:
    """
    Upsert chunk_dicts with embeddings to Pinecone.
    Process in batches for scalability.
    """
    index = _get_pinecone_index()
    namespace = _namespace_from_domain(domain_name)
    
    upserted_count = 0
    failed_count = 0
    
    print("\n" + "="*80)
    print("🔄 UPSERTING TO PINECONE")
    print("="*80)
    print(f"Index: {PINECONE_INDEX_NAME}")
    print(f"Namespace: {namespace}")
    print(f"Total vectors: {len(chunk_dicts)}")
    print(f"Batch size: {batch_size}\n")
    
    # Process in batches
    for batch_start in range(0, len(chunk_dicts), batch_size):
        batch_end = min(batch_start + batch_size, len(chunk_dicts))
        batch_chunks = chunk_dicts[batch_start:batch_end]
        batch_embeddings = embeddings[batch_start:batch_end]
        
        # Prepare vectors for upsert
        vectors_to_upsert = []
        for i, chunk_dict in enumerate(batch_chunks):
            vector_id = f"{chunk_dict['metadata']['doc_hash']}:{chunk_dict['metadata']['file_id']}:{batch_start + i}"
            
            vector_data = {
                "id": vector_id,
                "values": batch_embeddings[i],
                "metadata": {
                    **chunk_dict["metadata"],
                    "chunk_text": chunk_dict["chunk"],
                    "page": chunk_dict["page"],
                    "chunk_index": chunk_dict["chunk_index"],
                }
            }
            vectors_to_upsert.append(vector_data)
        
        try:
            index.upsert(vectors=vectors_to_upsert, namespace=namespace)
            upserted_count += len(vectors_to_upsert)
            print(f"✅ Batch {batch_start//batch_size + 1}: Upserted {len(vectors_to_upsert)} vectors")
        except Exception as e:
            logger.exception(f"Upsert batch error: {e}")
            failed_count += len(vectors_to_upsert)
            print(f"❌ Batch {batch_start//batch_size + 1}: Failed - {e}")
    
    print(f"\n✅ Upsert complete: {upserted_count} successful, {failed_count} failed")
    print("="*80 + "\n")
    
    return {"upserted": upserted_count, "failed": failed_count}


async def ingest_extracted_pdf_output(client_id: str, domain_name: str, file_id: str, doc_hash: str, res: dict) -> dict:
    """
    Ingest structured PDF extraction output into Pinecone.
    5-step flow: display → chunk → embed → prepare → upsert
    """
    logger.info("🚀 Starting Pinecone ingestion: file_id=%s doc_hash=%s", file_id, doc_hash)
    
    # ========== STEP 1: DISPLAY CONTENT ==========
    print("\n" + "="*80)
    print("📊 STEP 1: DISPLAYING EXTRACTION CONTENT")
    print("="*80)
    print(f"File ID: {file_id}")
    print(f"Doc Hash: {doc_hash}")
    print(f"Client ID: {client_id}")
    print(f"Domain: {domain_name}")
    print(f"\nAvailable data in response:")
    print(f"  Keys: {list(res.keys())}")
    
    pages_data = res.get('pages', [])
    final_dict = res.get('final_dict', {})
    semantic_blocks_flat = res.get('semantic_blocks_flat', {})
    
    print(f"\n📄 Pages: {len(pages_data)} page(s)")
    print(f"📦 Final Dict keys: {list(final_dict.keys())}")
    print(f"📋 Semantic Blocks Flat: {list(semantic_blocks_flat.keys())}")
    
    if pages_data and isinstance(pages_data, list):
        for i, page in enumerate(pages_data[:2]):  # Show first 2 pages
            page_idx = page.get('page_index', i)
            semantic_blocks = page.get('semantic_blocks', [])
            print(f"\n  Page {page_idx}:")
            print(f"    • Semantic blocks: {len(semantic_blocks)}")
            if semantic_blocks:
                for block in semantic_blocks[:2]:
                    block_type = block.get('type', 'unknown')
                    text_preview = block.get('text', '')[:50] if block.get('text') else '[no text]'
                    print(f"      - {block_type}: {text_preview}...")
    
    print("="*80 + "\n")
    
    # ========== STEP 2: CREATE SEMANTIC CHUNKS ==========
    print("="*80)
    print("🔪 STEP 2: CREATING SEMANTIC CHUNKS")
    print("="*80)
    
    chunk_dicts = []
    
    if pages_data and isinstance(pages_data, list) and len(pages_data) > 0:
        logger.info("Processing %d pages for chunking", len(pages_data))
        
        for page in pages_data:
            page_idx = page.get('page_index', 0)
            semantic_blocks = page.get('semantic_blocks', [])
            images = page.get('images', [])
            real_table_text = page.get('table_text', []) or page.get('real_table_text', [])
            real_image = page.get('real_image', [])
            
            print(f"\n📄 Processing Page {page_idx}:")
            
            # Collect all text from semantic blocks
            page_text = ""
            for block in semantic_blocks:
                if isinstance(block, dict):
                    text = block.get('text', '')
                    if text:
                        page_text += text + " "
            
            page_text = page_text.strip()
            
            if not page_text:
                print(f"   ⚠️  No text content on page {page_idx}")
                continue
            
            print(f"   Total text length: {len(page_text)} characters")
            
            # ========== STEP 2a: SEMANTIC CHUNKING ==========
            # Create semantic chunks if text is too long
            if len(page_text) > 1000:
                print(f"   Text is long ({len(page_text)} chars) - applying semantic chunking...")
                text_chunks = semantic_chunk_text(page_text)
                print(f"   ✅ Generated {len(text_chunks)} semantic chunks")
            else:
                text_chunks = [page_text]
                print(f"   Text is short - keeping as single chunk")
            
            # ========== STEP 3: BUILD CHUNK_DICT ==========
            print(f"   Building chunk dictionaries...")
            total_chunks_in_page = len(text_chunks)
            
            for chunk_idx, chunk_text in enumerate(text_chunks):
                clean_chunk = clean_text(chunk_text)
                
                if not clean_chunk or len(clean_chunk.strip()) < 10:
                    continue
                
                chunk_dict = {
                    "page": page_idx,
                    "chunk_index": chunk_idx,
                    "total_chunks_in_page": total_chunks_in_page,
                    "chunk": clean_chunk,
                    "images": images,
                    "real_table_text": real_table_text,
                    "real_image": real_image,
                    "metadata": {
                        "client_id": client_id,
                        "domain_name": domain_name,
                        "file_id": file_id,
                        "doc_hash": doc_hash,
                        "page_index": page_idx,
                        "chunk_index": chunk_idx,
                    }
                }
                chunk_dicts.append(chunk_dict)
            
            print(f"   ✅ Added {total_chunks_in_page} chunks for page {page_idx}")
    
    print(f"\n✅ STEP 2 Complete: {len(chunk_dicts)} total chunks created")
    print("="*80 + "\n")
    
    # ========== STEP 3: DISPLAY CHUNK STRUCTURE ==========
    print("="*80)
    print("📋 STEP 3: CHUNK DICTIONARY STRUCTURE")
    print("="*80)
    print(chunk_dicts)
    
    #display_chunk_dict(chunk_dicts)
    
    # ========== STEP 4: GENERATE EMBEDDINGS ==========
    # print("="*80)
    # print("🧠 STEP 4: GENERATING EMBEDDINGS")
    # print("="*80)
    
    # if not chunk_dicts:
    #     logger.warning("No chunks created for file_id=%s", file_id)
    #     print("\n⚠️  No chunks to embed")
    #     return {
    #         "client_id": client_id,
    #         "domain_name": domain_name,
    #         "file_id": file_id,
    #         "doc_hash": doc_hash,
    #         "chunks_total": 0,
    #         "skipped": True,
    #         "reason": "no chunks created",
    #     }
    
    # # Extract texts for embedding
    # texts_to_embed = [cd["chunk"] for cd in chunk_dicts]
    # print(f"Embedding {len(texts_to_embed)} text chunks...")
    # print(f"Model: BAAI/bge-base-en-v1.5 (768-dimensional vectors)")
    
    # try:
    #     # Generate embeddings using the embedder
    #     raw_embeddings = await asyncio.to_thread(get_embedder().encode, texts_to_embed)
    #     embeddings = _to_pylist_embeddings(raw_embeddings)
        
    #     print(f"✅ Generated {len(embeddings)} embeddings")
    #     if embeddings and len(embeddings) > 0:
    #         print(f"   Sample embedding [0]: {embeddings[0][:5]}... (showing first 5 of 768 dimensions)")
    #         print(f"   Embedding dimension: {len(embeddings[0])}")
    # except Exception as e:
    #     logger.exception("Failed to generate embeddings: %s", e)
    #     print(f"❌ Embedding generation failed: {e}")
    #     embeddings = []
    
    # if not embeddings or len(embeddings) != len(chunk_dicts):
    #     logger.error("Embedding count mismatch: expected %d, got %d", len(chunk_dicts), len(embeddings))
    #     return {
    #         "client_id": client_id,
    #         "domain_name": domain_name,
    #         "file_id": file_id,
    #         "doc_hash": doc_hash,
    #         "chunks_total": len(chunk_dicts),
    #         "skipped": True,
    #         "reason": "embedding generation failed",
    #     }
    
    # print("="*80 + "\n")
    
    # # ========== STEP 5: UPSERT TO PINECONE ==========
    # print("="*80)
    # print("⬆️  STEP 5: UPSERTING TO PINECONE")
    # print("="*80)
    
    # # Check if already exists
    # if _exists_by_doc_hash(doc_hash, domain_name):
    #     logger.info("Document already ingested: file_id=%s doc_hash=%s", file_id, doc_hash)
    #     print(f"⚠️  Document already exists in Pinecone (doc_hash={doc_hash})")
    #     return {
    #         "client_id": client_id,
    #         "domain_name": domain_name,
    #         "file_id": file_id,
    #         "doc_hash": doc_hash,
    #         "chunks_total": 0,
    #         "skipped": True,
    #         "reason": "already ingested",
    #     }
    
    # try:
    #     upsert_result = await upsert_to_pinecone(chunk_dicts, embeddings, domain_name)
        
    #     print(f"\n✅ INGESTION COMPLETE")
    #     print(f"   Upserted: {upsert_result['upserted']} vectors")
    #     print(f"   Failed: {upsert_result['failed']} vectors")
    #     print("="*80 + "\n")
        
    #     logger.info("Successfully ingested file_id=%s with %d chunks", file_id, len(chunk_dicts))
        
    #     return {
    #         "client_id": client_id,
    #         "domain_name": domain_name,
    #         "file_id": file_id,
    #         "doc_hash": doc_hash,
    #         "chunks_total": len(chunk_dicts),
    #         "chunks_by_type": {"text": len(chunk_dicts), "table": 0, "image": 0},
    #         "skipped": False,
    #         "embeddings_generated": len(embeddings),
    #         "upserted": upsert_result['upserted'],
    #     }
    
    # except Exception as e:
    #     logger.exception("Upsert to Pinecone failed: %s", e)
    #     print(f"\n❌ Upsert failed: {e}")
    #     print("="*80 + "\n")
    #     raise


async def search_pinecone(query: str, domain_name: str, client_id: str, k: int = 5) -> dict:
    """
    Search vectors in Pinecone with client_id filtering.
    
    Args:
        query: Search query text
        domain_name: Domain to search in
        client_id: Client ID filter
        k: Number of results to return
        
    Returns:
        Dictionary with search results
    """
    try:
        # Generate query embedding
        query_embedding = get_embedder().encode([query])
        query_vec = _to_pylist_embeddings(query_embedding)[0]
        
        # Search with filter
        index = _get_pinecone_index()
        namespace = _namespace_from_domain(domain_name)
        
        results = index.query(
            vector=query_vec,
            top_k=k,
            namespace=namespace,
            filter={"client_id": {"$eq": client_id}},
            include_metadata=True
        )
        
        return {
            "query": query,
            "domain_name": domain_name,
            "client_id": client_id,
            "results": results.get("matches", [])
        }
    
    except Exception as e:
        logger.exception("Search failed: %s", e)
        return {"error": str(e)}
    # Analyze available data sources
    semantic_blocks_flat = res.get('semantic_blocks_flat', {})
    clean_data = semantic_blocks_flat.get('clean_data', [])
    final_dict = res.get('final_dict', {})
    pages_data = res.get('pages', [])
    
    # Determine which data source to use (prioritized approach - use ONLY ONE source)
    # PRIORITY: pages (semantic_blocks) > clean_data > final_dict
    # Rationale: semantic_blocks provide the richest structure for hybrid multi-modal RAG
    use_pages = isinstance(pages_data, list) and len(pages_data) > 0 and any(
        page.get('semantic_blocks') for page in pages_data if isinstance(page, dict)
    )
    use_clean_data = not use_pages and isinstance(clean_data, list) and len(clean_data) > 0
    use_final_dict = not use_pages and not use_clean_data and isinstance(final_dict, dict) and any(
        final_dict.get(k) for k in ['text', 'table', 'images', 'real_table_text', 'real_image','AI-generated']
    )
    
    logger.info("Data source selection for file_id=%s: pages=%s (%d pages), clean_data=%s (len=%d), final_dict=%s", 
                file_id, use_pages, len(pages_data) if use_pages else 0,
                use_clean_data, len(clean_data) if use_clean_data else 0, use_final_dict)
    
    print("\n" + "="*80)
    print("📊 CHROMADB STORAGE DEBUGGER - Data Source Analysis")
    print("="*80)
    print(f"File ID: {file_id}")
    print(f"Doc Hash: {doc_hash}")
    print(f"Client ID: {client_id}")
    print(f"Domain: {domain_name}")
    print(f"\nAvailable Data Sources (Priority Order):")
    print(f"  1️⃣  pages (semantic_blocks): {use_pages} (pages: {len(pages_data) if use_pages else 0}) [HYBRID MULTI-MODAL RAG]")
    print(f"  2️⃣  clean_data: {use_clean_data} (items: {len(clean_data) if use_clean_data else 0})")
    print(f"  3️⃣  final_dict: {use_final_dict}")
    print("="*80 + "\n")
    
    # PRIMARY APPROACH: Use pages > semantic_blocks (HYBRID MULTI-MODAL RAG)
    # This is the PREFERRED source as it preserves:
    # - Document structure (titles, subtitles, paragraphs, tables, figures)
    # - Spatial context (bbox coordinates)
    # - Table structure (rows, kv pairs)
    # - Image links and related text
    # - Hierarchical context (sections)
    
    if not use_pages:
        logger.info("Using PRIMARY source: pages > semantic_blocks for file_id=%s (HYBRID MULTI-MODAL RAG)", file_id)
        
        corpus, metas, c_text, c_table, c_image = _process_semantic_blocks(
            pages_data, client_id, domain_name, file_id, doc_hash
        )

            # ---------- ADD 100% OCR RAW ON TOP OF semantic_blocks ----------
        ocr_raw = final_dict.get("ocr_raw", [])
        if ocr_raw:
            logger.info("Appending %d OCR_RAW pages (100%% coverage) on top of semantic_blocks", len(ocr_raw))
            for idx, page_data in enumerate(ocr_raw):
                page_text = page_data.get("full_text", "")
                if page_text:
                    corpus.append(page_text)
                    meta = {
                        "type": "ocr_raw" if page_data.get("used_ocr", False) else "native_raw",
                        "page": page_data.get("page", 0),
                        "idx": len(corpus) - 1,
                        "client_id": client_id,
                        "domain_name": domain_name,
                        "file_id": file_id,
                        "doc_hash": doc_hash,
                        "char_count": page_data.get("char_count", 0),
                        "line_count": page_data.get("line_count", 0),
                        "source": "ocr_raw_100pct",
                    }
                    metas.append(_sanitize_metadata(meta))
                    c_text += 1

        
        print("\n📦 PRIMARY SOURCE: semantic_blocks Processing Complete")
        print(f"Pages processed: {len(pages_data)}")
        print(f"Text blocks: {c_text}")
        print(f"Table blocks: {c_table}")
        print(f"Figure blocks: {c_image}")
        print(f"Total corpus items: {len(corpus)}")
        if corpus:
            print(f"\nSample corpus items (first 3):")
            for i, item in enumerate(corpus[:3]):
                meta = metas[i] if i < len(metas) else {}
                print(f"  [{i}] Type: {meta.get('type', 'unknown')} | Page: {meta.get('page_index', 'N/A')} | Importance: {meta.get('importance_score', 0)}")
                print(f"      Preview: {item[:100]}...")
                print(f"      Hierarchy: {meta.get('parent_title', 'N/A')} > {meta.get('section_title', 'N/A')}")
        print()
    
    # SECONDARY APPROACH: Use semantic_blocks_flat clean_data (pre-processed, optimized chunks)
    # This is a fallback when pages structure is not available
    elif use_clean_data:
        logger.info("Using SECONDARY source: clean_data with %d pre-chunked items for file_id=%s", 
                   len(clean_data), file_id)
        
        for idx, clean_chunk in enumerate(clean_data):
            if isinstance(clean_chunk, str) and clean_chunk.strip():
                original_length = len(clean_chunk)
                cleaned_chunk = clean_text(clean_chunk)
                cleaned_length = len(cleaned_chunk)
                
                # Only add chunks with meaningful content (longer than 10 characters)
                if cleaned_chunk and len(cleaned_chunk.strip()) > 10:
                    corpus.append(cleaned_chunk)
                    meta = {
                        "type": "text",
                        "idx": idx,
                        "client_id": client_id,
                        "domain_name": domain_name,
                        "file_id": file_id,
                        "doc_hash": doc_hash,
                        "source": "processed_chunks",
                        "original_length": original_length,
                        "cleaned_length": cleaned_length,
                    }
                    metas.append(_sanitize_metadata(meta))
                    c_text += 1
        
        logger.info("Processed %d chunks from clean_data: %d text items", len(clean_data), c_text)
        
        print("\n📦 SECONDARY SOURCE: clean_data Processing Complete")
        print(f"Total chunks processed: {len(clean_data)}")
        print(f"Text items added to corpus: {c_text}")
        if corpus:
            print(f"\nSample corpus items (first 3):")
            for i, item in enumerate(corpus[:3]):
                print(f"  [{i}] Length: {len(item)} chars")
                print(f"      Preview: {item[:100]}...")
                print(f"      Metadata: {metas[i]}")
        print()
    
    # TERTIARY APPROACH: Process final_dict for categorized content (ONLY if pages and clean_data unavailable)
    # This contains separate arrays for different content types
    elif use_final_dict:
        logger.info("Using TERTIARY source: final_dict for file_id=%s", file_id)
        
        # Process text items
        text_items = final_dict.get('text', [])
        if text_items:
            logger.info("Processing %d text items from final_dict", len(text_items))
        
        for idx, text_item in enumerate(text_items):
            if text_item and isinstance(text_item, str) and text_item.strip():
                cleaned_text = clean_text(text_item)
                
                # Split into smaller chunks if the text is very long
                if len(cleaned_text) > 1000:
                    text_chunks = chunk_text(cleaned_text)
                    for chunk_idx, chunk in enumerate(text_chunks):
                        if chunk.strip() and len(chunk.strip()) > 10:
                            corpus.append(chunk.strip())
                            meta = {
                                "type": "text",
                                "idx": len(corpus) - 1,
                                "client_id": client_id,
                                "domain_name": domain_name,
                                "file_id": file_id,
                                "doc_hash": doc_hash,
                                "source": "final_dict_text_chunked",
                                "content_index": idx,
                                "chunk_index": chunk_idx,
                            }
                            metas.append(_sanitize_metadata(meta))
                            c_text += 1
                elif len(cleaned_text.strip()) > 10:
                    corpus.append(cleaned_text)
                    meta = {
                        "type": "text",
                        "idx": len(corpus) - 1,
                        "client_id": client_id,
                        "domain_name": domain_name,
                        "file_id": file_id,
                        "doc_hash": doc_hash,
                        "source": "final_dict_text",
                        "content_index": idx,
                    }
                    metas.append(_sanitize_metadata(meta))
                    c_text += 1
        
        # Process table content from final_dict
        for idx, table_content in enumerate(final_dict.get('table', [])):
            if table_content and str(table_content).strip():
                corpus.append(str(table_content))
                meta = {
                    "type": "table",
                    "table_type": "spec",
                    "idx": len(corpus) - 1,
                    "client_id": client_id,
                    "domain_name": domain_name,
                    "file_id": file_id,
                    "doc_hash": doc_hash,
                    "source": "final_dict_table",
                    "content_index": idx,
                }
                metas.append(_sanitize_metadata(meta))
                c_table += 1
        
        # Process real table content from final_dict
        for idx, table_content in enumerate(final_dict.get('real_table_text', [])):
            if table_content and str(table_content).strip():
                corpus.append(str(table_content))
                meta = {
                    "type": "table",
                    "table_type": "real",
                    "idx": len(corpus) - 1,
                    "client_id": client_id,
                    "domain_name": domain_name,
                    "file_id": file_id,
                    "doc_hash": doc_hash,
                    "source": "final_dict_real_table",
                    "content_index": idx,
                }
                metas.append(_sanitize_metadata(meta))
                c_table += 1
        
        # Process images from final_dict
        for idx, img_content in enumerate(final_dict.get('images', [])):
            if img_content and str(img_content).strip():
                corpus.append(str(img_content))
                meta = {
                    "type": "image",
                    "idx": len(corpus) - 1,
                    "client_id": client_id,
                    "domain_name": domain_name,
                    "file_id": file_id,
                    "doc_hash": doc_hash,
                    "source": "final_dict_images",
                    "content_index": idx,
                }
                metas.append(_sanitize_metadata(meta))
                c_image += 1
        
        # Process real_image from final_dict
        for idx, img_content in enumerate(final_dict.get('real_image', [])):
            if img_content and str(img_content).strip():
                corpus.append(str(img_content))
                meta = {
                    "type": "image",
                    "idx": len(corpus) - 1,
                    "client_id": client_id,
                    "domain_name": domain_name,
                    "file_id": file_id,
                    "doc_hash": doc_hash,
                    "source": "final_dict_real_image",
                    "content_index": idx,
                }
                metas.append(_sanitize_metadata(meta))
                c_image += 1
        # ========== ⭐ NEW: Process 100% OCR_RAW ==========
        ocr_raw = final_dict.get("ocr_raw", [])
        if ocr_raw:
            logger.info("Processing %d OCR_RAW pages (100%% coverage)", len(ocr_raw))
            for idx, page_data in enumerate(ocr_raw):
                page_text = page_data.get("full_text", "")
                if page_text:
                    corpus.append(page_text)
                    meta = {
                        "type": "ocr_raw" if page_data.get("used_ocr", False) else "native_raw",
                        "page": page_data.get("page", 0),
                        "idx": idx,
                        "client_id": client_id,
                        "domain_name": domain_name,
                        "file_id": file_id,
                        "doc_hash": doc_hash,
                        "char_count": page_data.get("char_count", 0),
                        "line_count": page_data.get("line_count", 0),
                        "source": "ocr_raw_100pct"
                    }
                    metas.append(_sanitize_metadata(meta))
                    c_text += 1
            
            logger.info("Added %d OCR_RAW pages to corpus", len(ocr_raw))

        logger.info("Processed final_dict: %d text, %d table, %d image items", c_text, c_table, c_image)
        
        print("\n📦 TERTIARY SOURCE: final_dict Processing Complete")
        print(f"Text items: {c_text}")
        print(f"Table items: {c_table}")
        print(f"Image items: {c_image}")
        print(f"Total corpus items: {len(corpus)}")
        if corpus:
            print(f"\nSample corpus items (first 3):")
            for i, item in enumerate(corpus[:3]):
                meta = metas[i] if i < len(metas) else {}
                print(f"  [{i}] Type: {meta.get('type', 'unknown')} | Length: {len(item)} chars")
                print(f"      Preview: {item[:100]}...")
                print(f"      Source: {meta.get('source', 'unknown')}")
        print()
    
    # ========== ⭐ ALWAYS Process AI-generated content from final_dict (regardless of primary source) ==========
    # This ensures AI-generated content is ALWAYS included in embeddings
    ai_generated = final_dict.get("AI-generated", [])
    
    if ai_generated:
        print("\n" + "="*80)
        print("🤖 AI-GENERATED CONTENT PROCESSING (from final_dict)")
        print("="*80)
        
        # Handle case where AI-generated is a single string (not a list)
        if isinstance(ai_generated, str):
            logger.info("AI-generated content is a single string of length %d", len(ai_generated))
            print(f"Type: STRING (single large text)")
            print(f"Length: {len(ai_generated)} characters")
            print(f"Preview: {ai_generated[:200]}...")
            
            # Chunk the large string into smaller pieces
            ai_chunks = semantic_chunk_text(ai_generated)
            
            print(f"\n✂️  Chunking large string into smaller pieces...")
            print(f"Generated {len(ai_chunks)} chunks from the string")
            
            ai_chunks_added = 0
            for chunk_idx, chunk in enumerate(ai_chunks):
                if chunk.strip() and len(chunk.strip()) > 10:
                    corpus.append(chunk.strip())
                    meta = {
                        "type": "ai_generated",
                        "idx": len(corpus) - 1,
                        "client_id": client_id,
                        "domain_name": domain_name,
                        "file_id": file_id,
                        "doc_hash": doc_hash,
                        "source": "final_dict_ai_generated_chunked",
                        "content_index": 0,  # Single source
                        "chunk_index": chunk_idx,
                    }
                    metas.append(_sanitize_metadata(meta))
                    c_text += 1
                    ai_chunks_added += 1
            
            logger.info("Added %d AI-generated chunks to corpus", ai_chunks_added)
            print(f"\n✅ Successfully added {ai_chunks_added} chunks to corpus")
            print(f"Sample chunk preview: {ai_chunks[0][:150]}..." if ai_chunks else "No chunks")
            print("="*80 + "\n")
        
        # Handle case where AI-generated is a list of strings
        elif isinstance(ai_generated, list):
            logger.info("Processing %d AI-generated items from final_dict", len(ai_generated))
            print(f"Type: LIST")
            print(f"Total items: {len(ai_generated)}")
            print(f"Primary data source: {data_source_used if 'data_source_used' in locals() else 'determining...'}")
            
            ai_chunks_added = 0
            skipped_count = 0
            for idx, ai_content in enumerate(ai_generated):
                if ai_content and isinstance(ai_content, str) and ai_content.strip():
                    content_len = len(ai_content.strip())
                    
                    # Split into smaller chunks if the text is very long
                    if len(ai_content) > 1000:
                        ai_chunks = chunk_text(ai_content)
                        for chunk_idx, chunk in enumerate(ai_chunks):
                            if chunk.strip() and len(chunk.strip()) > 10:
                                corpus.append(chunk.strip())
                                meta = {
                                    "type": "ai_generated",
                                    "idx": len(corpus) - 1,
                                    "client_id": client_id,
                                    "domain_name": domain_name,
                                    "file_id": file_id,
                                    "doc_hash": doc_hash,
                                    "source": "final_dict_ai_generated_chunked",
                                    "content_index": idx,
                                    "chunk_index": chunk_idx,
                                }
                                metas.append(_sanitize_metadata(meta))
                                c_text += 1
                                ai_chunks_added += 1
                    elif len(ai_content.strip()) > 10:
                        corpus.append(ai_content.strip())
                        meta = {
                            "type": "ai_generated",
                            "idx": len(corpus) - 1,
                            "client_id": client_id,
                            "domain_name": domain_name,
                            "file_id": file_id,
                            "doc_hash": doc_hash,
                            "source": "final_dict_ai_generated",
                            "content_index": idx,
                        }
                        metas.append(_sanitize_metadata(meta))
                        c_text += 1
                        ai_chunks_added += 1
                    else:
                        skipped_count += 1
                else:
                    skipped_count += 1
            
            logger.info("Added %d AI-generated chunks to corpus", ai_chunks_added)
            print(f"\n📊 AI-Generated Processing Summary:")
            print(f"  ✅ Added: {ai_chunks_added} chunks")
            print(f"  ❌ Skipped: {skipped_count} items")
            print(f"  📋 Total processed: {len(ai_generated)}")
            print("="*80 + "\n")
        else:
            logger.warning("AI-generated content is unexpected type: %s", type(ai_generated))
            print(f"⚠️  Unexpected type: {type(ai_generated)}")
            print("="*80 + "\n")
    
    # Summary of data ingestion
    data_source_used = "semantic_blocks" if use_pages else ("clean_data" if use_clean_data else ("final_dict" if use_final_dict else "none"))
    logger.info("Prepared %d corpus items (text=%d table=%d image=%d) from source='%s' for file_id=%s", 
                len(corpus), c_text, c_table, c_image, data_source_used, file_id)
    
    # Count items by source for detailed reporting
    source_counts = {}
    for meta in metas:
        source = meta.get('source', 'unknown')
        source_counts[source] = source_counts.get(source, 0) + 1
    
    print("\n" + "="*80)
    print("📊 CORPUS SUMMARY BEFORE EMBEDDING")
    print("="*80)
    print(f"Data Source Used: {data_source_used.upper()}")
    print(f"Total Corpus Items: {len(corpus)}")
    print(f"Total Metadata Items: {len(metas)}")
    print(f"\nBreakdown by Type:")
    print(f"  📝 Text: {c_text}")
    print(f"  📊 Tables: {c_table}")
    print(f"  🖼️  Images: {c_image}")
    print(f"\nBreakdown by Source:")
    for source, count in sorted(source_counts.items()):
        emoji = "🤖" if "ai_generated" in source else ("🔍" if "ocr_raw" in source else "📄")
        print(f"  {emoji} {source}: {count}")
    print("="*80 + "\n")

    if not corpus:
        logger.warning("No corpus items found for file_id=%s - nothing to ingest", file_id)
        return {
            "client_id": client_id,
            "domain_name": domain_name,
            "file_id": file_id,
            "doc_hash": doc_hash,
            "chunks_total": 0,
            "chunks_by_type": {"text": 0, "table": 0, "image": 0},
            "skipped": True,
            "reason": "no content to ingest",
        }

    # Generate embeddings for all corpus items
    embeddings = res.get("embeddings", [])
    if not embeddings or len(embeddings) != len(corpus):
        try:
            logger.info("Generating embeddings for %d corpus items (file_id=%s)...", len(corpus), file_id)
            print("\n" + "="*80)
            print("🔄 EMBEDDING GENERATION")
            print("="*80)
            print(f"Input: {len(corpus)} text chunks")
            print(f"Model: BAAI/bge-base-en-v1.5 (768-dimensional vectors)")
            
            # Show what content types are being embedded
            print(f"\nContent being embedded:")
            content_type_counts = {}
            for meta in metas:
                ctype = meta.get('type', 'unknown')
                content_type_counts[ctype] = content_type_counts.get(ctype, 0) + 1
            
            for ctype, count in sorted(content_type_counts.items()):
                emoji = "🤖" if ctype == "ai_generated" else ("🔍" if "ocr" in ctype else ("📊" if ctype == "table" else ("🖼️" if ctype == "image" else "📝")))
                print(f"  {emoji} {ctype}: {count} chunks")
            
            # Show sample of AI-generated content if present
            ai_gen_indices = [i for i, m in enumerate(metas) if m.get('type') == 'ai_generated']
            if ai_gen_indices:
                print(f"\n🤖 AI-Generated Content Sample (will be embedded):")
                for idx in ai_gen_indices[:2]:  # Show first 2 AI-generated chunks
                    print(f"  Chunk {idx}: {corpus[idx][:100]}...")
            
            print(f"\nGenerating embeddings...")
            raw_embs = await asyncio.to_thread(get_embedder().encode, corpus)
            embeddings = _to_pylist_embeddings(raw_embs)
            
            logger.info("Generated %d embeddings successfully for file_id=%s", len(embeddings), file_id)
            print(f"\n✅ Generated: {len(embeddings)} embeddings")
            if embeddings:
                print(f"Sample embedding [0]: {embeddings[0][:5]}... (showing first 5 dimensions)")
                print(f"Embedding dimension: {len(embeddings[0])}")
            print("="*80 + "\n")
        except Exception as e:
            logger.exception("ingest_extracted_pdf_output: embedder.encode failed: %s", e)
            embeddings = []
            logger.warning("Proceeding without embeddings - ChromaDB will compute them later")

    # Create unique IDs for each chunk
    ids = [f"{doc_hash}:{file_id}:{i}" for i in range(len(corpus))]

    # Add to ChromaDB with proper error handling
    async with collection_lock(domain_name):
        coll = _get_collection(domain_name)
        
        # Check if already ingested
        if _exists_by_doc_hash(coll, doc_hash):
            logger.info("File already ingested: file_id=%s doc_hash=%s - skipping", file_id, doc_hash)
            return {
                "client_id": client_id,
                "domain_name": domain_name,
                "file_id": file_id,
                "doc_hash": doc_hash,
                "chunks_total": 0,
                "chunks_by_type": {"text": 0, "table": 0, "image": 0},
                "skipped": True,
                "reason": "already ingested",
            }

        logger.info(
            "ingest_extracted_pdf_output: adding to collection=%s file_id=%s doc_hash=%s chunks=%d (text=%d table=%d image=%d) embeds=%s",
            _coll_name(domain_name), file_id, doc_hash, len(corpus), c_text, c_table, c_image,
            ("present" if embeddings else "absent")
        )
        
        print("\n" + "="*80)
        print("💾 CHROMADB STORAGE STRUCTURE")
        print("="*80)
        print(f"Collection Name: {_coll_name(domain_name)}")
        print(f"Storage Path: {CHROMA_DB_DIR}")
        print(f"\nData to be stored:")
        print(f"  • Documents: {len(corpus)} items")
        print(f"  • Embeddings: {len(embeddings)} vectors ({'✅ provided' if embeddings else '❌ will be computed by ChromaDB'})")
        print(f"  • Metadata: {len(metas)} records")
        print(f"  • IDs: {len(ids)} unique identifiers")
        print(f"\nID Format: {ids[0] if ids else 'N/A'}")
        print(f"  Pattern: {doc_hash}:{file_id}:<index>")
        print("="*80 + "\n")

        try:
            # Add to ChromaDB with or without embeddings
            if embeddings and len(embeddings) == len(corpus):
                coll.add(documents=corpus, embeddings=embeddings, metadatas=metas, ids=ids)
                logger.info("Successfully added %d items with embeddings to ChromaDB for file_id=%s", len(corpus), file_id)
                print("✅ Stored WITH embeddings")
            else:
                # Add without embeddings - ChromaDB will compute them later if needed
                coll.add(documents=corpus, metadatas=metas, ids=ids)
                logger.info("Successfully added %d items without embeddings to ChromaDB for file_id=%s", len(corpus), file_id)
                print("✅ Stored WITHOUT embeddings (ChromaDB will compute)")

            # 🚨 🚨 🚨 REQUIRED: STABILIZE CHROMA INDEX 🚨 🚨 🚨
            import time, gc
            time.sleep(1.5)
            gc.collect()

            logger.info(
                "✅ Chroma index stabilized after ingestion (file_id=%s, doc_hash=%s, records=%d)",
                file_id, doc_hash, len(corpus)
            )    
            
            # Show sample of what was stored
            print("\n" + "="*80)
            print("✅ STORAGE COMPLETE - Sample Records in ChromaDB")
            print("="*80)
            
            # Show first 3 stored records
            for i in range(min(3, len(corpus))):
                print(f"\n📄 Record #{i+1}:")
                print(f"  ID: {ids[i]}")
                print(f"  Document (first 100 chars): {corpus[i][:100]}...")
                if embeddings and i < len(embeddings):
                    print(f"  Embedding: [{embeddings[i][:3]}...] (768-dim vector)")
                print(f"  Metadata:")
                for key, value in metas[i].items():
                    if isinstance(value, str) and len(value) > 50:
                        print(f"    - {key}: {value[:50]}...")
                    else:
                        print(f"    - {key}: {value}")
            
            print(f"\n📊 Collection Stats After Insertion:")
            print(f"  Total records in collection: {coll.count()}")
            print(f"  Records added this session: {len(corpus)}")
            print("="*80 + "\n")
        except Exception as e:
            logger.exception("ingest_extracted_pdf_output: coll.add failed for file_id=%s: %s", file_id, e)
            raise

    return {
        "client_id": client_id,
        "domain_name": domain_name,
        "file_id": file_id,
        "doc_hash": doc_hash,
        "chunks_total": len(corpus),
        "chunks_by_type": {"text": c_text, "table": c_table, "image": c_image},
        "skipped": False,
        "embeddings_generated": len(embeddings) if embeddings else 0,
    }

