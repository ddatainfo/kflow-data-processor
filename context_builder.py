# context_builder.py
from typing import Dict, List

def beautify_context(final_dict: Dict) -> str:
    """
    Takes the raw final_dict from the PDF extractor
    and returns a clean, well-structured prompt ready for an LLM (Mistral, etc.)
    """
    def join_clean(items: List[str]) -> str:
        cleaned = [item.strip() for item in items if item.strip()]
        return "\n\n".join(cleaned) if cleaned else "None"

    text = join_clean(final_dict.get("text", []))
    spec_tables = join_clean(final_dict.get("table", []))
    figures = join_clean(final_dict.get("images", []))
    grid_tables = join_clean(final_dict.get("real_table_text", []))
    raw_images = join_clean(final_dict.get("real_image", []))

    prompt = f"""EXTRACTED PDF CONTENT – Ready for RAG Structuring

--------------------- TEXT BLOCKS ---------------------
{text}

--------------------- SPECIFICATION TABLES (Key-Value Style) ---------------------
{spec_tables}

--------------------- IMAGES & FIGURES ---------------------
{figures}

--------------------- GRID-BASED TABLES (OCR Detected) ---------------------
{grid_tables}

--------------------- RAW IMAGE PATHS (for reference) ---------------------
{raw_images}

"""

    return prompt.strip()