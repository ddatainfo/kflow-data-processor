# main.py - PDF Extraction Pipeline (Without Vector DB)

import os
import sys
import json
import asyncio
import logging
from pathlib import Path

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Import PDF extraction function
from pdf_universal_extractor_layout import pdf_content_summary
from context_builder import beautify_context
from chunck_creator import ingest_extracted_pdf_output
from embedding_generator import add_embeddings_to_chunks
from ingest_embeddings_to_pinecone import PineconeEmbeddingIngester


def format_page_content_simple(page_data: dict, output_dir: str) -> dict:
    """
    Format page content into the simplified structure with formatted_content and images.
    
    Args:
        page_data: Page data from extraction
        output_dir: Output directory for context files
        
    Returns:
        Dictionary with page, formatted_content, and images
    """
    page_num = page_data.get("page_index", 0) + 1
    semantic_blocks = page_data.get("semantic_blocks", [])
    images = page_data.get("images", [])
    
    # Build formatted content from semantic blocks
    formatted_content_parts = []
    
    for block in semantic_blocks:
        block_type = block.get("type", "unknown")
        
        if block_type in {"title", "subtitle"}:
            formatted_content_parts.append(f"\n## {block.get('text', '')}\n")
        
        elif block_type == "paragraph":
            formatted_content_parts.append(f"{block.get('text', '')}\n")
        
        elif block_type == "list_item":
            formatted_content_parts.append(f"- {block.get('text', '')}\n")
        
        elif block_type == "figure":
            caption = block.get("caption", "Figure")
            formatted_content_parts.append(f"\n[FIGURE: {caption}]\n")
        
        elif block_type == "table_spec":
            rows = block.get("rows", [])
            formatted_content_parts.append(f"\n[SPECIFICATION TABLE - {len(rows)} rows]\n")
            for row in rows[:5]:  # Show first 5 rows
                formatted_content_parts.append(f"  {row}\n")
            if len(rows) > 5:
                formatted_content_parts.append(f"  ... and {len(rows) - 5} more rows\n")
        
        elif block_type == "table_real":
            table_data = block.get("data", [])
            if isinstance(table_data, list):
                formatted_content_parts.append(f"\n[TABLE - {len(table_data)} rows]\n")
                for row in table_data[:5]:  # Show first 5 rows
                    formatted_content_parts.append(f"  {row}\n")
                if len(table_data) > 5:
                    formatted_content_parts.append(f"  ... and {len(table_data) - 5} more rows\n")
    
    formatted_content = "".join(formatted_content_parts)
    
    # Extract image paths
    image_paths = []
    if images:
        if isinstance(images, list):
            image_paths = images
        elif isinstance(images, str):
            image_paths = [images]
    
    return {
        "page": str(page_num),
        "formated_content": formatted_content,
        "images": image_paths
    }


async def extract_and_display_pdf(pdf_path: str, output_dir: str = None):
    """
    Extract PDF content and display results.
    This is the main extraction logic without vector DB operations.
    
    Args:
        pdf_path: Path to PDF file
        output_dir: Output directory for results (default: creates one in current dir)
        
    Returns:
        Dictionary with extraction results
    """
    logger.info(f"🔍 Starting PDF extraction: {pdf_path}")
    
    # Validate input
    if not os.path.isfile(pdf_path):
        logger.error(f"❌ PDF not found: {pdf_path}")
        return {"status": "error", "message": f"PDF not found: {pdf_path}"}
    
    # Set default output directory
    if output_dir is None:
        output_dir = os.path.join(
            os.path.dirname(pdf_path) or ".",
            f"{Path(pdf_path).stem}_extraction_output"
        )
    
    logger.info(f"📁 Output directory: {output_dir}")
    os.makedirs(output_dir, exist_ok=True)
    
    try:
        # ===== STEP 1: PDF EXTRACTION (Main Logic) =====
        logger.info("⏳ Extracting PDF content...")
        extraction_result = pdf_content_summary(
            pdf_path=pdf_path,
            client_id="default_client",
            domain_name="default_domain",
            file_id=Path(pdf_path).stem,
            doc_hash=None,
            do_ocr=False,
            output_dir=output_dir
        )
        
        print(f"Extraction Result Keys: {list(extraction_result.keys())}")
        #print(f"Extraction data:",extraction_result)
        logger.info("✅ PDF extraction completed")
        
        # Ingest into Pinecone using async function
        chunk_dicts = await ingest_extracted_pdf_output(
                client_id="client_001",
                domain_name="test_domain.com",
                file_id="file_12345",
                doc_hash="abc123def456ghi789jkl",
                final_dict=extraction_result
        )

        embedding_chuncks = add_embeddings_to_chunks(chunk_dicts)

        output_dir = "embedding_output"
        os.makedirs(output_dir, exist_ok=True)
        output_file = os.path.join(output_dir, "embedding_dict.json")
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(embedding_chuncks, f, indent=2, ensure_ascii=False)
        print(f"✅ Chunks saved to {output_file}")
        
        # Ingest to Pinecone
        pinecone_api_key = os.getenv("PINECONE_API_KEY")
        namespace = "ddatatech"
        if pinecone_api_key:
            try:
                logger.info("📤 Ingesting embeddings to Pinecone...")
                ingester = PineconeEmbeddingIngester(pinecone_api_key, index_name="documents")
                result = ingester.ingest_batch(embedding_chuncks, namespace=namespace)
                logger.info(f"✅ Pinecone ingestion completed: {result}")
                print(f"Ingestion Result: {result}")
            except Exception as e:
                logger.error(f"❌ Pinecone ingestion failed: {e}")
                result = {"status": "error", "message": str(e)}
        else:
            logger.warning("⚠️  PINECONE_API_KEY not set, skipping ingestion")
            result = {"status": "skipped", "message": "PINECONE_API_KEY not configured"}
        return {
            "status": "success",
            "pdf_path": pdf_path,
            "output_dir": output_dir,
            "simplified_extraction": extraction_result.get("text", ""),
            "final_dict": extraction_result,
            "summary": extraction_result.get("text", ""),
            "formatted_context": extraction_result.get("text", "")
        }
        
    except Exception as e:
        logger.exception(f"❌ Error during extraction: {e}")
        return {
            "status": "error",
            "message": str(e),
            "pdf_path": pdf_path
        }


if __name__ == "__main__":
    # Usage examples:
    # python main.py /path/to/document.pdf [output_dir]
    
    if len(sys.argv) < 2:
        print("Usage: python main.py <pdf_path> [output_dir]")
        print("\nExample:")
        print("  python main.py document.pdf ./extraction_output")
        sys.exit(1)
    
    pdf_path = sys.argv[1]
    output_dir = sys.argv[2] if len(sys.argv) > 2 else None
    
    # Run async function using asyncio
    result = asyncio.run(extract_and_display_pdf(pdf_path, output_dir))
    
    if result["status"] != "success":
        print(f"\n❌ Extraction failed: {result.get('message')}")
        sys.exit(1)
