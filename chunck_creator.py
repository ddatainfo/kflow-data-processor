from typing import Optional, List, Dict, Any
from langchain.text_splitter import RecursiveCharacterTextSplitter
import re
import json
import os
import sys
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

async def ingest_extracted_pdf_output(client_id: str, domain_name: str, file_id: str, doc_hash: str, final_dict: dict) -> list:
    """
    Ingest structured PDF extraction output and create semantic chunks.
    
    Args:
        client_id: Client identifier
        domain_name: Domain name
        file_id: File identifier
        doc_hash: Document hash
        final_dict: Dictionary containing pdf_name and pages with extracted content
        
    Returns:
        List of chunk dictionaries with structure:
        [{
            "page": int,
            "chunk_index": int,
            "chunk": str,
            "images": list,
            "real_table_text": list,
            "real_image": list,
            "metadata": dict
        }, ...]
    """
    print(f"🚀 Starting chunking ingestion: file_id={file_id} doc_hash={doc_hash}")
    
    # ========== STEP 1: DISPLAY CONTENT ==========
    print("\n" + "="*80)
    print("📊 STEP 1: DISPLAYING EXTRACTION CONTENT")
    print("="*80)
    print(f"File ID: {file_id}")
    print(f"Doc Hash: {doc_hash}")
    print(f"Client ID: {client_id}")
    print(f"Domain: {domain_name}")
    print(f"\nFinal Dict Keys: {list(final_dict.keys())}")
    final_dict = final_dict.get('final_dict', {})  # Adjust if nested

    pdf_name = final_dict.get('pdf_name', 'unknown.pdf')
    pages_data = final_dict.get('pages', [])
    
    print(f"PDF Name: {pdf_name}")
    print(f"📄 Pages: {len(pages_data)} page(s)")
    print("="*80 + "\n")
    
    if pages_data and isinstance(pages_data, list):
        for i, page in enumerate(pages_data[:2]):  # Show first 2 pages
            page_num = page.get('page', i + 1)
            texts = page.get('Text', [])
            images = page.get('images', [])
            real_images = page.get('real_image', [])
            print(f"\n  Page {page_num}:")
            print(f"    • Text blocks: {len(texts)}")
            print(f"    • Images: {len(images)}")
            print(f"    • Real images: {len(real_images)}")
            if texts:
                text_preview = texts[0][:50] if isinstance(texts[0], str) else str(texts[0])[:50]
                print(f"      - Text preview: {text_preview}...")
    
    print("="*80 + "\n")
    
    # ========== STEP 2: CREATE SEMANTIC CHUNKS ==========
    print("="*80)
    print("🔪 STEP 2: CREATING SEMANTIC CHUNKS")
    print("="*80)
    
    chunk_dicts = []
    
    if pages_data and isinstance(pages_data, list) and len(pages_data) > 0:
        print(f"Processing {len(pages_data)} pages for chunking\n")
        
        for page in pages_data:
            page_num = page.get('page', 0)
            texts = page.get('Text', [])
            images = page.get('images', [])
            real_table_text = page.get('real_table_text', [])
            real_image = page.get('real_image', [])
            
            print(f"📄 Processing Page {page_num}:")
            
            # Collect all text content
            page_text = ""
            if isinstance(texts, list):
                for text_item in texts:
                    if isinstance(text_item, str):
                        page_text += text_item + " "
            else:
                page_text = str(texts)
            
            page_text = page_text.strip()
            
            if not page_text:
                print(f"   ⚠️  No text content on page {page_num}")
                continue
            
            word_count = len(page_text.split())
            print(f"   Total text: {len(page_text)} characters, {word_count} words")
            
            # ========== STEP 2a: TEXT CHUNKING ==========
            # Create chunks if text is too long (more than 500 words)
            if word_count > 300:
                print(f"   Text is long ({word_count} words) - applying recursive character chunking...")
                text_chunks = _text_splitter.split_text(page_text)
                print(f"   ✅ Generated {len(text_chunks)} chunks")
            else:
                text_chunks = [page_text]
                print(f"   Text is short ({word_count} words) - keeping as single chunk")
            
            # ========== STEP 3: BUILD CHUNK_DICT ==========
            print(f"   Building {len(text_chunks)} chunk dictionaries...")
            total_chunks_in_page = len(text_chunks)
            
            for chunk_idx, chunk_text in enumerate(text_chunks):
                clean_chunk = clean_text(chunk_text)
                
                if not clean_chunk or len(clean_chunk.strip()) < 10:
                    print(f"      ⊘ Skipping chunk {chunk_idx}: too short after cleaning")
                    continue
                
                chunk_dict = {
                    "pdf_name": pdf_name,
                    "page": page_num,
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
                        "pdf_name": pdf_name,
                        "page_number": page_num,
                        "chunk_index": chunk_idx,
                    }
                }
                chunk_dicts.append(chunk_dict)
            
            print(f"   ✅ Added {len([c for c in chunk_dicts if c['page'] == page_num])} chunks for page {page_num}")
    
    print(f"\n✅ STEP 2 Complete: {len(chunk_dicts)} total chunks created")
    
    # ========== STEP 4: SAVE OUTPUT ==========
    print("\n" + "="*80)
    print("💾 STEP 3: SAVING CHUNKS")
    print("="*80)
    
    output_dir = "output_chunks"
    os.makedirs(output_dir, exist_ok=True)
    
    output_file = os.path.join(output_dir, "chunck_dict.json")
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(chunk_dicts, f, indent=2, ensure_ascii=False)
    print(f"✅ Chunks saved to {output_file}")
    print(f"📊 Total chunks: {len(chunk_dicts)}")
    print("="*80 + "\n")


    return chunk_dicts

_text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)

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
