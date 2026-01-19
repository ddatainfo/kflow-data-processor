"""
Embedding Generator Module

This module handles the generation of embeddings for PDF chunks.
It uses FlagAutoModel (BGE embeddings) to create vector representations
of text chunks and prepares them for storage in Pinecone.
"""

from typing import List, Dict, Any, Optional
from FlagEmbedding import FlagAutoModel
import numpy as np
import json
import os
import sys

# Global embedder instance
_embedder = None


def get_embedder():
    """
    Get or create the embedder instance using BGE base model.
    
    Returns:
        FlagAutoModel: The embedder model for generating embeddings
    """
    global _embedder
    if _embedder is None:
        print("🔄 Loading FlagAutoModel (BAAI/bge-base-en-v1.5)...")
        _embedder = FlagAutoModel.from_finetuned(
            "BAAI/bge-base-en-v1.5",
            use_fp16=True
        )
        print("✅ Embedder loaded successfully")
    return _embedder




def generate_embedding_for_chunk(chunk_text: str) -> List[float]:
    """
    Generate embedding for a single chunk of text.
    
    Args:
        chunk_text: The text to generate embedding for
        
    Returns:
        List[float]: The embedding vector
    """
    if not chunk_text or not isinstance(chunk_text, str):
        raise ValueError("chunk_text must be a non-empty string")
    
    embedder = get_embedder()
    
    # Generate embedding
    embedding = embedder.encode(
        chunk_text
    )
    
    # Convert numpy array to list
    if isinstance(embedding, np.ndarray):
        embedding = embedding.tolist()
    
    return embedding


def add_embeddings_to_chunks(chunk_dicts: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Add embeddings to a list of chunk dictionaries.
    
    This function processes each chunk and generates embeddings for the text content.
    The embeddings are stored in the 'embeddings' field of each chunk dictionary.
    
    Args:
        chunk_dicts: List of chunk dictionaries from chunck_creator.py
        
    Returns:
        List[Dict[str, Any]]: List of chunk dictionaries with embeddings added
        
    Example:
        >>> chunk_dicts = [{"chunk": "some text", ...}, ...]
        >>> chunks_with_embeddings = add_embeddings_to_chunks(chunk_dicts)
    """
    print(f"\n" + "="*80)
    print("🔢 STEP 4: GENERATING EMBEDDINGS")
    print("="*80)
    print(f"Processing {chunk_dicts} chunks for embedding generation\n")
    
    chunks_with_embeddings = []
    
    for idx, chunk_dict in enumerate(chunk_dicts):
        try:
            chunk_text = chunk_dict.get('chunk', '')
            
            if not chunk_text:
                print(f"⚠️  Chunk {idx + 1}: Skipping - empty text")
                continue
            
            # Generate embedding
            print(f"📝 Chunk {idx + 1}/{len(chunk_dicts)}: ", end="", flush=True)
            embedding = generate_embedding_for_chunk(chunk_text)
            
            # Create enhanced chunk dictionary with embedding
            enhanced_chunk = {
                "pdf_name": chunk_dict.get('pdf_name', 'unknown.pdf'),
                "page": chunk_dict.get('page', 0),
                "chunk_index": chunk_dict.get('chunk_index', 0),
                "total_chunks_in_page": chunk_dict.get('total_chunks_in_page', 1),
                "embeddings": embedding,  # Add embedding vector
                "chunk": chunk_text,
                "images": chunk_dict.get('images', []),
                "real_table_text": chunk_dict.get('real_table_text', []),
                "real_image": chunk_dict.get('real_image', []),
                "metadata": chunk_dict.get('metadata', {})
            }
            
            chunks_with_embeddings.append(enhanced_chunk)
            
            # Print info about the embedding
            embedding_dim = len(embedding)
            print(f"✅ Embedding generated ({embedding_dim} dimensions)")
            
        except Exception as e:
            print(f"❌ Chunk {idx + 1}: Error - {str(e)}")
            continue
    
    print(f"\n✅ STEP 4 Complete: {len(chunks_with_embeddings)} embeddings generated")
    return chunks_with_embeddings


def save_embeddings_to_file(
    chunks_with_embeddings: List[Dict[str, Any]],
    output_file: str = "output_chunks/chunks_with_embeddings.json"
) -> str:
    """
    Save chunks with embeddings to a JSON file.
    
    Args:
        chunks_with_embeddings: List of chunk dictionaries with embeddings
        output_file: Path to save the JSON file
        
    Returns:
        str: Path to the saved file
    """
    print(f"\n" + "="*80)
    print("💾 SAVING EMBEDDINGS")
    print("="*80)
    
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    
    try:
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(chunks_with_embeddings, f, indent=2, ensure_ascii=False)
        
        file_size = os.path.getsize(output_file) / (1024 * 1024)  # Size in MB
        print(f"✅ Embeddings saved to: {output_file}")
        print(f"📊 File size: {file_size:.2f} MB")
        print(f"📦 Total chunks: {len(chunks_with_embeddings)}")
        print("="*80 + "\n")
        
        return output_file
        
    except Exception as e:
        print(f"❌ Error saving embeddings: {str(e)}")
        raise


def prepare_for_pinecone(
    chunks_with_embeddings: List[Dict[str, Any]]
) -> List[Dict[str, Any]]:
    """
    Prepare chunk data for Pinecone ingestion.
    
    Transforms the chunk dictionary into Pinecone-compatible format with:
    - id: unique identifier
    - values: embedding vector
    - metadata: all contextual information
    
    Args:
        chunks_with_embeddings: List of chunks with embeddings
        
    Returns:
        List[Dict[str, Any]]: Pinecone-ready format
        
    Example:
        >>> pinecone_format = prepare_for_pinecone(chunks_with_embeddings)
    """
    print(f"\n" + "="*80)
    print("🔄 PREPARING FOR PINECONE INGESTION")
    print("="*80)
    
    pinecone_vectors = []
    
    for chunk in chunks_with_embeddings:
        # Create unique ID
        pdf_name = chunk.get('pdf_name', 'unknown').replace('.pdf', '')
        page = chunk.get('page', 0)
        chunk_idx = chunk.get('chunk_index', 0)
        vector_id = f"{pdf_name}_{page}_{chunk_idx}"
        
        # Prepare metadata
        metadata = {
            "pdf_name": chunk.get('pdf_name'),
            "page": chunk.get('page'),
            "chunk_index": chunk.get('chunk_index'),
            "total_chunks_in_page": chunk.get('total_chunks_in_page'),
            "images": chunk.get('images', []),
            "real_table_text": chunk.get('real_table_text', []),
            "real_image": chunk.get('real_image', []),
            # Merge original metadata
            **chunk.get('metadata', {})
        }
        
        # Create Pinecone vector
        pinecone_vector = {
            "id": vector_id,
            "values": chunk.get('embeddings', []),
            "metadata": metadata,
            "text": chunk.get('chunk', '')[:1000]  # Store truncated text for reference
        }
        
        pinecone_vectors.append(pinecone_vector)
    
    print(f"✅ Prepared {len(pinecone_vectors)} vectors for Pinecone")
    print("="*80 + "\n")
    
    return pinecone_vectors


def process_chunks_end_to_end(
    chunk_dicts: List[Dict[str, Any]],
    save_embeddings: bool = True,
    prepare_pinecone: bool = True
) -> Dict[str, Any]:
    """
    End-to-end processing of chunks: generate embeddings and prepare for storage.
    
    This is the main function to call for the complete embedding workflow.
    
    Args:
        chunk_dicts: List of chunk dictionaries from chunck_creator.py
        save_embeddings: Whether to save embeddings to file (default: True)
        prepare_pinecone: Whether to prepare Pinecone format (default: True)
        
    Returns:
        Dict containing:
            - chunks_with_embeddings: Chunks with embeddings
            - pinecone_vectors: Pinecone-ready format (if prepare_pinecone=True)
            - embeddings_file: Path to saved embeddings (if save_embeddings=True)
    """
    print("\n" + "="*80)
    print("🚀 STARTING END-TO-END EMBEDDING PIPELINE")
    print("="*80 + "\n")
    
    # Step 1: Generate embeddings
    chunks_with_embeddings = add_embeddings_to_chunks(chunk_dicts)
    
    result = {
        "chunks_with_embeddings": chunks_with_embeddings,
        "pinecone_vectors": None,
        "embeddings_file": None
    }
    
    # Step 2: Save embeddings
    if save_embeddings:
        embeddings_file = save_embeddings_to_file(chunks_with_embeddings)
        result["embeddings_file"] = embeddings_file
    
    # Step 3: Prepare for Pinecone
    if prepare_pinecone:
        pinecone_vectors = prepare_for_pinecone(chunks_with_embeddings)
        result["pinecone_vectors"] = pinecone_vectors
        
        # Optionally save Pinecone format
        try:
            pinecone_file = "output_chunks/pinecone_vectors.json"
            os.makedirs(os.path.dirname(pinecone_file), exist_ok=True)
            with open(pinecone_file, 'w', encoding='utf-8') as f:
                json.dump(pinecone_vectors, f, indent=2, ensure_ascii=False)
            print(f"✅ Pinecone vectors saved to: {pinecone_file}\n")
        except Exception as e:
            print(f"⚠️  Could not save Pinecone vectors: {e}\n")
    
    print("="*80)
    print("✅ EMBEDDING PIPELINE COMPLETE")
    print("="*80 + "\n")
    
    return result


if __name__ == "__main__":
    # Example usage for testing
    print("Embedding Generator Module")
    print("=" * 80)
    
    # Load sample chunks from saved file
    chunks_file = "output_chunks/chunck_dict.json"
    
    if os.path.exists(chunks_file):
        print(f"\n📂 Loading chunks from: {chunks_file}")
        with open(chunks_file, 'r', encoding='utf-8') as f:
            chunk_dicts = json.load(f)
        
        # Process chunks end-to-end
        result = process_chunks_end_to_end(
            chunk_dicts,
            save_embeddings=True,
            prepare_pinecone=True
        )
        
        print("📊 Summary:")
        print(f"  • Chunks with embeddings: {len(result['chunks_with_embeddings'])}")
        if result['pinecone_vectors']:
            print(f"  • Pinecone vectors ready: {len(result['pinecone_vectors'])}")
        if result['embeddings_file']:
            print(f"  • Embeddings file: {result['embeddings_file']}")
    else:
        print(f"\n❌ Chunks file not found: {chunks_file}")
        print("Please run chunck_creator.py first to generate chunks.")
