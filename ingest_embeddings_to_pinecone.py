#!/usr/bin/env python3
"""
Ingest Embedding Chunks to Pinecone

This script ingests embedding chunks (with pre-generated embeddings) 
directly into Pinecone vector database.
"""

import json
import os
import sys
from typing import List, Dict, Any, Optional
from pathlib import Path
from pinecone import Pinecone, ServerlessSpec
from tqdm import tqdm


class PineconeEmbeddingIngester:
    """Ingest pre-generated embeddings into Pinecone"""
    
    def __init__(self, api_key: str, index_name: str = "default-index"):
        """
        Initialize Pinecone connection.
        
        Args:
            api_key: Pinecone API key
            index_name: Index name to use/create
        """
        self.api_key = api_key
        self.index_name = index_name
        self.pc = Pinecone(api_key=api_key)
        self._ensure_index_exists()
        self.index = self.pc.Index(index_name)
    
    def _ensure_index_exists(self):
        """Create index if it doesn't exist"""
        indexes = self.pc.list_indexes()
        index_names = [idx.name for idx in indexes]
        
        if self.index_name not in index_names:
            print(f"Creating index: {self.index_name}")
            self.pc.create_index(
                name=self.index_name,
                dimension=768,
                metric="cosine",
                spec=ServerlessSpec(cloud="aws", region="us-east-1")
            )
            print(f"✅ Index '{self.index_name}' created")
    
    def ingest_chunk(self, chunk_data: Dict[str, Any], namespace: str = "default") -> bool:
        """
        Ingest a single embedding chunk to Pinecone.
        
        Args:
            chunk_data: Chunk data with embeddings and metadata
            namespace: Pinecone namespace
            
        Returns:
            True if successful
        """
        try:
            # Extract data
            embeddings = chunk_data.get("embeddings", [])
            chunk_text = chunk_data.get("chunk", "")
            metadata = chunk_data.get("metadata", {})
            pdf_name = chunk_data.get("pdf_name", "")
            page = chunk_data.get("page", 0)
            chunk_index = chunk_data.get("chunk_index", 0)
            
            # Generate vector ID
            vector_id = f"{pdf_name}-page{page}-chunk{chunk_index}"
            
            # Prepare metadata
            vector_metadata = {
                **metadata,
                "chunk_text": chunk_text,
                "pdf_name": pdf_name,
                "page": page,
                "chunk_index": chunk_index
            }
            
            # Upsert to Pinecone
            self.index.upsert(
                vectors=[
                    {
                        "id": vector_id,
                        "values": embeddings,
                        "metadata": vector_metadata
                    }
                ],
                namespace=namespace
            )
            
            return True
            
        except Exception as e:
            print(f"Error ingesting chunk: {e}")
            return False
    
    def ingest_batch(self, chunks: List[Dict[str, Any]], namespace: str = "default", batch_size: int = 100) -> Dict[str, Any]:
        """
        Ingest multiple chunks to Pinecone in batches.
        
        Args:
            chunks: List of chunk data dictionaries
            namespace: Pinecone namespace
            batch_size: Number of vectors per batch
            
        Returns:
            Ingestion statistics
        """
        stats = {
            "total": len(chunks),
            "successful": 0,
            "failed": 0
        }
        
        # Process in batches with progress bar
        with tqdm(total=len(chunks), desc="Processing chunks", unit="chunk") as pbar:
            for i in range(0, len(chunks), batch_size):
                batch = chunks[i:i + batch_size]
                vectors_to_upsert = []
                
                for chunk_data in batch:
                    try:
                        embeddings = chunk_data.get("embeddings", [])
                        chunk_text = chunk_data.get("chunk", "")
                        metadata = chunk_data.get("metadata", {})
                        pdf_name = chunk_data.get("pdf_name", "")
                        page = chunk_data.get("page", 0)
                        chunk_index = chunk_data.get("chunk_index", 0)
                        
                        vector_id = f"{pdf_name}-page{page}-chunk{chunk_index}"
                        
                        vector_metadata = {
                            **metadata,
                            "chunk_text": chunk_text,
                            "pdf_name": pdf_name,
                            "page": page,
                            "chunk_index": chunk_index
                        }
                        
                        vectors_to_upsert.append({
                            "id": vector_id,
                            "values": embeddings,
                            "metadata": vector_metadata
                        })
                        stats["successful"] += 1
                        
                    except Exception as e:
                        print(f"Error preparing chunk: {e}")
                        stats["failed"] += 1
                    
                    pbar.update(1)
                
                # Upsert batch
                if vectors_to_upsert:
                    self.index.upsert(
                        vectors=vectors_to_upsert,
                        namespace=namespace
                    )
        
        return stats
    
    def ingest_from_json_file(self, json_file: str, namespace: str = "default") -> Dict[str, Any]:
        """
        Ingest chunks from JSON file.
        
        Args:
            json_file: Path to JSON file
            namespace: Pinecone namespace
            
        Returns:
            Ingestion statistics
        """
        with open(json_file, 'r') as f:
            data = json.load(f)
        
        # Handle both single chunk and list of chunks
        chunks = data if isinstance(data, list) else [data]
        
        print(f"Loaded {len(chunks)} chunks from {json_file}")
        return self.ingest_batch(chunks, namespace)
    
    def ingest_from_directory(self, directory: str, namespace: str = "default", pattern: str = "*.json") -> Dict[str, Any]:
        """
        Ingest all chunk files from a directory.
        
        Args:
            directory: Directory containing JSON files
            namespace: Pinecone namespace
            pattern: File pattern to match
            
        Returns:
            Ingestion statistics
        """
        json_files = list(Path(directory).glob(pattern))
        total_chunks = 0
        total_successful = 0
        total_failed = 0
        
        with tqdm(total=len(json_files), desc="Processing files", unit="file") as pbar:
            for json_file in json_files:
                pbar.set_description(f"Processing {json_file.name}")
                stats = self.ingest_from_json_file(str(json_file), namespace)
                total_chunks += stats["total"]
                total_successful += stats["successful"]
                total_failed += stats["failed"]
                pbar.update(1)
        
        return {
            "files_processed": len(json_files),
            "total_chunks": total_chunks,
            "successful": total_successful,
            "failed": total_failed
        }
    
    def get_index_stats(self) -> Dict[str, Any]:
        """Get index statistics"""
        try:
            stats = self.index.describe_index_stats()
            return {
                "index_name": self.index_name,
                "total_vectors": stats.get("total_vector_count", 0),
                "namespaces": stats.get("namespaces", {})
            }
        except Exception as e:
            print(f"Error getting stats: {e}")
            return {}


def main():
    """CLI interface"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Ingest embeddings to Pinecone")
    parser.add_argument("--api-key", required=True, help="Pinecone API key")
    parser.add_argument("--index", default="default-index", help="Index name")
    parser.add_argument("--namespace", default="default", help="Namespace")
    parser.add_argument("--json-file", help="Single JSON file to ingest")
    parser.add_argument("--directory", help="Directory with JSON files")
    parser.add_argument("--stats", action="store_true", help="Show index stats")
    
    args = parser.parse_args()
    
    ingester = PineconeEmbeddingIngester(args.api_key, args.index)
    
    if args.stats:
        stats = ingester.get_index_stats()
        print(json.dumps(stats, indent=2))
        return
    
    if args.json_file:
        result = ingester.ingest_from_json_file(args.json_file, args.namespace)
        print(json.dumps(result, indent=2))
        return
    
    if args.directory:
        result = ingester.ingest_from_directory(args.directory, args.namespace)
        print(json.dumps(result, indent=2))
        return
    
    print("Please provide --json-file, --directory, or --stats")
    parser.print_help()


if __name__ == "__main__":
    main()
