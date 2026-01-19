#!/usr/bin/env python3
"""
Semantic Search Function for Pinecone

This script provides semantic search functionality to:
1. Search for similar embeddings in Pinecone
2. Return top 10 results with metadata
3. Get all content from the same page as the top result
"""

import json
from typing import List, Dict, Any, Optional
from pinecone import Pinecone
from FlagEmbedding import FlagAutoModel
import numpy as np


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


class PineconeSemanticSearch:
    """Semantic search interface for Pinecone"""
    
    def __init__(self, api_key: str, index_name: str = "default-index"):
        """
        Initialize search interface.
        
        Args:
            api_key: Pinecone API key
            index_name: Index name
        """
        self.api_key = api_key
        self.index_name = index_name
        self.pc = Pinecone(api_key=api_key)
        self.index = self.pc.Index(index_name)
        
        self.embedding_model = get_embedder()
    
    def _generate_embedding(self, text: str) -> List[float]:
        """
        Generate embedding for text using FlagAutoModel.
        
        Args:
            text: Text to embed
            
        Returns:
            Embedding vector
        """
        embedder = get_embedder()
        
        # Generate embedding
        embedding = embedder.encode(text)
        
        # Convert numpy array to list
        if isinstance(embedding, np.ndarray):
            embedding = embedding.tolist()
        
        return embedding
    
    def search(self, query_text: str, namespace: str = "default", top_k: int = 10) -> Dict[str, Any]:
        """
        Search for similar embeddings in Pinecone.
        
        Args:
            query_text: Query text to search for
            namespace: Pinecone namespace
            top_k: Number of top results to return
            
        Returns:
            Dictionary with search results
        """
        print(f"\n🔍 Searching for: '{query_text}'")
        print(f"   Namespace: {namespace}, Top K: {top_k}")
        
        # Generate query embedding
        query_embedding = self._generate_embedding(query_text)
        
        # Search in Pinecone
        results = self.index.query(
            vector=query_embedding,
            top_k=top_k,
            namespace=namespace,
            include_metadata=True
        )
        
        # Format results
        search_results = []
        for match in results.get("matches", []):
            result = {
                "id": match["id"],
                "score": match["score"],
                "metadata": match.get("metadata", {})
            }
            search_results.append(result)
        
        print(f"✅ Found {len(search_results)} results")
        
        return {
            "query": query_text,
            "results": search_results,
            "count": len(search_results)
        }
    
    def get_page_content(self, page_number: int, namespace: str = "default") -> Dict[str, Any]:
        """
        Get all chunks from a specific page.
        
        Args:
            page_number: Page number to retrieve
            namespace: Pinecone namespace
            
        Returns:
            Dictionary with all chunks from the page
        """
        print(f"\n📄 Retrieving all content from page {page_number}")
        
        # Query all vectors and filter by page
        # We use a dummy query just to get vectors with metadata
        dummy_embedding = [0.0] * 768  # Match your embedding dimension
        
        results = self.index.query(
            vector=dummy_embedding,
            top_k=1000,  # Get many results to filter
            namespace=namespace,
            include_metadata=True
        )
        
        # Filter by page number
        page_chunks = []
        for match in results.get("matches", []):
            metadata = match.get("metadata", {})
            if metadata.get("page") == page_number or metadata.get("page_number") == page_number:
                page_chunks.append({
                    "id": match["id"],
                    "score": match["score"],
                    "metadata": metadata
                })
        
        print(f"✅ Found {len(page_chunks)} chunks from page {page_number}")
        
        return {
            "page_number": page_number,
            "chunks": page_chunks,
            "total_chunks": len(page_chunks)
        }
    
    def search_and_get_page_content(self, query_text: str, namespace: str = "default", top_k: int = 10) -> Dict[str, Any]:
        """
        Search for similar content and get all content from the same page as the top result.
        
        Args:
            query_text: Query text to search for
            namespace: Pinecone namespace
            top_k: Number of top results to return
            
        Returns:
            Dictionary with top results and full page content
        """
        print(f"\n🚀 Combined search: Query + Get page content")
        
        # Step 1: Search
        search_results = self.search(query_text, namespace, top_k)
        
        if not search_results["results"]:
            return {
                "query": query_text,
                "top_results": [],
                "page_content": None,
                "message": "No results found"
            }
        
        # Step 2: Get page number from top result
        top_result = search_results["results"][0]
        top_metadata = top_result["metadata"]
        page_number = top_metadata.get("page") or top_metadata.get("page_number")
        
        if page_number is None:
            return {
                "query": query_text,
                "top_results": search_results["results"],
                "page_content": None,
                "message": "Top result has no page metadata"
            }
        
        # Step 3: Get all content from that page
        page_content = self.get_page_content(page_number, namespace)
        
        # Combine results
        combined_content = "\n\n".join([
            chunk["metadata"].get("chunk_text", "")
            for chunk in page_content["chunks"]
            if chunk["metadata"].get("chunk_text")
        ])
        
        return {
            "query": query_text,
            "top_results": search_results["results"],
            "top_result_page": page_number,
            "page_content": {
                "page_number": page_number,
                "chunks_count": page_content["total_chunks"],
                "chunks": page_content["chunks"],
                "combined_text": combined_content
            }
        }


def print_search_results(results: Dict[str, Any]):
    """Pretty print search results"""
    print("\n" + "="*80)
    print("SEARCH RESULTS")
    print("="*80)
    print(f"\nQuery: {results.get('query')}")
    print(f"Total results: {results.get('count', len(results.get('top_results', [])))}")
    
    print("\nTop 10 Results:")
    print("-" * 80)
    for i, result in enumerate(results.get("top_results", []), 1):
        metadata = result.get("metadata", {})
        print(f"\n{i}. ID: {result['id']}")
        print(f"   Score: {result['score']:.4f}")
        print(f"   PDF: {metadata.get('pdf_name', 'N/A')}")
        print(f"   Page: {metadata.get('page', metadata.get('page_number', 'N/A'))}")
        print(f"   Chunk: {metadata.get('chunk_index', 'N/A')}")
        
        # Show snippet of text
        chunk_text = metadata.get("chunk_text", "")
        if chunk_text:
            snippet = chunk_text[:150] + "..." if len(chunk_text) > 150 else chunk_text
            print(f"   Text: {snippet}")


def print_page_content(results: Dict[str, Any]):
    """Pretty print page content"""
    page_content = results.get("page_content")
    
    if not page_content:
        print("\n⚠️  No page content available")
        return
    
    print("\n" + "="*80)
    print(f"FULL PAGE CONTENT - Page {page_content['page_number']}")
    print("="*80)
    print(f"\nTotal chunks on this page: {page_content['chunks_count']}")
    print("\n" + "-"*80)
    print("Combined text from all chunks:")
    print("-"*80)
    print(page_content["combined_text"])


# ════════════════════════════════════════════════════════════════════════════════
# TEST FUNCTION
# ════════════════════════════════════════════════════════════════════════════════

def test_search(api_key: str, index_name: str = "documents"):
    """
    Test the search functionality.
    
    Args:
        api_key: Pinecone API key
        index_name: Index name
    """
    # Initialize search
    search = PineconeSemanticSearch(api_key, index_name)
    
    # Test queries
    test_queries = [
        "internship details"
    ]
    namespace = "ddatatech"
    
    for query in test_queries:
        print("\n" + "█"*80)
        print(f"TEST: {query}")
        print("█"*80)
        
        # Search and get page content
        results = search.search_and_get_page_content(
            query_text=query,
            namespace=namespace,
            top_k=10
        )
        
        # Print results
        print_search_results(results)
        print_page_content(results)
        
        # Save results to file
        output_file = f"search_results_{query.replace(' ', '_')}.json"
        with open(output_file, 'w', encoding='utf-8') as f:
            # Convert to serializable format
            serializable_results = {
                "query": results["query"],
                "top_results": [
                    {
                        "id": r["id"],
                        "score": float(r["score"]),
                        "metadata": r["metadata"]
                    }
                    for r in results.get("top_results", [])
                ],
                "top_result_page": results.get("top_result_page"),
                "page_content": {
                    "page_number": results.get("page_content", {}).get("page_number"),
                    "chunks_count": results.get("page_content", {}).get("chunks_count"),
                    "combined_text": results.get("page_content", {}).get("combined_text")
                } if results.get("page_content") else None
            }
            json.dump(serializable_results, f, indent=2, ensure_ascii=False)
        
        print(f"\n💾 Results saved to {output_file}")


if __name__ == "__main__":
    import os
    import sys
    
    # Get API key
    api_key = os.getenv("PINECONE_API_KEY")
    if not api_key:
        print("❌ PINECONE_API_KEY environment variable not set")
        sys.exit(1)
    
    # Get index name from command line or use default
    index_name = sys.argv[1] if len(sys.argv) > 1 else "documents"
    
    # Run tests
    test_search(api_key, index_name)
