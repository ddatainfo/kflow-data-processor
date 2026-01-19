#!/usr/bin/env python3
"""
Integrated RAG Script - End-to-End Pipeline

Combines PDF extraction with Pinecone ingestion and RAG retrieval.
"""

import json
import sys
from pathlib import Path
from typing import Dict, List, Any
import os

# Add parent directories to path
sys.path.insert(0, str(Path(__file__).parent.parent / "api"))

from pinecone_rag_integration import PineconeRAGSystem


class IntegratedRAGPipeline:
    """Complete RAG pipeline from extraction to LLM context."""
    
    def __init__(self, test_output_dir: str = "test_output"):
        """
        Initialize RAG pipeline.
        
        Args:
            test_output_dir: Directory containing extraction results
        """
        self.test_output_dir = Path(test_output_dir)
        self.rag_system = PineconeRAGSystem()
        self.extraction_result = None
    
    def load_extraction_result(self) -> Dict[str, Any]:
        """Load previously extracted data from test_output."""
        try:
            with open(self.test_output_dir / "final_dict.json") as f:
                final_dict = json.load(f)
            
            with open(self.test_output_dir / "pagewise_extraction.json") as f:
                pages = json.load(f)
            
            with open(self.test_output_dir / "processed_chunks.json") as f:
                chunks = json.load(f)
            
            self.extraction_result = {
                "final_dict": final_dict,
                "pages": pages,
                "semantic_blocks_flat": chunks.get("processed_chunks", {"clean_data": []})
            }
            
            print(f"✅ Loaded extraction result from {self.test_output_dir}")
            print(f"   • Text blocks: {len(final_dict.get('text', []))}")
            print(f"   • Spec tables: {len(final_dict.get('table', []))}")
            print(f"   • Real tables: {len(final_dict.get('real_table_text', []))}")
            print(f"   • Images: {len(final_dict.get('real_image', []))}")
            print(f"   • Pages: {len(pages)}")
            
            return self.extraction_result
        
        except FileNotFoundError as e:
            print(f"❌ Could not load extraction result: {e}")
            print(f"   Make sure to run extraction first in {self.test_output_dir}")
            return None
    
    def ingest_to_pinecone(self, doc_id: str = None) -> Dict[str, Any]:
        """Ingest loaded extraction into Pinecone."""
        if not self.extraction_result:
            print("❌ No extraction result loaded")
            return None
        
        if not doc_id:
            doc_id = "pdf_extraction_" + self.test_output_dir.name
        
        print(f"\n{'='*80}")
        print(f"📤 INGESTING TO PINECONE")
        print(f"{'='*80}")
        
        stats = self.rag_system.ingest_extraction_result(
            self.extraction_result,
            pdf_path=str(self.test_output_dir),
            doc_id=doc_id
        )
        
        return stats
    
    def answer_question(self, question: str, top_k: int = 5) -> Dict[str, Any]:
        """
        Answer a question using RAG.
        
        Retrieves relevant context and assembles it for LLM.
        
        Args:
            question: User question
            top_k: Number of context items to retrieve
            
        Returns:
            RAG context ready for LLM
        """
        print(f"\n{'='*80}")
        print(f"❓ QUESTION: {question}")
        print(f"{'='*80}")
        
        # Retrieve context
        rag_context = self.rag_system.retrieve_for_rag(question, top_k=top_k)
        
        # Format for display
        print(f"\n✅ Found {len(rag_context['results'])} relevant items:\n")
        
        for i, result in enumerate(rag_context['results'], 1):
            print(f"{i}. [{result['type'].upper()}] Page {result['source']['page']}")
            print(f"   Relevance: {result['relevance_score']:.1%}")
            
            if result['type'] == "paragraph":
                content = result['content'][:100] + "..." if len(result['content']) > 100 else result['content']
                print(f"   Content: {content}")
            
            elif result['type'] == "spec_table":
                pairs = json.loads(result['content']) if isinstance(result['content'], str) else result['content']
                print(f"   Table (KV pairs): {len(pairs)} entries")
                for k, v in list(pairs.items())[:3]:
                    print(f"     • {k}: {v}")
                if len(pairs) > 3:
                    print(f"     ... and {len(pairs)-3} more")
            
            elif result['type'] == "real_table":
                dims = result.get('dimensions', '?x?')
                print(f"   Grid Table: {dims}")
            
            elif result['type'] == "figure":
                caption = result['content'][:50] + "..." if len(result['content']) > 50 else result['content']
                print(f"   Image Caption: {caption}")
                print(f"   Path: {result.get('image_path', 'N/A')}")
            
            elif result['type'] == "text_chunk":
                print(f"   Chunk Size: {result.get('size', 0)} chars")
            
            print()
        
        return rag_context
    
    def generate_llm_prompt(self, question: str, rag_context: Dict) -> str:
        """
        Generate LLM prompt with RAG context.
        
        Args:
            question: Original question
            rag_context: Context from RAG retrieval
            
        Returns:
            Formatted prompt for LLM
        """
        prompt = f"""You are a helpful assistant answering questions about a technical document.

QUESTION: {question}

CONTEXT FROM DOCUMENT:
"""
        
        for i, result in enumerate(rag_context['results'], 1):
            prompt += f"\n---\nContext {i} ({result['type']} - Page {result['source']['page']})"
            prompt += f"\nRelevance: {result['relevance_score']:.1%}"
            
            if result['type'] == "paragraph":
                prompt += f"\n{result['content']}"
            
            elif result['type'] == "spec_table":
                pairs = json.loads(result['content']) if isinstance(result['content'], str) else result['content']
                prompt += "\nSpecification Table:\n"
                for k, v in pairs.items():
                    prompt += f"  • {k}: {v}\n"
            
            elif result['type'] == "real_table":
                prompt += f"\n[Grid Table with {result.get('dimensions', 'unknown dimensions')}]"
            
            elif result['type'] == "figure":
                prompt += f"\n[Image: {result['content']}]"
                prompt += f"\nLocation: {result.get('image_path', 'embedded in document')}"
        
        prompt += f"\n\n---\nSOURCES:\n"
        for source in rag_context['sources'][:5]:
            prompt += f"- {source['pdf_path']} (Page {source['page']})\n"
        
        prompt += f"\nBased on the above context, please answer the question comprehensively."
        
        return prompt
    
    def run_demo(self):
        """Run complete RAG demo with sample questions."""
        print(f"\n{'='*80}")
        print(f"🚀 INTEGRATED RAG PIPELINE DEMO")
        print(f"{'='*80}\n")
        
        # Load extraction
        if not self.load_extraction_result():
            return
        
        # Ingest to Pinecone
        if not self.rag_system.index or not self.rag_system.embedding_model:
            print("\n⚠️  Pinecone or embeddings not available. Running in demo mode.")
            print("   To use Pinecone: export PINECONE_API_KEY='pk-...'")
            print("   To use embeddings: pip install sentence-transformers")
            return
        
        stats = self.ingest_to_pinecone()
        
        if not stats:
            return
        
        # Run sample questions
        sample_questions = [
            "What are the main types of valves described?",
            "What are the specifications for the quick exhaust valve?",
            "Describe how the pilot operated valve works",
            "What are the available valve sizes?",
            "What are the key features of these valves?"
        ]
        
        print(f"\n{'='*80}")
        print(f"❓ SAMPLE QUESTIONS & RAG ANSWERS")
        print(f"{'='*80}\n")
        
        for question in sample_questions[:2]:  # Demo with first 2 questions
            rag_context = self.answer_question(question, top_k=3)
            
            # Generate LLM prompt
            llm_prompt = self.generate_llm_prompt(question, rag_context)
            
            print(f"\n📝 LLM PROMPT (first 500 chars):")
            print("-" * 80)
            print(llm_prompt[:500] + "...")
            print("-" * 80)
            
            print("\n" + "="*80 + "\n")


def main():
    """Main entry point."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Integrated RAG Pipeline - Extract, Index, and Query PDFs"
    )
    parser.add_argument(
        "--test-output",
        default="test_output",
        help="Path to test_output directory with extraction results"
    )
    parser.add_argument(
        "--doc-id",
        help="Document ID for Pinecone indexing"
    )
    parser.add_argument(
        "--query",
        help="Single question to answer"
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run complete demo with sample questions"
    )
    
    args = parser.parse_args()
    
    # Initialize pipeline
    pipeline = IntegratedRAGPipeline(test_output_dir=args.test_output)
    
    # Load extraction
    if not pipeline.load_extraction_result():
        sys.exit(1)
    
    if args.demo:
        # Run demo
        pipeline.run_demo()
    
    elif args.query:
        # Answer single question
        rag_context = pipeline.answer_question(args.query)
        
        # Generate and show LLM prompt
        llm_prompt = pipeline.generate_llm_prompt(args.query, rag_context)
        print("\n📝 LLM PROMPT:")
        print("=" * 80)
        print(llm_prompt)
        print("=" * 80)
    
    else:
        # Just ingest
        print("\nUsage modes:")
        print("  1. Ingest only: python integrated_rag.py")
        print("  2. Query single: python integrated_rag.py --query 'Your question'")
        print("  3. Run demo: python integrated_rag.py --demo")
        
        if pipeline.rag_system.index and pipeline.rag_system.embedding_model:
            print("\nIngesting to Pinecone...")
            stats = pipeline.ingest_to_pinecone(args.doc_id)
            print(f"\n✅ Ingestion complete: {stats['total_vectors']} vectors indexed")


if __name__ == "__main__":
    main()
