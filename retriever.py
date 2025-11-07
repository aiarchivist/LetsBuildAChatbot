import chromadb
from sentence_transformers import SentenceTransformer
from typing import List, Dict, Any
import re
import numpy as np

# Configuration - should match ingest.py settings
CHROMA_DB_PATH = "./chroma_db"
COLLECTION_NAME = "faq_collection"
EMBEDDING_MODEL = 'all-MiniLM-L6-v2'
TOP_K = 10  # How many chunks to retrieve initially
FINAL_K = 3  # How many chunks to return after reranking


class Retriever:
    """Handles retrieval of relevant chunks from the knowledge base."""
    
    def __init__(self, db_path=CHROMA_DB_PATH, collection_name=COLLECTION_NAME, model_name=EMBEDDING_MODEL):
        """Initialize the retriever with database and embedding model."""
        print(f"Initializing Retriever...")
        
        # Load the embedding model
        print(f"Loading embedding model: {model_name}...")
        self.embedding_model = SentenceTransformer(model_name)
        
        # Connect to ChromaDB
        print(f"Connecting to ChromaDB at {db_path}...")
        self.client = chromadb.PersistentClient(path=db_path)
        
        # Get the collection
        try:
            self.collection = self.client.get_collection(name=collection_name)
            print(f"Successfully connected! Collection has {self.collection.count()} items.")
        except Exception as e:
            print(f"Error: Could not find collection '{collection_name}'.")
            print(f"Make sure you've run ingest.py first!")
            raise e
    
    def embed_query(self, query: str) -> List[float]:
        """Convert a query string into an embedding vector."""
        embedding = self.embedding_model.encode(query)
        return embedding.tolist()
    
    def search_basic(self, query: str, n_results: int = TOP_K) -> Dict[str, Any]:
        """
        Perform basic semantic search.
        Returns the most semantically similar chunks.
        """
        print(f"\nSearching for: '{query}'")
        
        # Convert query to embedding
        query_embedding = self.embed_query(query)
        
        # Query ChromaDB
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results
        )
        
        return results
    
    def extract_keywords(self, query: str) -> List[str]:
        """
        Extract important keywords from a query.
        This is a simple implementation - could be much more sophisticated.
        """
        # Remove common stop words
        stop_words = {'what', 'is', 'the', 'how', 'do', 'i', 'a', 'an', 'to', 'for', 'of', 'in', 'on', 'at'}
        
        # Split query into words and filter
        words = query.lower().split()
        keywords = [w for w in words if w not in stop_words and len(w) > 2]
        
        # Also look for quoted phrases or specific patterns
        # Example: "Form 180" or numbers like "180"
        quoted = re.findall(r'"([^"]*)"', query)
        numbers = re.findall(r'\b\d+\b', query)
        
        keywords.extend(quoted)
        keywords.extend(numbers)
        
        return keywords
    
    def keyword_score(self, text: str, keywords: List[str]) -> float:
        """
        Calculate a keyword match score for a chunk of text.
        Returns a value between 0 and 1.
        """
        if not keywords:
            return 0.0
        
        text_lower = text.lower()
        matches = sum(1 for keyword in keywords if keyword.lower() in text_lower)
        
        # Normalize by number of keywords
        score = matches / len(keywords)
        return score
    
    def question_similarity(self, user_query: str, source_question: str) -> float:
        """
        Calculate similarity between user's query and the source question.
        This ensures exact question matches get prioritized.
        """
        # Embed both questions
        user_embedding = self.embed_query(user_query)
        source_embedding = self.embed_query(source_question)
        
        # Calculate cosine similarity
        user_vec = np.array(user_embedding)
        source_vec = np.array(source_embedding)
        
        similarity = np.dot(user_vec, source_vec) / (np.linalg.norm(user_vec) * np.linalg.norm(source_vec))
        return float(similarity)
    
    def search_hybrid(self, query: str, top_k: int = TOP_K, final_k: int = FINAL_K) -> List[Dict[str, Any]]:
        """
        Perform hybrid search: question matching + semantic similarity + keyword boosting + reranking.
        Returns the final_k most relevant chunks with their scores and metadata.
        """
        # Step 1: Get initial results from semantic search (get more to ensure we don't miss exact matches)
        results = self.search_basic(query, n_results=top_k * 2)
        
        # Step 2: Extract keywords from query
        keywords = self.extract_keywords(query)
        print(f"Keywords extracted: {keywords}")
        
        # Step 3: Rerank results by combining ALL signals
        reranked_results = []
        
        for i in range(len(results['ids'][0])):
            chunk_text = results['documents'][0][i]
            metadata = results['metadatas'][0][i]
            distance = results['distances'][0][i]  # Lower is better (cosine distance)
            source_question = metadata.get('source_question', '')
            
            # Convert distance to similarity (higher is better)
            semantic_score = 1 - distance
            
            # Calculate keyword score
            keyword_boost = self.keyword_score(chunk_text, keywords)
            
            # NEW: Calculate question similarity
            question_match_score = self.question_similarity(query, source_question)
            
            # Combined score: PRIORITIZE question matching, then semantic + keyword
            # Question matching gets 50% weight, semantic 35%, keyword 15%
            combined_score = (question_match_score * 0.5) + (semantic_score * 0.35) + (keyword_boost * 0.15)
            
            reranked_results.append({
                'text': chunk_text,
                'metadata': metadata,
                'semantic_score': semantic_score,
                'keyword_score': keyword_boost,
                'question_match_score': question_match_score,
                'combined_score': combined_score
            })
        
        # Step 4: Sort by combined score (highest first) and return top final_k
        reranked_results.sort(key=lambda x: x['combined_score'], reverse=True)
        final_results = reranked_results[:final_k]
        
        return final_results
    
    def format_results(self, results: List[Dict[str, Any]]) -> None:
        """Pretty print the search results."""
        print(f"\n{'='*80}")
        print(f"Found {len(results)} relevant chunks:")
        print(f"{'='*80}\n")
        
        for i, result in enumerate(results, 1):
            print(f"Result #{i}")
            print(f"Source Question: {result['metadata'].get('source_question', 'N/A')}")
            print(f"Question Match Score: {result.get('question_match_score', 0):.3f}")
            print(f"Semantic Score: {result['semantic_score']:.3f}")
            print(f"Keyword Score: {result['keyword_score']:.3f}")
            print(f"Combined Score: {result['combined_score']:.3f}")
            print(f"\nText:\n{result['text']}")
            print(f"\n{'-'*80}\n")


if __name__ == "__main__":
    # Initialize the retriever
    retriever = Retriever()
    
    # Interactive query loop
    print("\n" + "="*80)
    print("Retriever Ready! Type your questions (or 'quit' to exit)")
    print("="*80 + "\n")
    
    while True:
        query = input("\nYour question: ").strip()
        
        if query.lower() in ['quit', 'exit', 'q']:
            print("Goodbye!")
            break
        
        if not query:
            continue
        
        try:
            # Perform hybrid search
            results = retriever.search_hybrid(query)
            
            # Display results
            retriever.format_results(results)
            
        except Exception as e:
            print(f"Error during search: {e}")
