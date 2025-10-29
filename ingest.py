# ingest.py

import pandas as pd
from sentence_transformers import SentenceTransformer
import chromadb
import uuid # To generate unique IDs for our chunks

# Configuration (you can adjust these)
DATA_PATH = "data/faq_data.csv"  # Path to your Q&A spreadsheet
CHROMA_DB_PATH = "./chroma_db"    # Path to store the ChromaDB database
COLLECTION_NAME = "faq_collection" # Name of the collection in ChromaDB
EMBEDDING_MODEL = 'all-MiniLM-L6-v2' # A good starting sentence transformer model

def load_data(file_path):
    """Loads data from a CSV file."""
    try:
        df = pd.read_csv(file_path)
        if "Question" not in df.columns or "Answer" not in df.columns:
            raise ValueError("CSV must have 'Question' and 'Answer' columns.")
        print(f"Successfully loaded {len(df)} Q&A pairs from {file_path}")
        return df
    except FileNotFoundError:
        print(f"Error: The file {file_path} was not found.")
        return None
    except Exception as e:
        print(f"An error occurred while loading the data: {e}")
        return None

def prepare_chunks(df):
    """Prepares chunks from the DataFrame."""
    chunks = []
    metadatas = []
    ids = []
    
    for index, row in df.iterrows():
        question = row["Question"]
        answer = str(row["Answer"]) # Ensure answer is treated as a string

        # Split answer into paragraphs based on double newlines
        # If no double newlines, the whole answer is one chunk
        paragraphs = answer.split('\n\n')
        
        for i, paragraph in enumerate(paragraphs):
            paragraph = paragraph.strip() # Remove leading/trailing whitespace
            if not paragraph: # Skip empty paragraphs
                continue

            chunks.append(paragraph)
            # We store the original question as metadata.
            # This isn't just for citations—it's also what will power 
            # the logging and improvement system we outlined in Part 2.
            metadatas.append({
                "source_question": question,
                "part": i + 1, # If an answer was split into multiple paragraphs
                "original_document_index": index # Link back to original row
            })
            ids.append(str(uuid.uuid4())) # Unique ID for each chunk
            
    print(f"Prepared {len(chunks)} chunks from {len(df)} Q&A pairs.")
    return chunks, metadatas, ids

def generate_embeddings(chunks, model_name):
    """Generates embeddings for a list of text chunks."""
    print(f"Loading embedding model: {model_name}...")
    model = SentenceTransformer(model_name)
    print("Generating embeddings... This may take a moment.")
    embeddings = model.encode(chunks, show_progress_bar=True)
    print(f"Generated {len(embeddings)} embeddings.")
    return embeddings

def store_in_chromadb(chunks, embeddings, metadatas, ids, db_path, collection_name):
    """Stores chunks, embeddings, and metadatas in ChromaDB."""
    print(f"Initializing ChromaDB client at {db_path}...")
    client = chromadb.PersistentClient(path=db_path)
    
    print(f"Getting or creating collection: {collection_name}...")
    collection = client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"} # Using cosine similarity
    )
    
    print(f"Adding {len(chunks)} items to the collection...")
    # ChromaDB expects documents, embeddings, metadatas, and ids
    # Ensure embeddings are lists of floats, not numpy arrays if an issue arises
    embeddings_list = [emb.tolist() for emb in embeddings]

    collection.add(
        documents=chunks,
        embeddings=embeddings_list,
        metadatas=metadatas,
        ids=ids
    )
    print(f"Successfully added {collection.count()} items to '{collection_name}'.")

if __name__ == "__main__":
    print("Starting data ingestion process...")
    print("Following the pipeline: Spreadsheet → Chunks → Embeddings → Store")
    
    # 1. Load data
    df = load_data(DATA_PATH)
    
    if df is not None:
        # 2. Prepare chunks
        chunks, metadatas, ids = prepare_chunks(df)
        
        if chunks:
            # 3. Generate embeddings
            embeddings = generate_embeddings(chunks, EMBEDDING_MODEL)
            
            # 4. Store in ChromaDB
            store_in_chromadb(chunks, embeddings, metadatas, ids, CHROMA_DB_PATH, COLLECTION_NAME)
            
            print("Data ingestion process completed successfully!")
            print("Your knowledge base is ready for retrieval!")
        else:
            print("No chunks were prepared. Check your CSV format.")
    else:
        print("Failed to load data. Check your file path and format.")
