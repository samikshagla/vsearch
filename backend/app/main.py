import os
import sys

# Ensure Python can read modules from the current directory structure
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from pipeline.video_processor import parse_video_keyframes
from pipeline.embedder import compute_image_embedding, compute_text_embedding
from database.vector_client import qdrant_client_instance, COLLECTION_NAME, catalog_embeddings_to_vector_store

def execute_semantic_video_query(text_query_phrase: str):
    # 1. Translate string arrays to coordinate vector models
    query_vector = compute_text_embedding(text_query_phrase)
    
    # 2. Extract database spatial matches using Cosine Similarity
    search_matches = qdrant_client_instance.search(
        collection_name=COLLECTION_NAME,
        query_vector=query_vector,
        limit=5
    )
    
    print(f"\n--- Top Multi-Modal Vector Match Results for: '{text_query_phrase}' ---")
    for match in search_matches:
        print(f"🎯 Target Visual Verified At: {match.payload['timestamp']} Seconds (Confidence Score: {match.score:.4f})")

if __name__ == "__main__":
    # Standard engineering demonstration workflow execution
    # Provide any sample video clip inside your folder root named 'sample.mp4' to test
    video_filename = "sample.mp4"
    
    if os.path.exists(video_filename):
        print("⚡ Parsing local target media file matrices...")
        parsed_frames = parse_video_keyframes(video_filename)
        
        print(f"🧠 Translating {len(parsed_frames)} frames into multidimensional vector stores...")
        catalog_embeddings_to_vector_store(parsed_frames, compute_image_embedding)
        
        # Test your pipeline with a descriptive query!
        execute_semantic_video_query("a car driving on a road")
    else:
        print("\n==========================================================================")
        print("⚠️  PIPELINE READY: To run a test, place a short video clip named 'sample.mp4'")
        print("   inside this folder and execute: python backend/app/main.py")
        print("==========================================================================")