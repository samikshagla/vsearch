from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance, PointStruct

# Boot up a local operational vector search space inside tracking memory metrics
qdrant_client_instance = QdrantClient(":memory:")
COLLECTION_NAME = "video_search_index"

# Formulate database table parameters. CLIP-ViT-B/32 targets 512 dimensions.
qdrant_client_instance.create_collection(
    collection_name=COLLECTION_NAME,
    vectors_config=VectorParams(size=512, distance=Distance.COSINE)
)

def catalog_embeddings_to_vector_store(extracted_frames: list, embedding_generator_func):
    insertion_points = []
    for sequence_id, dataset_item in enumerate(extracted_frames):
        vector_data = embedding_generator_func(dataset_item["image"])
        
        # Package raw coordinates alongside payload reference tracking values
        point_record = PointStruct(
            id=sequence_id,
            vector=vector_data,
            payload={"timestamp": dataset_item["timestamp"]}
        )
        insertion_points.append(point_record)
        
    # Batch upload points directly to Qdrant target structures
    qdrant_client_instance.upsert(collection_name=COLLECTION_NAME, points=insertion_points)