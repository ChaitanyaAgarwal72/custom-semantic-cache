from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import numpy as np
from contextlib import asynccontextmanager

from app.cache import ClusterRoutedSemanticCache
from app.ml_engine import ml_engine

class QueryRequest(BaseModel):
    query: str

semantic_cache = ClusterRoutedSemanticCache(similarity_threshold=0.85, max_size_per_cluster=100)

@asynccontextmanager
async def lifespan(app: FastAPI):
    ml_engine.initialize()
    yield

app = FastAPI(title="Trademarkia Semantic Search System", lifespan=lifespan)

@app.post("/query")
async def process_query(request: QueryRequest):
    """
    Accepts a natural language query, checks the custom semantic cache, 
    and returns the result[cite: 42]. Computes and stores on a miss[cite: 52].
    """
    user_query = request.query
    if not user_query:
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    cleaned_query = ml_engine.clean_text(user_query)
    query_vector = ml_engine.model.encode([cleaned_query], normalize_embeddings=True)[0]
    query_vector_float32 = np.array([query_vector]).astype('float32')

    reduced_vector = ml_engine.pca.transform(query_vector_float32)
    cluster_probs = ml_engine.gmm.predict_proba(reduced_vector)[0]
    dominant_cluster = int(np.argmax(cluster_probs))

    cache_response = semantic_cache.search_cache(query_vector, dominant_cluster)

    if cache_response.get("hit"):
        return {
            "query": user_query,
            "cache_hit": True,
            "matched_query": cache_response["matched_query"],
            "similarity_score": round(cache_response["similarity_score"], 4),
            "result": cache_response["result"],
            "dominant_cluster": dominant_cluster
        }

    distances, indices = ml_engine.index.search(query_vector_float32, k=1)
    best_match_idx = indices[0][0]
    actual_result = ml_engine.doc_store[best_match_idx]["text"]

    semantic_cache.add_to_cache(
        query_vector=query_vector,
        query_text=user_query,
        result=actual_result,
        dominant_cluster=dominant_cluster
    )

    return {
        "query": user_query,
        "cache_hit": False,
        "matched_query": None,
        "similarity_score": None,
        "result": actual_result,
        "dominant_cluster": dominant_cluster
    }

@app.get("/cache/stats")
async def get_cache_stats():
    """
    Returns current cache state[cite: 54].
    """
    stats = semantic_cache.stats
    total = stats["total_entries"]
    hits = stats["hit_count"]
    misses = stats["miss_count"]
    hit_rate = hits / (hits + misses) if (hits + misses) > 0 else 0.0
    
    return {
        "total_entries": total,
        "hit_count": hits,
        "miss_count": misses,
        "hit_rate": round(hit_rate, 3)
    }

@app.delete("/cache")
async def flush_cache():
    """
    Flushes the cache entirely and resets all stats[cite: 63].
    """
    semantic_cache.store.clear()
    semantic_cache.stats = {"total_entries": 0, "hit_count": 0, "miss_count": 0}
    return {"message": "Cache successfully flushed and stats reset."}