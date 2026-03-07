from collections import OrderedDict
import numpy as np
from typing import Dict, Any

class ClusterRoutedSemanticCache:
    def __init__(self, similarity_threshold: float = 0.85, max_size_per_cluster: int = 100):
        
        self.threshold = similarity_threshold
        self.max_size = max_size_per_cluster
        
        self.store: Dict[int, OrderedDict[str, Dict[str, Any]]] = {}
        
        self.stats = {
            "total_entries": 0,
            "hit_count": 0,
            "miss_count": 0
        }

    def _cosine_similarity(self, vec1: np.ndarray, vec2: np.ndarray) -> float:
        return float(np.dot(vec1, vec2))

    def search_cache(self, query_vector: np.ndarray, dominant_cluster: int) -> dict:
        if dominant_cluster not in self.store or not self.store[dominant_cluster]:
            self.stats["miss_count"] += 1
            return {"hit": False}

        cluster_cache = self.store[dominant_cluster]
        best_score = -1.0
        best_match_key = None

        for q_text, entry in cluster_cache.items():
            score = self._cosine_similarity(query_vector, entry["vector"])
            if score > best_score:
                best_score = score
                best_match_key = q_text

        if best_score >= self.threshold:
            self.stats["hit_count"] += 1
            cluster_cache.move_to_end(best_match_key)
            return {
                "hit": True,
                "matched_query": best_match_key,
                "similarity_score": best_score,
                "result": cluster_cache[best_match_key]["result"]
            }
        
        self.stats["miss_count"] += 1
        return {"hit": False}

    def add_to_cache(self, query_vector: np.ndarray, query_text: str, result: str, dominant_cluster: int):
        if dominant_cluster not in self.store:
            self.store[dominant_cluster] = OrderedDict()
            
        cluster_cache = self.store[dominant_cluster]

        if len(cluster_cache) >= self.max_size:
            cluster_cache.popitem(last=False)
            self.stats["total_entries"] -= 1
            
        cluster_cache[query_text] = {
            "vector": query_vector,
            "result": result
        }
        self.stats["total_entries"] += 1