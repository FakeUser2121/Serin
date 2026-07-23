"""Advanced memory search endpoints with point-system scoring breakdown."""
from __future__ import annotations

from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel


class AdvancedSearchRequest(BaseModel):
    """Advanced search with full scoring breakdown."""
    query: str
    user_id: str | None = None
    channel_id: str | None = None
    limit: int = 10
    include_scores: bool = True
    min_importance: float = 0.0
    time_decay_days: int = 60


class FactSearchRequest(BaseModel):
    """Search facts with filters."""
    query: str
    category: str | None = None
    min_confidence: float = 0.5
    limit: int = 20


class BeliefSearchRequest(BaseModel):
    """Search beliefs with state filter."""
    query: str
    state: str | None = None  # PENDING, SUPPORTED, CONTESTED, SUPERSEDED, UNKNOWN
    min_confidence: float = 0.3
    limit: int = 20


def register_memory_routes(app: FastAPI, bot_state: dict[str, Any], broadcast_func: Any) -> None:
    """Register advanced memory routes."""
    
    @app.post("/api/memory/search/advanced")
    async def search_memories_advanced(request: AdvancedSearchRequest) -> dict[str, Any]:
        """
        Advanced memory search with full scoring breakdown.
        
        Returns each result with:
        - vector_score: Cosine similarity from Qdrant
        - bm25_score: Keyword match score from SQLite FTS
        - rrf_score: Reciprocal Rank Fusion combined score
        - temporal_score: Time decay factor
        - importance_score: Stored importance value
        - final_score: Weighted combination
        """
        try:
            memory_system = bot_state.get("memory_system")
            if not memory_system:
                raise HTTPException(status_code=500, detail="Memory system not initialized")
            
            # Perform hybrid search
            filters = {}
            if request.channel_id:
                filters["channel_id"] = request.channel_id
            
            results = memory_system.search_hybrid(
                request.query,
                request.user_id,
                request.limit,
                **filters
            )
            
            # Enhance with scoring breakdown if available
            enhanced_results = []
            for result in results:
                enhanced = {
                    "id": result.get("id"),
                    "content": result.get("content", ""),
                    "person_display": result.get("person_display"),
                    "timestamp": result.get("timestamp"),
                    "importance": result.get("importance", 0.5),
                    "memory_type": result.get("memory_type"),
                    "channel_id": result.get("channel_id"),
                }
                
                if request.include_scores:
                    # Add scoring breakdown if available in result
                    enhanced["scores"] = {
                        "vector": result.get("vector_score", 0.0),
                        "bm25": result.get("bm25_score", 0.0),
                        "rrf": result.get("rrf_score", 0.0),
                        "temporal": result.get("temporal_score", 1.0),
                        "importance": result.get("importance", 0.5),
                        "final": result.get("score", 0.0),
                    }
                
                # Filter by minimum importance
                if enhanced["importance"] >= request.min_importance:
                    enhanced_results.append(enhanced)
            
            return {
                "query": request.query,
                "total_results": len(enhanced_results),
                "limit": request.limit,
                "results": enhanced_results[:request.limit],
            }
            
        except HTTPException:
            raise
        except Exception as e:
            from serin.d1_3_state_core.d2_5_core_logger import logger
            logger.error(f"Error in advanced memory search: {e}")
            raise HTTPException(status_code=500, detail=str(e))
    
    
    @app.post("/api/memory/facts/search")
    async def search_facts(request: FactSearchRequest) -> dict[str, Any]:
        """Search fact store with category and confidence filters."""
        try:
            memory_system = bot_state.get("memory_system")
            if not memory_system:
                raise HTTPException(status_code=500, detail="Memory system not initialized")
            
            if not hasattr(memory_system, "fact_store"):
                raise HTTPException(status_code=501, detail="Fact store not available")
            
            facts = memory_system.fact_store.search_facts(
                query=request.query,
                category=request.category,
                min_confidence=request.min_confidence,
                limit=request.limit
            )
            
            return {
                "query": request.query,
                "category_filter": request.category,
                "min_confidence": request.min_confidence,
                "total_results": len(facts),
                "facts": [
                    {
                        "id": f.get("id"),
                        "content": f.get("content", ""),
                        "category": f.get("category"),
                        "confidence": f.get("confidence", 0.0),
                        "source_type": f.get("source_type"),
                        "timestamp": f.get("timestamp"),
                        "is_active": f.get("is_active", True),
                    }
                    for f in facts
                ],
            }
            
        except HTTPException:
            raise
        except Exception as e:
            from serin.d1_3_state_core.d2_5_core_logger import logger
            logger.error(f"Error searching facts: {e}")
            raise HTTPException(status_code=500, detail=str(e))
    
    
    @app.get("/api/memory/facts/stats")
    async def get_facts_stats() -> dict[str, Any]:
        """Get fact distribution statistics."""
        try:
            memory_system = bot_state.get("memory_system")
            if not memory_system or not hasattr(memory_system, "fact_store"):
                return {"total_facts": 0, "by_category": {}, "by_source": {}}
            
            stats = memory_system.fact_store.get_stats()
            
            return {
                "total_facts": stats.get("total", 0),
                "active_facts": stats.get("active", 0),
                "by_category": stats.get("by_category", {}),
                "by_source_type": stats.get("by_source_type", {}),
                "avg_confidence": stats.get("avg_confidence", 0.0),
            }
            
        except Exception as e:
            from serin.d1_3_state_core.d2_5_core_logger import logger
            logger.error(f"Error getting fact stats: {e}")
            return {"error": str(e), "total_facts": 0}
    
    
    @app.post("/api/memory/beliefs/search")
    async def search_beliefs(request: BeliefSearchRequest) -> dict[str, Any]:
        """Search belief store with state machine filter."""
        try:
            memory_system = bot_state.get("memory_system")
            if not memory_system:
                raise HTTPException(status_code=500, detail="Memory system not initialized")
            
            if not hasattr(memory_system, "belief_store"):
                raise HTTPException(status_code=501, detail="Belief store not available")
            
            beliefs = memory_system.belief_store.search_beliefs(
                query=request.query,
                state=request.state,
                min_confidence=request.min_confidence,
                limit=request.limit
            )
            
            return {
                "query": request.query,
                "state_filter": request.state,
                "min_confidence": request.min_confidence,
                "total_results": len(beliefs),
                "beliefs": [
                    {
                        "id": b.get("id"),
                        "content": b.get("content", ""),
                        "category": b.get("category"),
                        "confidence": b.get("confidence", 0.0),
                        "state": b.get("state"),
                        "evidence_count": b.get("evidence_count", 0),
                        "claim_count": b.get("claim_count", 0),
                        "timestamp": b.get("timestamp"),
                        "is_active": b.get("is_active", True),
                    }
                    for b in beliefs
                ],
            }
            
        except HTTPException:
            raise
        except Exception as e:
            from serin.d1_3_state_core.d2_5_core_logger import logger
            logger.error(f"Error searching beliefs: {e}")
            raise HTTPException(status_code=500, detail=str(e))
    
    
    @app.get("/api/memory/beliefs/stats")
    async def get_beliefs_stats() -> dict[str, Any]:
        """Get belief distribution statistics."""
        try:
            memory_system = bot_state.get("memory_system")
            if not memory_system or not hasattr(memory_system, "belief_store"):
                return {"total_beliefs": 0, "by_state": {}, "by_category": {}}
            
            stats = memory_system.belief_store.get_stats()
            
            return {
                "total_beliefs": stats.get("total", 0),
                "active_beliefs": stats.get("active", 0),
                "by_state": stats.get("by_state", {}),
                "by_category": stats.get("by_category", {}),
                "avg_confidence": stats.get("avg_confidence", 0.0),
            }
            
        except Exception as e:
            from serin.d1_3_state_core.d2_5_core_logger import logger
            logger.error(f"Error getting belief stats: {e}")
            return {"error": str(e), "total_beliefs": 0}
    
    
    @app.get("/api/memory/distribution")
    async def get_memory_distribution() -> dict[str, Any]:
        """Get memory count by type from Qdrant."""
        try:
            memory_system = bot_state.get("memory_system")
            if not memory_system:
                return {"total_memories": 0, "by_type": {}}
            
            # Get distribution from Qdrant
            if hasattr(memory_system, "qdrant_client") and memory_system.qdrant_client:
                try:
                    collection_info = memory_system.qdrant_client.get_collection("memories")
                    total = collection_info.points_count
                    
                    # Get type distribution via filtered counts
                    by_type = {}
                    for mem_type in ["user_message", "bot_response", "summary", "voice", "episode"]:
                        try:
                            count_result = memory_system.qdrant_client.count(
                                collection_name="memories",
                                count_filter={"must": [{"key": "memory_type", "match": {"value": mem_type}}]}
                            )
                            by_type[mem_type] = count_result.count
                        except Exception:
                            by_type[mem_type] = 0
                    
                    return {
                        "total_memories": total,
                        "by_type": by_type,
                        "qdrant_available": True,
                    }
                except Exception as e:
                    return {
                        "total_memories": 0,
                        "by_type": {},
                        "qdrant_available": True,
                        "error": str(e),
                    }
            
            return {"total_memories": 0, "by_type": {}, "qdrant_available": False}
            
        except Exception as e:
            from serin.d1_3_state_core.d2_5_core_logger import logger
            logger.error(f"Error getting memory distribution: {e}")
            return {"error": str(e), "total_memories": 0}
    
    
    @app.post("/api/memory/add")
    async def add_memory(request: dict[str, Any]) -> dict[str, Any]:
        """Manually add a memory."""
        try:
            memory_system = bot_state.get("memory_system")
            if not memory_system:
                raise HTTPException(status_code=500, detail="Memory system not initialized")
            
            content = request.get("content")
            if not content:
                raise HTTPException(status_code=400, detail="Content required")
            
            memory_id = memory_system.add_memory_enhanced(
                content=content,
                user_id=request.get("user_id", "manual"),
                username=request.get("username", "Admin"),
                channel_id=request.get("channel_id"),
                importance=request.get("importance", 0.5),
                memory_type=request.get("memory_type", "manual"),
            )
            
            return {
                "success": True,
                "memory_id": memory_id,
                "content_preview": content[:100] + "..." if len(content) > 100 else content,
            }
            
        except HTTPException:
            raise
        except Exception as e:
            from serin.d1_3_state_core.d2_5_core_logger import logger
            logger.error(f"Error adding memory: {e}")
            raise HTTPException(status_code=500, detail=str(e))
    
    
    @app.post("/api/memory/cleanup")
    async def cleanup_memories(request: dict[str, Any]) -> dict[str, Any]:
        """Purge old memories based on criteria."""
        try:
            memory_system = bot_state.get("memory_system")
            if not memory_system:
                raise HTTPException(status_code=500, detail="Memory system not initialized")
            
            days_old = request.get("days_old", 90)
            min_importance = request.get("min_importance", 0.3)
            
            if hasattr(memory_system, "cleanup_old_memories"):
                cleaned = memory_system.cleanup_old_memories(days_old, min_importance)
            else:
                cleaned = 0
            
            return {
                "success": True,
                "cleaned_count": cleaned,
                "criteria": {
                    "days_old": days_old,
                    "min_importance": min_importance,
                },
            }
            
        except HTTPException:
            raise
        except Exception as e:
            from serin.d1_3_state_core.d2_5_core_logger import logger
            logger.error(f"Error cleaning memories: {e}")
            raise HTTPException(status_code=500, detail=str(e))
