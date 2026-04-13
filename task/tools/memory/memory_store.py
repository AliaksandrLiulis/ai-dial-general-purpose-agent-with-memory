import os
os.environ['OMP_NUM_THREADS'] = '1'

import json
from datetime import datetime, UTC, timedelta
import numpy as np
import faiss
from aidial_client import AsyncDial, ResourceNotFoundError
from sentence_transformers import SentenceTransformer

from task.tools.memory._models import Memory, MemoryData, MemoryCollection


class LongTermMemoryStore:
    """
    Manages long-term memory storage for users.

    Storage format: Single JSON file per user in DIAL bucket
    - File: {user_id}/long-memories.json
    - Caching: In-memory cache with conversation_id as key
    - Deduplication: O(n log n) using FAISS batch search
    """

    DEDUP_INTERVAL_HOURS = 24

    def __init__(self, endpoint: str):
        self.endpoint = endpoint
        self.model = SentenceTransformer('all-MiniLM-L6-v2')
        self._cache: dict[str, MemoryCollection] = {}
        faiss.omp_set_num_threads(1)

    async def _get_memory_file_path(self, dial_client: AsyncDial) -> str:
        """Get the path to the memory file in DIAL bucket."""
        home = await dial_client.my_appdata_home()
        if home is None:
            raise RuntimeError("appdata home is not available")
        rel = (home / "__long-memories" / "data.json").as_posix()
        return f"files/{rel}"

    async def _load_memories(self, api_key: str) -> MemoryCollection:
        dial_client = AsyncDial(
            base_url=self.endpoint,
            api_key=api_key,
            api_version="2025-01-01-preview",
        )
        path = await self._get_memory_file_path(dial_client)
        if path in self._cache:
            return self._cache[path]
        try:
            resp = await dial_client.files.download(path)
            text = resp.get_content().decode("utf-8")
            collection = MemoryCollection.model_validate(json.loads(text))
        except ResourceNotFoundError:
            collection = MemoryCollection(
                memories=[],
                updated_at=datetime.now(UTC),
                last_deduplicated_at=None,
            )
        self._cache[path] = collection
        return collection

    async def _save_memories(self, api_key: str, memories: MemoryCollection):
        """Save memories to DIAL bucket and update cache."""
        dial_client = AsyncDial(
            base_url=self.endpoint,
            api_key=api_key,
            api_version="2025-01-01-preview",
        )
        path = await self._get_memory_file_path(dial_client)
        memories.updated_at = datetime.now(UTC)
        payload = memories.model_dump_json()
        await dial_client.files.upload(url=path, file=payload.encode("utf-8"))
        self._cache[path] = memories

    async def add_memory(self, api_key: str, content: str, importance: float, category: str, topics: list[str]) -> str:
        """Add a new memory to storage."""
        memories = await self._load_memories(api_key)
        vec = self.model.encode([content], convert_to_numpy=True)[0].astype(np.float32).tolist()
        mid = int(datetime.now(UTC).timestamp())
        mem = Memory(
            data=MemoryData(
                id=mid,
                content=content,
                importance=importance,
                category=category,
                topics=topics,
            ),
            embedding=vec,
        )
        memories.memories.append(mem)
        await self._save_memories(api_key, memories)
        return "Memory stored successfully."

    async def search_memories(self, api_key: str, query: str, top_k: int = 5) -> list[MemoryData]:
        """
        Search memories using semantic similarity.

        Returns:
            List of MemoryData objects (without embeddings)
        """
        collection = await self._load_memories(api_key)
        if not collection.memories:
            return []
        if self._needs_deduplication(collection):
            collection = await self._deduplicate_and_save(api_key, collection)
        n = len(collection.memories)
        dim = len(collection.memories[0].embedding)
        mat = np.array([m.embedding for m in collection.memories], dtype=np.float32)
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms = np.where(norms < 1e-12, 1.0, norms)
        mat = mat / norms
        q = self.model.encode([query], convert_to_numpy=True)[0].astype(np.float32)
        qn = float(np.linalg.norm(q))
        if qn > 1e-12:
            q = q / qn
        scores = mat @ q
        k = min(top_k, n)
        idx = np.argsort(-scores)[:k]
        return [collection.memories[int(i)].data for i in idx]

    def _needs_deduplication(self, collection: MemoryCollection) -> bool:
        """Check if deduplication is needed (>24 hours since last deduplication)."""
        if len(collection.memories) <= 10:
            return False
        if collection.last_deduplicated_at is None:
            return True
        return datetime.now(UTC) - collection.last_deduplicated_at > timedelta(hours=self.DEDUP_INTERVAL_HOURS)

    async def _deduplicate_and_save(self, api_key: str, collection: MemoryCollection) -> MemoryCollection:
        """
        Deduplicate memories synchronously and save the result.
        Returns the updated collection.
        """
        collection.memories = self._deduplicate_fast(collection.memories)
        collection.last_deduplicated_at = datetime.now(UTC)
        await self._save_memories(api_key, collection)
        return collection

    def _deduplicate_fast(self, memories: list[Memory]) -> list[Memory]:
        """
        Fast deduplication using FAISS batch search with cosine similarity.

        Strategy:
        - Find k nearest neighbors for each memory using cosine similarity
        - Mark duplicates based on similarity threshold (cosine similarity > 0.75)
        - Keep memory with higher importance
        """
        if len(memories) <= 1:
            return memories
        dim = len(memories[0].embedding)
        mat = np.array([m.embedding for m in memories], dtype=np.float32)
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms = np.where(norms < 1e-12, 1.0, norms)
        mat = mat / norms
        n = mat.shape[0]
        index = faiss.IndexFlatIP(dim)
        index.add(mat)
        k = min(n, 50)
        sims, indices = index.search(mat, k)
        parent = list(range(n))

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a: int, b: int) -> None:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[rb] = ra

        for i in range(n):
            for j_idx in range(k):
                j = int(indices[i, j_idx])
                if i == j:
                    continue
                if float(sims[i, j_idx]) > 0.75:
                    union(i, j)
        groups: dict[int, list[int]] = {}
        for i in range(n):
            r = find(i)
            groups.setdefault(r, []).append(i)
        kept: list[tuple[int, Memory]] = []
        for idxs in groups.values():
            best_idx = max(idxs, key=lambda idx: (memories[idx].data.importance, memories[idx].data.id))
            kept.append((min(idxs), memories[best_idx]))
        kept.sort(key=lambda x: x[0])
        return [m for _, m in kept]

    async def delete_all_memories(self, api_key: str, ) -> str:
        """
        Delete all memories for the user.

        Removes the memory file from DIAL bucket and clears the cache
        for the current conversation.
        """
        dial_client = AsyncDial(
            base_url=self.endpoint,
            api_key=api_key,
            api_version="2025-01-01-preview",
        )
        path = await self._get_memory_file_path(dial_client)
        try:
            await dial_client.files.delete(path)
        except ResourceNotFoundError:
            pass
        self._cache.pop(path, None)
        return "All long-term memories were deleted."
