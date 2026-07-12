import logging
import time
from typing import Optional

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams

logger = logging.getLogger(__name__)


class QdrantConnection:
    def __init__(
        self,
        url: str,
        api_key: Optional[str],
        collection_name: str,
        vector_size: int,
        retry_interval: int = 5,
        max_retry_time: int = 30,
    ):
        self.url = url
        self.api_key = api_key
        self.collection_name = collection_name
        self.vector_size = vector_size
        self.retry_interval = retry_interval
        self.max_retry_time = max_retry_time

        self._client: Optional[QdrantClient] = None

    def connect(self):
        start_time = time.time()

        # Step 1 - establish TCP connection + auth check
        while True:
            try:
                logger.info(f"Connecting to Qdrant [{self.url}]...")
                self._client = QdrantClient(url=self.url, api_key=self.api_key)
                self._client.get_collections()
                logger.info(f"Connected to Qdrant [{self.url}]")
                break
            except Exception as e:
                logger.error(f"Cannot connect to Qdrant: {e}")
                if time.time() - start_time > self.max_retry_time:
                    raise TimeoutError(f"Qdrant connection timeout after {self.max_retry_time}s")
                time.sleep(self.retry_interval)

        # Step 2 - ensure collection exists (separate from connection retry)
        self.ensure_collection()

    def ensure_collection(self):
        existing = {c.name for c in self._client.get_collections().collections}
        if self.collection_name not in existing:
            logger.info(
                f"Collection '{self.collection_name}' not found - creating "
                f"(size={self.vector_size}, distance=COSINE)..."
            )
            self._client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(
                    size=self.vector_size,
                    distance=Distance.COSINE,
                ),
            )
            logger.info(f"Collection '{self.collection_name}' created successfully")
        else:
            logger.info(f"Collection '{self.collection_name}' already exists - skipped")

    def get_client(self) -> QdrantClient:
        if not self._client:
            raise RuntimeError("Qdrant client not initialized. Call connect() first.")
        return self._client

    def ping(self) -> bool:
        try:
            self._client.get_collections()
            return True
        except Exception as e:
            logger.warning(f"Qdrant ping failed: {e}")
            return False

    def close(self):
        if self._client:
            self._client.close()
            logger.info("Qdrant connection closed")
