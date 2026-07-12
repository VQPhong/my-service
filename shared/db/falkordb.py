import logging
import time
from typing import Optional

import falkordb

logger = logging.getLogger(__name__)


class FalkorDBConnection:
    def __init__(
        self,
        host: str,
        port: int,
        password: Optional[str] = None,
        graph_name: str = "qi_graph",
        retry_interval: int = 5,
        max_retry_time: int = 30,
    ):
        self.host = host
        self.port = port
        self.password = password
        self.graph_name = graph_name
        self.retry_interval = retry_interval
        self.max_retry_time = max_retry_time

        self._client: Optional[falkordb.FalkorDB] = None

    def connect(self):
        start_time = time.time()

        while True:
            try:
                logger.info(f"Connecting to FalkorDB [{self.host}:{self.port}]...")
                self._client = falkordb.FalkorDB(
                    host=self.host,
                    port=self.port,
                    password=self.password,
                )
                self.ping()
                logger.info(f"Connected to FalkorDB [{self.host}:{self.port}]")
                print(f"Connected to FalkorDB [{self.host}:{self.port}]")
                return

            except Exception as e:
                logger.error(f"Cannot connect to FalkorDB: {e}")

                if time.time() - start_time > self.max_retry_time:
                    raise TimeoutError("FalkorDB connection timeout")

                time.sleep(self.retry_interval)

    def ping(self) -> bool:
        try:
            graph = self._client.select_graph(self.graph_name)
            graph.query("RETURN 1")
            return True
        except Exception as e:
            logger.warning(f"FalkorDB ping failed: {e}")
            return False

    def get_graph(self, name: Optional[str] = None) -> falkordb.Graph:
        if not self._client:
            raise RuntimeError("FalkorDB client not initialized. Call connect() first.")
        return self._client.select_graph(name or self.graph_name)

    def close(self):
        if self._client:
            self._client.connection.close()
            logger.info("FalkorDB connection closed")
