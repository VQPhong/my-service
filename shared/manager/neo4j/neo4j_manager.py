import logging
from typing import Dict

from shared.db.neo4j import Neo4jConnection

logger = logging.getLogger(__name__)


class Neo4jManager:
    def __init__(self):
        self.connections: Dict[str, Neo4jConnection] = {}

    def register(
        self,
        name: str,
        uri: str,
        username: str,
        password: str,
        database: str = "neo4j",
        retry_interval: int = 5,
        max_retry_time: int = 60,
    ):
        logger.info(f"Registering Neo4j connection: {name}")

        conn = Neo4jConnection(
            uri=uri,
            username=username,
            password=password,
            database=database,
            retry_interval=retry_interval,
            max_retry_time=max_retry_time,
        )

        self.connections[name] = conn

    def connect_all(self):
        for name, conn in self.connections.items():
            logger.info(f"Connecting Neo4j [{name}]")
            conn.connect()

    def get_driver(self, name: str):
        if name not in self.connections:
            raise KeyError(f"Neo4j connection '{name}' not found")
        return self.connections[name].get_driver()

    def close_all(self):
        for name, conn in self.connections.items():
            logger.info(f"Closing Neo4j [{name}]")
            conn.close()


neo4j_manager = Neo4jManager()