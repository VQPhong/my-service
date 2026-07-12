import logging
import time
from typing import Optional

from neo4j import GraphDatabase, Driver
from neo4j.exceptions import ServiceUnavailable

logger = logging.getLogger(__name__)


class Neo4jConnection:
    def __init__(
        self,
        uri: str,
        username: str,
        password: str,
        database: str = "neo4j",
        retry_interval: int = 20,
        max_retry_time: int = 15,
    ):
        self.uri = uri
        self.username = username
        self.password = password
        self.database = database
        self.retry_interval = retry_interval
        self.max_retry_time = max_retry_time

        self.driver: Optional[Driver] = None

    def connect(self):
        start_time = time.time()

        while True:
            try:
                logger.info(f"Connecting to Neo4j [{self.database}]...")
                self.driver = GraphDatabase.driver(
                    self.uri,
                    auth=(self.username, self.password),
                )

                # health check
                with self.driver.session(database=self.database) as session:
                    session.run("RETURN 1")

                logger.info(f"Connected to Neo4j [{self.database}]")
                print(f"Connected to Neo4j [{self.database}]")
                return

            except ServiceUnavailable:
                logger.error("Cannot connect to Neo4j")

                if time.time() - start_time > self.max_retry_time:
                    raise TimeoutError("Neo4j connection timeout")

                time.sleep(self.retry_interval)

    def get_driver(self) -> Driver:
        if not self.driver:
            raise RuntimeError("Neo4j driver not initialized")
        return self.driver

    def close(self):
        if self.driver:
            self.driver.close()
            logger.info(f"Neo4j [{self.database}] connection closed")