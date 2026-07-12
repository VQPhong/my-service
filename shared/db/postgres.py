import logging
import time
from contextlib import contextmanager
from typing import Optional

import psycopg2
from psycopg2 import OperationalError
from psycopg2.pool import ThreadedConnectionPool

logger = logging.getLogger(__name__)


class PostgresConnection:
    def __init__(
        self,
        host: str,
        port: int,
        user: str,
        password: str,
        database: str,
        min_conn: int = 1,
        max_conn: int = 10,
        retry_interval: int = 5,
        max_retry_time: int = 30,
    ):
        self.host = host
        self.port = port
        self.user = user
        self.password = password
        self.database = database
        self.min_conn = min_conn
        self.max_conn = max_conn
        self.retry_interval = retry_interval
        self.max_retry_time = max_retry_time

        self._pool: Optional[ThreadedConnectionPool] = None

    @property
    def _dsn(self) -> str:
        return (
            f"host={self.host} port={self.port} "
            f"dbname={self.database} user={self.user} password={self.password}"
        )

    def connect(self):
        start_time = time.time()

        while True:
            try:
                logger.info(f"Connecting to PostgreSQL [{self.host}:{self.port}/{self.database}]...")
                self._pool = ThreadedConnectionPool(self.min_conn, self.max_conn, self._dsn)
                self.ping()
                logger.info(f"Connected to PostgreSQL [{self.host}:{self.port}/{self.database}]")
                print(f"Connected to PostgreSQL [{self.host}:{self.port}/{self.database}]")
                return

            except OperationalError as e:
                logger.error(f"Cannot connect to PostgreSQL: {e}")

                if time.time() - start_time > self.max_retry_time:
                    raise TimeoutError("PostgreSQL connection timeout")

                time.sleep(self.retry_interval)

    def ping(self) -> bool:
        conn = self._pool.getconn()
        try:
            with conn.cursor() as cur:
                cur.execute("SELECT 1")
            return True
        except Exception as e:
            logger.warning(f"PostgreSQL ping failed: {e}")
            return False
        finally:
            self._pool.putconn(conn)

    @contextmanager
    def get_conn(self):
        if not self._pool:
            raise RuntimeError("PostgreSQL pool not initialized. Call connect() first.")
        conn = self._pool.getconn()
        try:
            yield conn
        finally:
            self._pool.putconn(conn)

    def close(self):
        if self._pool:
            self._pool.closeall()
            logger.info("PostgreSQL connection pool closed")
