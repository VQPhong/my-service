import os

import pyodbc

# Set SSMS_CONNECTION_STRING in .env or environment variables
# Format: "DRIVER={ODBC Driver 17 for SQL Server};SERVER=<host>;DATABASE=<db>;UID=<user>;PWD=<password>;TrustServerCertificate=Yes;Connection Timeout=10;"
SSMS_CONNECTION_STRING = os.getenv("SSMS_CONNECTION_STRING", "")


def get_connection() -> pyodbc.Connection:
    if not SSMS_CONNECTION_STRING:
        raise RuntimeError("SSMS_CONNECTION_STRING environment variable is not set")
    return pyodbc.connect(SSMS_CONNECTION_STRING)
