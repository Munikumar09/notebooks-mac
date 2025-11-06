import requests
import json

KAFKA_CONNECT_URL = "http://localhost:8083/connectors"

connector_config = {
    "name": "postgres-source",
    "config": {
        "connector.class": "io.debezium.connector.postgresql.PostgresConnector",
        "database.hostname": "db",   # ✅ Use 'db' instead of 'localhost'
        "database.port": "5432",
        "database.user": "testuser",
        "database.password": "testuser123",
        "database.dbname": "testdb",
        "database.server.name": "postgres_server",
        "table.include.list": "public.instrument",
        "plugin.name": "pgoutput",
        "tasks.max": "1",
        "slot.name": "debezium_slot",
        "database.history.kafka.bootstrap.servers": "kafka:9192",
        "database.history.kafka.topic": "dbhistory.instrument",
        "topic.prefix": "postgres_changes"
    }
}

response = requests.post(KAFKA_CONNECT_URL, json=connector_config, headers={"Content-Type": "application/json"})
print(response.status_code)
print(response.text)
