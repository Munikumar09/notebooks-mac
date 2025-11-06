from kafka import KafkaConsumer
import time
from threading import Thread

GROUP_ID = "stock_group"
NUM_CONSUMERS = 2


def create_and_read_consumer(consumer_id:int):
    print(f"Creating consumer {consumer_id}")
    consumer = KafkaConsumer(
        "test_topic",
        client_id=f"client_{consumer_id}",
        bootstrap_servers=["localhost:9112"],
        auto_offset_reset="earliest",
        group_id=GROUP_ID,
        value_deserializer=lambda x: x.decode("utf-8"),
        key_deserializer=lambda x: x.decode("utf-8"),
    )
    for message in consumer:
        print(f"Received message: {message.key} by consumer {consumer_id} from partition {message.partition}")


def main():
    threads = []
    for i in range(NUM_CONSUMERS):
        thread = Thread(target=create_and_read_consumer, args=(i,))
        thread.start()
        threads.append(thread)
    for thread in threads:
        thread.join()


if __name__ == "__main__":
    main()
