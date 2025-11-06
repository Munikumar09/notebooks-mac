

# subscriber.py
import redis

def start_subscriber():
    r = redis.Redis(host='localhost', port=6379, decode_responses=True)
    pubsub = r.pubsub()

    # Subscribe to one or more channels
    pubsub.subscribe('stock:KAYA_NSE')

    print("Subscribed to 'stock:KAYA_NSE'. Waiting for messages...")

    # Listen for new messages
    for message in pubsub.listen():
        if message['type'] == 'message':
            print(f"[{message['channel']}] {message['data']}")

if __name__ == "__main__":
    start_subscriber()