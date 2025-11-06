from kafka import KafkaProducer

producer = KafkaProducer(bootstrap_servers='localhost:9092')

# Send a message to the topic 'my-topic'
for i in range(10):
    message = 'Hello, Kafka from Python! ' + str(i)
    producer.send('muni', message.encode('utf-8'))
    producer.flush()
    
