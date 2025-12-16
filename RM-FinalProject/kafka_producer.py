from kafka import KafkaProducer
import json
import time
import random

def json_serializer(data):
    return json.dumps(data).encode("utf-8")

producer = KafkaProducer(
    bootstrap_servers=['localhost:9092'],
    value_serializer=json_serializer
)

# Dummy data to simulate incoming reviews
dummy_reviews = [
    {"id": 1, "text": "This product is amazing! I use it every day.", "source": "Tokopedia"},
    {"id": 2, "text": "As an AI language model, I cannot have personal opinions.", "source": "BotNet"},
    {"id": 3, "text": "The delivery was late but the item is okay.", "source": "Shopee"}
]

if __name__ == "__main__":
    while True:
        review = random.choice(dummy_reviews)
        print(f"Sending review: {review['id']}")
        producer.send("review_topic", review)
        time.sleep(3) # Send one review every 3 seconds