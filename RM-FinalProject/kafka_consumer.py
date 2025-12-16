from kafka import KafkaConsumer
import json
import torch
from transformers import BertTokenizer, BertForSequenceClassification

# Load Model Globally (Efficiency)
print("Loading AI Model...")
model_path = "./saved_model" # Path created by train_bert.py
tokenizer = BertTokenizer.from_pretrained(model_path)
model = BertForSequenceClassification.from_pretrained(model_path)
model.eval()

def predict(text):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=128)
    with torch.no_grad():
        outputs = model(**inputs)
    logits = outputs.logits
    prediction = torch.argmax(logits, dim=-1).item()
    return "AI-Generated" if prediction == 1 else "Human-Written"

consumer = KafkaConsumer(
    "review_topic",
    bootstrap_servers=['localhost:9092'],
    auto_offset_reset='latest',
    value_deserializer=lambda x: json.loads(x.decode('utf-8'))
)

print("Listening for reviews...")
for message in consumer:
    review_data = message.value
    text = review_data['text']
    
    # AI Detection
    result = predict(text)
    
    print(f"Review ID: {review_data['id']} | Detected: {result}")
    # Here you could save the result to a database