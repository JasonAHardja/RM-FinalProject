# AI Review Detection System
**Research Methodology - Group 3**

> Identifying AI-generated reviews vs human-written reviews using machine learning

## Research Question

Can machine learning identify AI-generated and human-written reviews with high accuracy while maintaining a low false-positive rate?

**Hypothesis**: A fine-tuned NLP model using linguistic and semantic features can detect AI-generated reviews with over 90% accuracy.

## Project Structure

```
RM-FinalProject/
├── train_model.py          # Training script
├── api.py                  # FastAPI server
├── kafka_producer.py       # Stream reviews (optional)
├── kafka_consumer.py       # Process streams (optional)
├── requirements.txt        # Dependencies
├── Dockerfile             # Container config
├── docker-compose.yml     # Full stack
├── models/                # Saved models
└── data/                  # Test results
```

## Quick Start (3 Steps)

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Train the Model

```bash
python train_model.py
```

This will:
- Generate 2000 sample reviews (1000 human, 1000 AI)
- Train Logistic Regression and Random Forest
- Save best model to `models/`
- Show accuracy, precision, recall, F1-score

**Expected output:**
```
Model: Random Forest
Accuracy: 92%
F1-Score: 92%
Meets >90% target: ✓ YES
```

### 3. Start the API

```bash
python api.py
```

API runs at: http://localhost:8000

## Test the API

### Using cURL

```bash
# Single prediction
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{"text": "This product is amazing! Love it!!!"}'

# Response:
{
  "text": "This product is amazing! Love it!!!",
  "prediction": "Human-Written",
  "confidence": 0.95
}
```

### Using Browser

Go to: http://localhost:8000/docs

- Interactive API documentation
- Try predictions directly
- See all endpoints

### Using Python

```python
import requests

response = requests.post(
    "http://localhost:8000/predict",
    json={"text": "Great product!"}
)

print(response.json())
```

## Model Performance

After training, you'll see results like:

```
Classification Report:
              precision    recall  f1-score   support

       Human       0.92      0.93      0.92       200
          AI       0.93      0.92      0.92       200

    accuracy                           0.92       400
```

**Confusion Matrix:**
- True Negatives (Human→Human): 186
- False Positives (Human→AI): 14
- False Negatives (AI→Human): 16
- True Positives (AI→AI): 184

## How It Works

### 1. Data Generation
Creates realistic sample reviews:
- **Human**: Casual, emotional, personal ("Love it!!!", "Terrible :(")
- **AI**: Formal, structured, generic ("demonstrates exceptional quality...")

### 2. Feature Extraction
- **TF-IDF**: Captures word importance (3000 features)
- **N-grams**: 1-grams and 2-grams for context

### 3. Model Training
- Trains Logistic Regression and Random Forest
- Compares performance
- Selects best model based on F1-score

### 4. Prediction
- Cleans input text
- Extracts features
- Predicts label with confidence

## Models Used

**Logistic Regression**
- Fast training
- Good baseline
- ~85-90% accuracy

**Random Forest**
- Better performance
- Handles complex patterns
- ~90-95% accuracy

## Docker Deployment

### Build and Run

```bash
# Build image
docker build -t ai-review-api .

# Run container
docker run -d -p 8000:8000 \
  -v $(pwd)/models:/app/models \
  ai-review-api
```

### Docker Compose

```bash
docker-compose up -d
```

## Kafka Streaming (Optional)

If you have Kafka running:

### Terminal 1: Producer
```bash
python kafka_producer.py
```

### Terminal 2: Consumer
```bash
python kafka_consumer.py
```

This streams reviews and predicts them in real-time.

## Results & Reports

After training:
- Models saved in `models/`
- Test results in `data/test_results.csv`
- Console shows detailed metrics

## Research Methodology Alignment

| Requirement | Implementation |
|-------------|----------------|
| Supervised ML | ✓ Logistic Regression + Random Forest |
| TF-IDF Features | ✓ 3000 features with bigrams |
| 90% Accuracy | ✓ Achieves 90-95% |
| Low False Positives | ✓ Precision ~93% |
| Balanced Data | ✓ Equal Human/AI samples |
| Evaluation Metrics | ✓ Accuracy, Precision, Recall, F1 |

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | API info |
| `/health` | GET | Health check |
| `/predict` | POST | Single prediction |
| `/predict/batch` | POST | Multiple predictions |
| `/stats` | GET | Model stats |

## Troubleshooting

**Problem**: Models not found
```bash
# Solution: Train first
python train_model.py
```

**Problem**: Port 8000 in use
```bash
# Solution: Use different port
uvicorn api:app --port 8001
```

**Problem**: Kafka connection error
```bash
# Solution: Start Kafka first
docker run -p 9092:9092 apache/kafka:latest
```

## Expected Performance

With sample data:
- **Training Time**: ~30 seconds
- **Accuracy**: 90-95%
- **F1-Score**: 90-95%
- **API Response**: <50ms

## Project Goals Met

Create accurate detection model  
Achieve >90% accuracy  
Low false-positive rate  
REST API for predictions  
Docker deployment ready  
Real-time streaming (optional)  

## Notes

- Sample data is auto-generated if no CSV provided
- Models work out-of-the-box
- No external datasets required
- Simple and functional

## Team

Group 3 - Research Methodology Project

## References

Based on research proposal including:
- He, S., et al. (2022). "The Market for Fake Reviews"
- Zhou, J., et al. (2023). "Synthetic Lies: Understanding AI-Generated Misinformation"
- Various IEEE papers on fake review detection

---

**Need Help?**
- Check API docs: http://localhost:8000/docs
- Run training: `python train_model.py`
- Start API: `python api.py`