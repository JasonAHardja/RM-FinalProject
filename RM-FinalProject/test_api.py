# test_api.py
"""
Quick test script to verify the API is working
"""

import requests
import json

API_URL = "http://localhost:8000"

def test_api():
    print("="*60)
    print("Testing AI Review Detection API")
    print("="*60)
    
    # Test 1: Health check
    print("\n1. Testing health endpoint...")
    try:
        response = requests.get(f"{API_URL}/health")
        print(f"   Status: {response.json()}")
    except Exception as e:
        print(f"   Error: {e}")
        print("   Make sure API is running: python api.py")
        return
    
    # Test 2: Single prediction - Human review
    print("\n2. Testing human review...")
    human_review = {
        "text": "OMG I love this product!!! Best purchase ever! 😊"
    }
    
    try:
        response = requests.post(f"{API_URL}/predict", json=human_review)
        result = response.json()
        print(f"   Text: {result['text']}")
        print(f"   Prediction: {result['prediction']}")
        print(f"   Confidence: {result['confidence']:.2%}")
    except Exception as e:
        print(f"   Error: {e}")
    
    # Test 3: Single prediction - AI review
    print("\n3. Testing AI review...")
    ai_review = {
        "text": "This product demonstrates exceptional quality and value for consumers seeking reliable solutions."
    }
    
    try:
        response = requests.post(f"{API_URL}/predict", json=ai_review)
        result = response.json()
        print(f"   Text: {result['text'][:50]}...")
        print(f"   Prediction: {result['prediction']}")
        print(f"   Confidence: {result['confidence']:.2%}")
    except Exception as e:
        print(f"   Error: {e}")
    
    # Test 4: Batch prediction
    print("\n4. Testing batch prediction...")
    batch = {
        "reviews": [
            "Terrible quality! Very disappointed :(",
            "This item provides adequate functionality.",
            "Love it!!! Highly recommend!",
            "The product meets industry standards.",
            "Amazing! My kids are so happy!"
        ]
    }
    
    try:
        response = requests.post(f"{API_URL}/predict/batch", json=batch)
        result = response.json()
        print(f"   Total reviews: {result['total']}")
        print(f"   Human: {result['human_count']}")
        print(f"   AI: {result['ai_count']}")
        print("\n   Results:")
        for i, pred in enumerate(result['predictions'], 1):
            print(f"   {i}. {pred['prediction']} ({pred['confidence']:.2%}) - {pred['text'][:40]}...")
    except Exception as e:
        print(f"   Error: {e}")
    
    print("\n" + "="*60)
    print("Testing complete!")
    print("="*60)

if __name__ == "__main__":
    test_api()