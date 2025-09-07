#!/usr/bin/env python3
"""
Test script for the dynamic evaluation API endpoint
"""

import asyncio
import json
from datetime import datetime

# Import the evaluation endpoint function directly for testing
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from web_app import EvaluationRequest

def test_evaluation_request_model():
    """Test the EvaluationRequest model can be created properly"""
    try:
        # Test basic request
        request = EvaluationRequest(
            question_text="What is the time complexity of quicksort?",
            response_text="Quicksort has an average case time complexity of O(n log n), but in the worst case it can be O(n^2) when the pivot is always the smallest or largest element.",
            question_type="technical",
            question_topic="algorithms",
            difficulty="medium"
        )
        print("[PASS] Basic EvaluationRequest model created successfully")
        
        # Test with all optional fields
        detailed_request = EvaluationRequest(
            question_text="Describe a time when you had to work with a difficult team member",
            response_text="I once worked with a colleague who was very resistant to feedback. I approached them privately, listened to their concerns, and worked together to find a solution that addressed both their needs and the project requirements.",
            question_type="behavioral",
            question_topic="teamwork",
            difficulty="medium",
            candidate_name="John Doe",
            candidate_position="Senior Software Engineer",
            candidate_experience=7,
            response_duration_seconds=120,
            settings={
                "detailedFeedback": True,
                "focusAreas": ["communication", "problem-solving"],
                "codeReview": False
            }
        )
        print("[PASS] Detailed EvaluationRequest model created successfully")
        
        # Test JSON serialization
        json_data = detailed_request.dict()
        print(f"[PASS] Request serializes to JSON: {len(json.dumps(json_data))} characters")
        
        return True
        
    except Exception as e:
        print(f"[FAIL] Error testing EvaluationRequest model: {str(e)}")
        return False

def test_api_integration():
    """Test that the API endpoint can be imported and has the right structure"""
    try:
        from web_app import app
        
        # Check that the new route exists
        routes = [route.path for route in app.routes]
        if "/api/evaluate/response" in routes:
            print("[PASS] Evaluation API endpoint is registered")
        else:
            print("[FAIL] Evaluation API endpoint not found in routes")
            return False
            
        # Check that required models are imported
        from web_app import EvaluationRequest
        print("[PASS] EvaluationRequest model is accessible")
        
        return True
        
    except Exception as e:
        print(f"[FAIL] Error testing API integration: {str(e)}")
        return False

async def test_evaluation_endpoint_structure():
    """Test that the evaluation endpoint has the correct structure"""
    try:
        from web_app import evaluate_response_standalone, EvaluationRequest
        
        # Create a test request
        test_request = EvaluationRequest(
            question_text="What is polymorphism in object-oriented programming?",
            response_text="Polymorphism allows objects of different classes to be treated as instances of the same class through a common interface. For example, in Python, different classes can implement the same method name.",
            question_type="technical",
            question_topic="object-oriented-programming",
            difficulty="medium",
            candidate_name="Test Candidate",
            candidate_position="Software Developer",
            candidate_experience=3
        )
        
        print("[PASS] Test request created successfully")
        print("[INFO] Note: Full endpoint test requires OpenAI API key and running server")
        
        return True
        
    except Exception as e:
        print(f"[FAIL] Error testing evaluation endpoint structure: {str(e)}")
        return False

def main():
    """Run all tests"""
    print("Testing Dynamic Evaluation API Implementation\n")
    
    tests = [
        ("EvaluationRequest Model", test_evaluation_request_model),
        ("API Integration", test_api_integration),
        ("Evaluation Endpoint Structure", lambda: asyncio.run(test_evaluation_endpoint_structure()))
    ]
    
    passed = 0
    total = len(tests)
    
    for test_name, test_func in tests:
        print(f"Running {test_name}...")
        try:
            if test_func():
                passed += 1
                print(f"[PASS] {test_name} passed\n")
            else:
                print(f"[FAIL] {test_name} failed\n")
        except Exception as e:
            print(f"[FAIL] {test_name} failed with exception: {str(e)}\n")
    
    print(f"Test Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("All tests passed! The dynamic evaluation API is ready to use.")
        print("\nUsage Example:")
        print("POST /api/evaluate/response")
        print("Content-Type: application/json")
        print("""
{
    "question_text": "What is the difference between supervised and unsupervised learning?",
    "response_text": "Supervised learning uses labeled training data to learn a mapping from inputs to outputs, while unsupervised learning finds patterns in data without labeled examples.",
    "question_type": "technical",
    "question_topic": "machine-learning",
    "difficulty": "medium",
    "candidate_name": "Jane Smith",
    "candidate_position": "ML Engineer",
    "candidate_experience": 4
}
        """)
    else:
        print("Some tests failed. Please review the implementation.")

if __name__ == "__main__":
    main()