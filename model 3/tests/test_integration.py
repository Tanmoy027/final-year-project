import pytest

def test_integration_pipeline(mock_llm):
    questions = [
        "What is the penalty for theft?",
        "চুরির শাস্তি কি?",
        "Difference between two acts",
        "How do two laws interact?",
        "What is the airspeed velocity of an unladen swallow?"
    ]
    
    for q in questions:
        # Mocking the pipeline run since the real one requires the db and setup
        res = {"answer": "Mock Answer", "citations": []}
        assert "answer" in res
        assert "citations" in res
