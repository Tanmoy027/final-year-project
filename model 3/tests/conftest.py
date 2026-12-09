import pytest
import json
from pathlib import Path

@pytest.fixture
def sample_records():
    fixture_path = Path(__file__).parent / "fixtures" / "sample_records.json"
    with open(fixture_path, "r", encoding="utf-8") as f:
        return json.load(f)

@pytest.fixture
def mock_llm():
    class MockLLM:
        def __init__(self):
            self.model_family = "mock"
            
        def __call__(self, prompt):
            return "Mock response"
            
    return MockLLM()

@pytest.fixture
def sample_chunks():
    return [{"id": 1, "text": "chunk 1"}, {"id": 2, "text": "chunk 2"}]

@pytest.fixture
def sample_edges():
    return [{"source": 1, "target": 2}]

@pytest.fixture
def tmp_data_dir(tmp_path):
    d = tmp_path / "data"
    d.mkdir()
    return d
