import json
import os
import functools
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core.statute_graph import get_law_short_code

_dataset_cache = None

def _load_dataset(dataset_path: str) -> list[dict]:
    global _dataset_cache
    if _dataset_cache is None:
        with open(dataset_path, 'r', encoding='utf-8') as f:
            _dataset_cache = json.load(f)
    return _dataset_cache

def section_exists(node_id: str, dataset_path: str = None) -> bool:
    """Check if node_id matches any record in the dataset."""
    if dataset_path is None:
        dataset_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'dataset', 'all_laws.json')
    
    if '_' not in node_id:
        return False
        
    law_short, section_no = node_id.split('_', 1)
    dataset = _load_dataset(dataset_path)
    
    for record in dataset:
        record_law_short = get_law_short_code(record.get('law_name_en', ''))
        if record_law_short == law_short and record.get('section_no_en') == section_no:
            return True
            
    return False

def get_section_info(node_id: str, dataset_path: str = None) -> dict | None:
    """Get full section info for a node_id. Returns None if not found."""
    if dataset_path is None:
        dataset_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'dataset', 'all_laws.json')
        
    if '_' not in node_id:
        return None
        
    law_short, section_no = node_id.split('_', 1)
    dataset = _load_dataset(dataset_path)
    
    for record in dataset:
        record_law_short = get_law_short_code(record.get('law_name_en', ''))
        if record_law_short == law_short and record.get('section_no_en') == section_no:
            return record
            
    return None
