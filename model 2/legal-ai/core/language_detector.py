import re
from langdetect import detect, DetectorFactory

DetectorFactory.seed = 0

def detect_language(text: str) -> str:
    # Check for Bangla Unicode characters first
    if re.search(r'[\u0980-\u09FF]', text):
        return 'bn'
        
    try:
        lang = detect(text)
        if lang == 'bn':
            return 'bn'
        return 'en'
    except Exception:
        return 'en'
