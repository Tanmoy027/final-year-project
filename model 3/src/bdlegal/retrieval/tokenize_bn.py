import unicodedata
import string
import re
from abc import ABC, abstractmethod
from typing import List

class TokenizerInterface(ABC):
    @abstractmethod
    def tokenize(self, text: str) -> List[str]:
        pass

class BanglaTokenizer(TokenizerInterface):
    def __init__(self):
        # Map Bengali digits to ASCII 0-9
        self.digit_map = str.maketrans('০১২৩৪৫৬৭৮৯', '0123456789')
        # Punctuation to strip
        self.punct_translator = str.maketrans('', '', string.punctuation + '।')

    def tokenize(self, text: str) -> List[str]:
        if not text:
            return []
            
        # NFC Normalize
        text = unicodedata.normalize('NFC', text)
        
        # Map Bengali digits to ASCII
        text = text.translate(self.digit_map)
        
        # Strip punctuation
        text = text.translate(self.punct_translator)
        
        # Lowercase for consistency (mostly for English parts)
        text = text.lower()
        
        # Split by whitespace
        return text.split()

class CharNGramTokenizer(TokenizerInterface):
    def __init__(self, min_n: int = 3, max_n: int = 5):
        self.min_n = min_n
        self.max_n = max_n
        self.base_tokenizer = BanglaTokenizer()

    def tokenize(self, text: str) -> List[str]:
        words = self.base_tokenizer.tokenize(text)
        ngrams = []
        for word in words:
            word_len = len(word)
            for n in range(self.min_n, self.max_n + 1):
                if word_len >= n:
                    ngrams.extend([word[i:i+n] for i in range(word_len - n + 1)])
        return ngrams
