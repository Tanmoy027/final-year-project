"""
Module for loading and processing the legal corpus.
"""
import json
import logging
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import List, Dict, Optional, Any

from src import config

logger = logging.getLogger(__name__)

@dataclass
class Document:
    section_id: str
    language: str
    text: str
    law_name_en: str
    law_name_bn: str
    part_no_en: Optional[str]
    part_no_bn: Optional[str]
    part_name_en: Optional[str]
    part_name_bn: Optional[str]
    chapter_no_en: Optional[str]
    chapter_no_bn: Optional[str]
    chapter_name_en: Optional[str]
    chapter_name_bn: Optional[str]
    section_no_en: str
    section_no_bn: str
    section_name_en: str
    section_name_bn: str
    source_file: str

def generate_section_id(law_name_en: str, section_no_en: str, section_name_en: str) -> str:
    """Generate a deterministic MD5 hash ID for a section."""
    unique_string = f"{law_name_en}|{section_no_en}|{section_name_en}"
    return hashlib.md5(unique_string.encode('utf-8')).hexdigest()

def load_corpus(data_dir: Optional[Path] = None) -> List[Document]:
    """
    Load legal corpus from JSON files in the specified directory.
    
    Args:
        data_dir: Path to directory containing JSON files. Defaults to config.DATA_DIR.
        
    Returns:
        List of Document objects sorted by law_name_en, section_no_en, and language.
    """
    if data_dir is None:
        data_dir = config.DATA_DIR
        
    documents = []
    
    if not data_dir.exists():
        logger.error(f"Data directory does not exist: {data_dir}")
        return documents
        
    for file_path in data_dir.glob("*.json"):
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                
            for record in data:
                law_name_en = record.get("law_name_en")
                section_no_en = record.get("section_no_en")
                content_en = record.get("content_en")
                content_bn = record.get("content_bn")
                
                # Validation
                if not all([law_name_en, section_no_en, content_en, content_bn]):
                    logger.warning(f"Skipping record in {file_path.name} due to missing required fields.")
                    continue
                    
                section_name_en = record.get("section_name_en", "")
                section_id = generate_section_id(law_name_en, section_no_en, section_name_en)
                
                base_kwargs = {
                    "section_id": section_id,
                    "law_name_en": law_name_en,
                    "law_name_bn": record.get("law_name_bn", ""),
                    "part_no_en": record.get("part_no_en"),
                    "part_no_bn": record.get("part_no_bn"),
                    "part_name_en": record.get("part_name_en"),
                    "part_name_bn": record.get("part_name_bn"),
                    "chapter_no_en": record.get("chapter_no_en"),
                    "chapter_no_bn": record.get("chapter_no_bn"),
                    "chapter_name_en": record.get("chapter_name_en"),
                    "chapter_name_bn": record.get("chapter_name_bn"),
                    "section_no_en": section_no_en,
                    "section_no_bn": record.get("section_no_bn", ""),
                    "section_name_en": section_name_en,
                    "section_name_bn": record.get("section_name_bn", ""),
                    "source_file": file_path.name
                }
                
                # EN document
                doc_en = Document(language="en", text=content_en, **base_kwargs)
                documents.append(doc_en)
                
                # BN document
                doc_bn = Document(language="bn", text=content_bn, **base_kwargs)
                documents.append(doc_bn)
                
        except Exception as e:
            logger.error(f"Error processing file {file_path}: {e}")
            
    # Sort
    documents.sort(key=lambda x: (x.law_name_en, x.section_no_en, x.language))
    return documents

def get_corpus_stats(documents: List[Document]) -> Dict[str, Any]:
    """Calculate and return statistics about the loaded corpus."""
    unique_sections = set(doc.section_id for doc in documents)
    
    per_act = {}
    for doc in documents:
        act = doc.law_name_en
        if act not in per_act:
            per_act[act] = {"en_count": 0, "bn_count": 0}
        if doc.language == "en":
            per_act[act]["en_count"] += 1
        elif doc.language == "bn":
            per_act[act]["bn_count"] += 1
            
    return {
        "total_documents": len(documents),
        "unique_sections": len(unique_sections),
        "per_act": per_act
    }

def format_citation(doc: Document) -> str:
    """Format a bilingual citation string for the document."""
    parts = []
    
    # Section
    sec_en = f"Section {doc.section_no_en}" if doc.section_no_en else ""
    sec_bn = f"ধারা {doc.section_no_bn}" if doc.section_no_bn else ""
    if sec_en and sec_bn:
        parts.append(f"{sec_en}/{sec_bn}")
    elif sec_en or sec_bn:
        parts.append(sec_en or sec_bn)
        
    # Chapter
    if doc.chapter_no_en or doc.chapter_no_bn:
        ch_en = f"Chapter {doc.chapter_no_en}" if doc.chapter_no_en else ""
        ch_bn = f"অধ্যায় {doc.chapter_no_bn}" if doc.chapter_no_bn else ""
        if ch_en and ch_bn:
            parts.append(f"{ch_en}/{ch_bn}")
        elif ch_en or ch_bn:
            parts.append(ch_en or ch_bn)
            
    # Part
    if doc.part_no_en or doc.part_no_bn:
        pt_en = f"Part {doc.part_no_en}" if doc.part_no_en else ""
        pt_bn = f"খন্ড {doc.part_no_bn}" if doc.part_no_bn else ""
        if pt_en and pt_bn:
            parts.append(f"{pt_en}/{pt_bn}")
        elif pt_en or pt_bn:
            parts.append(pt_en or pt_bn)
            
    # Law Name
    law_en = doc.law_name_en or ""
    law_bn = doc.law_name_bn or ""
    if law_en and law_bn:
        parts.append(f"{law_en}/{law_bn}")
    elif law_en or law_bn:
        parts.append(law_en or law_bn)
        
    return ", ".join(parts)
