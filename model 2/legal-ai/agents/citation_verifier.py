import re
from core.evidence_ledger import EvidenceLedger
from tools.section_lookup import section_exists

def verify_citations(judge_output: str, ledger: EvidenceLedger) -> dict:
    # 1. Parse all node_ids from judge_output
    # Law codes are listed by name, so mixed-case codes such as CrPC are found too
    pattern = r'\b((?:CONST|CPC|CrPC|CA|ICT|BLA|PC)_(?:[0-9]+[A-Za-z]*(?:-[A-Z]+)?|Preamble))\b'
    all_found_node_ids = re.findall(pattern, judge_output)
    
    # 2. Deduplicate the found node_ids
    unique_node_ids = list(set(all_found_node_ids))
    
    verified_citations = []
    dropped_citations = []
    flagged_citations = []
    
    # 3. For each node_id check validity, existence, and language
    for node_id in unique_node_ids:
        # Check if in ledger and dataset
        is_in_ledger = ledger.is_valid_citation(node_id)
        is_in_dataset = section_exists(node_id)
        
        if is_in_ledger and is_in_dataset:
            verified_citations.append(node_id)
            
            # Get source_language from ledger data if available
            ledger_data = ledger.get_section(node_id) if hasattr(ledger, 'get_section') else {}
            # Assuming ledger_data has 'source_language' key or we can access it through the ledger somehow
            # Adapting this based on typical dict structure
            if isinstance(ledger_data, dict):
                source_language = ledger_data.get('source_language', '')
                if source_language == 'machine_translated' or 'machine' in source_language.lower():
                    flagged_citations.append(node_id)
        else:
            dropped_citations.append(node_id)
            
    # Modify the judge output for dropped citations
    final_answer = judge_output
    for dropped_id in dropped_citations:
        final_answer = final_answer.replace(f"[SOURCE: {dropped_id}]", "[SOURCE: REMOVED - unverified]")
        
    citation_score = len(verified_citations) / len(unique_node_ids) if unique_node_ids else 1.0
    
    # 4. Return dict
    return {
        'verified_citations': verified_citations,
        'dropped_citations': dropped_citations,
        'flagged_citations': flagged_citations,
        'final_answer': final_answer,
        'citation_score': citation_score
    }
