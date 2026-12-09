class EvidenceLedger:
    def __init__(self):
        self.ledger = {}
        
    def populate(self, retrieval_results: list[dict]):
        for result in retrieval_results:
            node_id = result.get('node_id')
            if node_id:
                self.ledger[node_id] = result
                
    def get_context_for_agents(self) -> str:
        parts = []
        for node_id, data in self.ledger.items():
            parts.append(
                f"[SOURCE: {node_id}]\n"
                f"Law: {data.get('law_name_en', '')}\n"
                f"Section: {data.get('section_no_en', '')} — {data.get('section_name_en', '')}\n"
                f"Official language: {data.get('source_language', '')}\n"
                f"Text: {data.get('content_en', '')}\n"
                f"---"
            )
        return "\n".join(parts)
        
    def is_valid_citation(self, node_id: str) -> bool:
        return node_id in self.ledger
    
    def get_section(self, node_id: str) -> dict:
        """Get section data by node_id. Returns empty dict if not found."""
        return self.ledger.get(node_id, {})
        
    def to_list(self) -> list[dict]:
        return list(self.ledger.values())
