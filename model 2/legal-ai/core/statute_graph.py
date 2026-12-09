import json
import os
import re
import networkx as nx

def get_law_short_code(law_name_en: str) -> str:
    if not law_name_en:
        return "UNKNOWN"
    name_lower = law_name_en.lower()
    if "constitution" in name_lower: return "CONST"
    if "civil procedure" in name_lower: return "CPC"
    if "criminal procedure" in name_lower: return "CrPC"
    if "companies act" in name_lower: return "CA"
    if "information and communication technology" in name_lower: return "ICT"
    if "labour act" in name_lower: return "BLA"
    if "penal code" in name_lower: return "PC"
    return "UNKNOWN"

def build_statute_graph(dataset_path: str = None) -> nx.DiGraph:
    if dataset_path is None:
        dataset_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'dataset', 'all_laws.json')
    
    graph = nx.DiGraph()
    if not os.path.exists(dataset_path):
        return graph
        
    with open(dataset_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
        
    # First pass: Add all nodes
    for item in data:
        law_name_en = item.get('law_name_en', '')
        section_no_en = item.get('section_no_en', '')
        if not law_name_en or not section_no_en:
            continue
            
        short_code = get_law_short_code(law_name_en)
        node_id = f"{short_code}_{section_no_en}"
        
        graph.add_node(
            node_id,
            node_id=node_id,
            law_name_en=law_name_en or '',
            section_no_en=section_no_en or '',
            section_no_bn=item.get('section_no_bn') or '',
            section_name_en=item.get('section_name_en') or '',
            section_name_bn=item.get('section_name_bn') or '',
            content_en=item.get('content_en') or '',
            content_bn=item.get('content_bn') or '',
            source_language=item.get('source_language') or 'en',
            part_no_en=item.get('part_no_en') or '',
            part_no_bn=item.get('part_no_bn') or '',
            chapter_no_en=item.get('chapter_no_en') or '',
            chapter_no_bn=item.get('chapter_no_bn') or '',
            part_name_en=item.get('part_name_en') or '',
            chapter_name_en=item.get('chapter_name_en') or '',
            law_short_code=short_code
        )
        
    # Second pass: Add edges
    section_pattern = re.compile(r'[Ss]ection\s+(\d+[A-Za-z]?)')
    article_pattern = re.compile(r'[Aa]rticle\s+(\d+[A-Za-z]?)')
    
    nodes = list(graph.nodes(data=True))
    for node, attrs in nodes:
        content = attrs.get('content_en', '')
        short_code = attrs.get('law_short_code')
        if not content:
            continue
            
        # Find section references (mostly internal)
        for match in section_pattern.finditer(content):
            ref_section = match.group(1)
            target_node = f"{short_code}_{ref_section}"
            if target_node in graph:
                graph.add_edge(node, target_node, type="cross_reference")
                
        # Find article references (typically CONST)
        for match in article_pattern.finditer(content):
            ref_article = match.group(1)
            target_node = f"CONST_{ref_article}"
            if target_node in graph:
                graph.add_edge(node, target_node, type="cross_reference")
                
    return graph

def save_graph(graph, output_dir: str = None):
    if output_dir is None:
        output_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'indexes')
    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, 'statute_graph.graphml')
    nx.write_graphml(graph, out_path)
    
if __name__ == '__main__':
    g = build_statute_graph()
    save_graph(g)
    print(f"Total nodes: {g.number_of_nodes()}")
    print(f"Total edges: {g.number_of_edges()}")
