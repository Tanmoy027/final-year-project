import networkx as nx

def walk_graph(G: nx.DiGraph, seeds: list, max_depth: int = 2, max_added_nodes: int = 8, attach_definitions: bool = False):
    expanded = set()
    queue = [(s, 0) for s in seeds]
    visited = set(seeds)
    added_count = 0
    
    while queue and added_count < max_added_nodes:
        node, depth = queue.pop(0)
        expanded.add(node)
        
        if depth < max_depth:
            for u, v, data in G.out_edges(node, data=True):
                if data.get("type") == "REFERS_TO" and v not in visited and added_count < max_added_nodes:
                    visited.add(v)
                    queue.append((v, depth + 1))
                    added_count += 1
            for u, v, data in G.in_edges(node, data=True):
                if data.get("type") == "REFERS_TO" and u not in visited and added_count < max_added_nodes:
                    visited.add(u)
                    queue.append((u, depth + 1))
                    added_count += 1
                    
    # Optional logic to attach definitions can be added here
    return list(expanded)
