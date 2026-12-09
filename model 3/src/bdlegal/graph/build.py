"""Build NetworkX reference graph from records and edges (§5.4)."""

import json
import os
import pickle
from pathlib import Path

import networkx as nx


def build_graph(records_path: str, edges_path: str, output_path: str):
    G = nx.DiGraph()

    # Load records → add Section nodes + hierarchy
    records = []
    with open(records_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    prev_by_act: dict[str, str] = {}  # last record_id per act

    for rec in records:
        rid = rec["record_id"]
        act = rec.get("act_code", "")

        # Add section node
        G.add_node(
            rid,
            node_type="Section",
            act_code=act,
            section_no_en=rec.get("section_no_en", ""),
            section_name_en=rec.get("section_name_en", ""),
            is_definitions=rec.get("is_definitions", False),
        )

        # Add Act node if not exists
        if act and not G.has_node(act):
            G.add_node(act, node_type="Act", law_name_en=rec.get("law_name_en", ""))

        # CONTAINS: Act → Section
        if act:
            G.add_edge(act, rid, edge_type="CONTAINS", method="structure", confidence=1.0)

        # NEXT: previous section → current section (same act)
        if act in prev_by_act:
            G.add_edge(
                prev_by_act[act], rid, edge_type="NEXT", method="structure", confidence=1.0
            )
        prev_by_act[act] = rid

    # Load edges → add REFERS_TO
    if os.path.exists(edges_path):
        with open(edges_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                edge = json.loads(line)
                src = edge["source_id"]
                tgt = edge["target_id"]
                # Only add if both nodes exist
                if G.has_node(src) and G.has_node(tgt):
                    G.add_edge(
                        src,
                        tgt,
                        edge_type=edge.get("edge_type", "REFERS_TO"),
                        method=edge.get("method", "regex"),
                        confidence=edge.get("confidence", 0.8),
                    )

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "wb") as f:
        pickle.dump(G, f)

    print(f"[OK] Graph built: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
    print(f"     Saved to {output_path}")


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent.parent.parent
    records_path = project_root / "data" / "processed" / "records.jsonl"
    edges_path = project_root / "data" / "processed" / "edges.jsonl"
    output_path = project_root / "indexes" / "graph.pkl"
    build_graph(str(records_path), str(edges_path), str(output_path))
