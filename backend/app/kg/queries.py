"""Whitelisted Cypher query templates (Blueprint §2.4, §4.3.4).

All queries are parameterised. No Cypher is constructed from raw LLM output.
Stage 4 implementation.
"""

from __future__ import annotations

# Whitelisted query registry: maps query_type -> parameterised Cypher template
QUERIES: dict[str, str] = {
    # The seed is resolved first (resolve_entity) and bound by element id.
    # The pattern bound stays a literal (schema.MAX_TRAVERSAL_DEPTH); the
    # caller's validated depth is a parameter in the WHERE clause.
    # Relations are followed downstream and upstream: "which suppliers provide X"
    # starts from X and needs the incoming edges. Each edge is returned once, in
    # its real direction, nearest to the seed first, so LIMIT cuts distant facts.
    "traverse_supply_network": """
        MATCH (s) WHERE elementId(s) = $seed_element_id
        CALL {
          WITH s
          MATCH path = (s)-[*1..4]->()
          WHERE length(path) <= $max_depth
            AND all(rel IN relationships(path) WHERE type(rel) IN $allowed_relations)
          RETURN relationships(path) AS rs
          UNION
          WITH s
          MATCH path = (s)<-[*1..4]-()
          WHERE length(path) <= $max_depth
            AND all(rel IN relationships(path) WHERE type(rel) IN $allowed_relations)
          RETURN relationships(path) AS rs
        }
        UNWIND range(0, size(rs)-1) AS i
        WITH rs[i] AS rel, min(i) AS hop
        WITH type(rel) AS rel_type, hop, startNode(rel) AS a, endNode(rel) AS b
        RETURN
          coalesce(a.name, labels(a)[0] + '-' + toString(a.id)) AS from_name,
          labels(a)[0]                                          AS from_label,
          rel_type,
          coalesce(b.name, labels(b)[0] + '-' + toString(b.id)) AS to_name,
          labels(b)[0]                                          AS to_label,
          hop + 1                                               AS hop
        ORDER BY hop, rel_type, from_name, to_name
        LIMIT $limit
    """,
    # Ranked candidates from the full-text index; an exact name match first.
    "resolve_entity": """
        CALL db.index.fulltext.queryNodes($index, $lucene) YIELD node, score
        WITH node, score, toLower(node.name) = toLower($term) AS exact
        RETURN elementId(node) AS element_id, node.name AS name,
               labels(node)[0] AS label, score, exact
        ORDER BY exact DESC, score DESC, name ASC
        LIMIT $limit
    """,
    # Used only when the full-text index is missing (database not re-seeded).
    # Deterministic: exact match, then the shortest name containing the text.
    "resolve_entity_fallback": """
        MATCH (s)
        WHERE s.name IS NOT NULL
          AND (toLower(s.name) CONTAINS toLower($term)
               OR toLower(toString(s.id)) = toLower($term))
        WITH s, toLower(s.name) = toLower($term) AS exact
        RETURN elementId(s) AS element_id, s.name AS name,
               labels(s)[0] AS label, 0.0 AS score, exact
        ORDER BY exact DESC, size(s.name) ASC, s.name ASC
        LIMIT $limit
    """,
    "find_affected_products": """
        MATCH (s:Supplier {id: $supplier_id})-[:PROVIDES]->(c:Component)-[:USED_IN]->(p:Product)
        RETURN s, c, p
    """,
    "get_supplier_alternatives": """
        MATCH (s:Supplier)-[r:PROVIDES]->(c:Component {id: $component_id})
        RETURN s, r, c ORDER BY r.cost ASC LIMIT 10
    """,
}


# Schema statements: fixed text, no user input, never built from LLM output.
SCHEMA_STATEMENTS: dict[str, str] = {
    "relationship_types": (
        "CALL db.relationshipTypes() YIELD relationshipType RETURN relationshipType"
    ),
    "entity_index": (
        "CREATE FULLTEXT INDEX entity_names IF NOT EXISTS "
        "FOR (n:Supplier|Component|Product|WorkCenter|DistributionCenter|Contract) "
        "ON EACH [n.name]"
    ),
}
