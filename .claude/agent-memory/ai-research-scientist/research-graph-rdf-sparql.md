---
name: research-graph-rdf-sparql
description: Vetted primary sources with exact locators for property graphs, Cypher, RDF, SPARQL, enterprise ontology and the 2 SAP HANA Cloud graph engines
metadata:
  type: project
---

Research base assembled 2026-09-11 for the `neo4j_lecture/` artifact. Every locator below was
read in the primary document, not recalled. Reuse rather than re-deriving.

**Why:** the MCP `academic-research` tools were NOT available in that session; all of this came
from WebSearch plus WebFetch plus local `pdftotext`. Re-running the search costs ~30 tool calls.

**How to apply:** cite from here directly. If a claim is not listed, it was not verified.

## Formal foundations (verified locators)
- Angles et al., ACM CSUR 50(5) Art.68, 2017. Def 2.1 edge-labelled graph p.A:4; Def 2.3 property
  graph p.A:6; Def 3.5 match p.A:10; matching semantics list pp.A:11-12; RPQ path semantics and
  complexity §4.5 p.A:35; language comparison §6. Open PDF: aidanhogan.com/docs/graph_database_query_survey.pdf
- Francis et al., SIGMOD 2018 (Cypher). Property graph 7-tuple §4.2; NP-completeness and the
  `(x)-[*0..]->(x)` termination argument §4.2; 3-valued logic §4.3; "Configurable morphisms" and
  "Schema model" (names SAP HANA Graph) §7. PDF: homepages.inf.ed.ac.uk/libkin/papers/sigmod18.pdf
- Hogan et al., ACM CSUR 54(4) Art.71, 2021. Reification §3.3.2 p.20; higher-arity §3.3.3 pp.21-22
  (named graph most flexible, RDF-star least flexible because no edge id). arXiv 2003.02320
- Pérez et al., TODS 34(3) Art.16, 2009 — SPARQL PSPACE-complete. users.dcc.uchile.cl/~jperez/papers/tods-a16-perez.pdf
- Angles/Thakkar/Tomaszuk, IEEE Access 8:86091-86110, 2020 — property graph subsumes RDF
  information capacity. arXiv 1912.02127

## Standards, with dates confirmed
RDF 1.1 Rec 2014-02-25 · RDF Schema 1.1 Rec 2014-02-25 · SPARQL 1.1 Query Rec 2013-03-21 ·
OWL 2 Rec 2012-12-11 · SHACL Rec 2017-07-20 · ISO/IEC 39075 GQL published 2024-04-11 (JTC1 article
footnote 1) · SQL/PGQ ISO/IEC 9075-16:2023 June 2023 · ISO/IEC 21838-2:2021 BFO.
In progress as of 2026-09: RDF 1.2 Concepts/Semantics CR 2026-04-07; SPARQL 1.2 Query WD 2026-09-10.
SPARQL 1.1 section map: BGP §5.1, filters scope §5.2.2, OPTIONAL §6, UNION §7, negation §8 (§8.3
NOT EXISTS vs MINUS), property paths §9, BIND/VALUES §10, aggregates §11, subqueries §12,
dataset §13, SERVICE §14, query forms §16, definitions §18.1.8 solution mapping / §18.3.1 BGP match.

## SAP (the strongest industrial hook)
SAP ships BOTH engines in HANA Cloud: Property Graph Engine (GraphScript + openCypher over
vertex/edge TABLES) and Knowledge Graph Engine (native RDF triple store + SPARQL, GA Q1 2025).
Quotable PDF with page numbers: SAP HANA Graph Reference, Platform 2.0 SPS 04, 2019-10-31 —
help.sap.com/doc/21574acf46fe45a8ae9def213f2c4d9e/2.0.04/en-US/SAP_HANA_Graph_Reference_en.pdf
Key locators: data model §3 p.6; vertex/edge tables pp.7-8; CREATE GRAPH WORKSPACE §4.1 pp.9-10;
OPENCYPHER_TABLE §7.1 pp.50-51; MATCH grammar §7.2.1 p.52 (NO labels, NO rel types, path length
mandatory and bounded 1..15, one path per MATCH); GraphScript cannot create vertices/edges §6.1.
KGE API: `SYS.SPARQL_EXECUTE`, `SPARQL_TABLE`, `SQL_TABLE`.
**Could not retrieve:** help.sap.com/docs/* page bodies and community.sap.com return 403/empty to
WebFetch. developers.sap.com also 403. Only the /doc/*.pdf path works.

## Enterprise ontology
Gruber 1993 KA 5(2):199-220 · Studer/Benjamins/Fensel 1998 DKE 25(1-2):161-197 · Grüninger & Fox
1995 IJCAI workshop (competency questions) · IOF Core paper (NIST, tsapps.nist.gov pub_id=935068):
BFO has 35 classes §2, IOF Core has 57 OWL classes + 38 properties §3, SCRO supply chain §5 with
the "supply chain relationship" definition and the temporal-precedence gap.

## Benchmark evidence
Alocci et al., PLOS ONE 10(12):e0144578, 2015 — Neo4j 2.2 vs 4 triple stores, 19,404 glycans,
Xeon X5482 / 56 GB, 128 then 60 queries, 10 runs mean over final 9, NO dispersion reported.
Neo4j slower by ~0.8 s (set 1) and ~4 s (set 2). Authors attribute it to "small and disconnected
graphs". Does NOT transfer to a connected supply-chain workload. LDBC SNB is the right framework.
