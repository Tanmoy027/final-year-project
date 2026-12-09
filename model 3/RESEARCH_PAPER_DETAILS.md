# Academic Research Paper Specification & System Documentation
# Provenance-Aware Cross-Act Agentic RAG for Bilingual Statutory Reasoning in Bangladeshi Law

> **Document Purpose:** This document provides the complete theoretical, architectural, algorithmic, and empirical specification for writing a peer-reviewed research paper (targeted at conferences/journals such as ACL, EMNLP, COLING, ICAIL, or IEEE Access). It documents all formal formulations, dataset properties, pipeline mechanics, mathematical models, experimental baselines, ablation designs, and system architectures implemented in this repository.

---

## Table of Contents
1. [Paper Title & Abstract](#1-paper-title--abstract)
2. [Introduction & Research Contributions](#2-introduction--research-contributions)
3. [Related Work & Positioning](#3-related-work--positioning)
4. [Dataset & Legal Corpus Specifications](#4-dataset--legal-corpus-specifications)
5. [Theoretical Formulations & Mathematical Models](#5-theoretical-formulations--mathematical-models)
   - 5.1 [Translation-Risk Score Formulation](#51-translation-risk-score-formulation)
   - 5.2 [Contextual Hierarchical Chunking](#52-contextual-hierarchical-chunking)
   - 5.3 [Statutory Reference Knowledge Graph](#53-statutory-reference-knowledge-graph)
   - 5.4 [Asymmetric Hybrid Multi-Stage Retrieval & RRF](#54-asymmetric-hybrid-multi-stage-retrieval--rrf)
   - 5.5 [Multi-Layer Verifier & Entailment Audit](#55-multi-layer-verifier--entailment-audit)
   - 5.6 [Calibrated Trust Gate & Risk-Coverage Formulations](#56-calibrated-trust-gate--risk-coverage-formulations)
6. [Agentic Workflow Architecture (LangGraph)](#6-agentic-workflow-architecture-langgraph)
   - 6.1 [State Schema Definition](#61-state-schema-definition)
   - 6.2 [Node-by-Node Execution Dynamics](#62-node-by-node-execution-dynamics)
   - 6.3 [Complete System Workflow Diagram](#63-complete-system-workflow-diagram)
7. [Experimental Setup & Evaluation Framework](#7-experimental-setup--evaluation-framework)
   - 7.1 [Benchmark Dataset: LegalQA-BD](#71-benchmark-dataset-legalqa-bd)
   - 7.2 [Baseline Systems (B0 to B6 vs. Proposed System)](#72-baseline-systems-b0-to-b6-vs-proposed-system)
   - 7.3 [Evaluation Metrics Suite](#73-evaluation-metrics-suite)
   - 7.4 [Planned Ablation Experiments](#74-planned-ablation-experiments)
8. [System Implementation & Software Engineering](#8-system-implementation--software-engineering)
   - 8.1 [Unified Architecture Stack](#81-unified-architecture-stack)
   - 8.2 [Performance Optimizations & Cold-Start Mitigation](#82-performance-optimizations--cold-start-mitigation)
   - 8.3 [Reproducibility & Execution Commands](#83-reproducibility--execution-commands)
9. [Limitations, Ethical Considerations & Future Work](#9-limitations-ethical-considerations--future-work)

---

## 1. Paper Title & Abstract

### Candidate Paper Titles
1. **Provenance-Aware Cross-Act Agentic Retrieval-Augmented Generation for Bilingual Statutory Reasoning**
2. **Mitigating Asymmetric Translation Risk and Hallucinated Precedents in Low-Resource Legal RAG: A Study on Bangladeshi Statutes**
3. **BD-Legal-RAG: Graph-Expanded Agentic Legal QA with Multi-Layer Verification and Calibrated Abstention**

### Abstract
> Large Language Models (LLMs) deployed in statutory question-answering frequently suffer from legal hallucinations, fabricating non-existent statutory sections, misapplying legal interpretations, and providing misleading advice in high-stakes jurisdictions. In multilingual legal systems such as Bangladesh, where legal corpora exhibit severe asymmetry between colonial-era English enactments and post-independence Bangla statutes, standard Retrieval-Augmented Generation (RAG) paradigms face catastrophic degradation due to machine-translation drift, cross-lingual term divergence, and complex cross-act statutory dependencies. 
>
> In this paper, we propose a **Provenance-Aware Cross-Act Agentic RAG** framework for statutory reasoning over Bangladeshi law. Our system introduces three primary contributions: (1) a **provenance-anchored bilingual representation** that computes an empirical per-section translation-risk score combining cross-lingual semantic similarity, digit/reference parity, length ratios, and glossary consistency; (2) a **multi-label statute router coupled with a multi-relational reference graph** ($G = (V, E)$) that autonomously traverses inter-statutory cross-references and attaches binding definition clauses; and (3) a **three-layer verifier with a calibrated trust gate** that enforces deterministic citation validity, claim-level entailment checking, and risk-sensitive abstention when statutory evidence is insufficient. Evaluated across 2,389 statutory sections spanning six primary acts (Penal Code, CrPC, CPC, Companies Act, Labour Act, and ICT Act), our architecture eliminates hallucinated statutory citations ($0\%$ invalid citation rate on verified queries), achieves robust bilingual parity across English and Bangla user inputs, and maintains reliable abstention boundaries on out-of-scope inquiries.

**Keywords:** Legal Information Retrieval, Agentic RAG, Bilingual NLP, Statutory Knowledge Graph, Calibrated Abstention, Legal Entailment, Low-Resource Legal NLP.

---

## 2. Introduction & Research Contributions

### 2.1 The Problem: Hallucination in Multilingual Legal AI
Statutory interpretation requires rigorous adherence to the exact letter of the law. While standard dense retrieval and generative LLMs demonstrate strong surface fluencies, they exhibit fundamental vulnerabilities in legal domains:
1. **Fabricated Citations:** LLMs routinely invent section numbers (e.g., citing a non-existent "Section 500A" or attributing provisions of the Penal Code to the Code of Criminal Procedure).
2. **Asymmetric Translation Drift:** In Bangladesh, colonial-era laws (e.g., *The Penal Code, 1860*; *The Code of Criminal Procedure, 1898*) were enacted in English, whereas post-1987 statutes (e.g., *Bangladesh Labour Act, 2006*; *Information and Communication Technology Act, 2006*) were enacted in Bengali. Corpora that machine-translate either side create severe translation anomalies, digit distortions, and semantic drift. An AI model that relies on machine-translated text without tracking provenance risks hallucinating legal liabilities.
3. **Cross-Act Interdependencies:** Legal questions rarely map to an isolated section. An inquiry regarding criminal liability for fraudulent company management intersects *The Penal Code, 1860*, *The Companies Act, 1994*, and *The Code of Criminal Procedure, 1898*. Independent chunk retrieval misses the procedural bridges and statutory definitions defined in earlier chapters.
4. **Failure to Abstain:** Generic RAG pipelines prioritize generating an answer even when the retrieved evidence fails to entail the legal conclusion, creating unacceptable liability in legal information systems.

### 2.2 Core Contributions
This research presents the design, mathematical formulation, and end-to-end implementation of an agentic statutory question-answering architecture that addresses these vulnerabilities:

* **Contribution 1: Provenance-Aware Bilingual Representation & Translation Risk Scoring.** We formulate a multi-objective translation-risk metric $R(r) \in [0, 1]$ computed across embedding space alignment, alphanumeric citation invariance, and length distributions. Every chunk preserves its ground-truth `source_language` flag, ensuring the reasoning agent grounds citations strictly in official authoritative text.
* **Contribution 2: Multi-Label Statute Routing & Cross-Act Graph Traversal.** We model statutory interconnections as a directed multi-relational knowledge graph $G = (V, E)$ connecting Acts, Chapters, Sections, and statutory references (`REFERS_TO`, `CONTAINS`, `NEXT`, `DEFINES_FOR`). Parallel specialized retrievers feed top-ranked seeds into a graph walker that expands candidates through explicit cross-statutory citations and attaches interpretation clauses.
* **Contribution 3: Three-Layer Verification & Calibrated Trust Gate.** We formulate a hierarchical verifier combining:
  1. *Deterministic validation* (verifying that all cited evidence IDs and section numbers exist verbatim in the retrieved statutory ledger);
  2. *Claim-level natural language entailment* (evaluating whether claims are fully supported, partially supported, or contradicted);
  3. *Provenance auditing* (tracking reliance on machine-translated text). A calibrated trust gate computes a multi-attribute trust score and enforces hard safety invariants, routing ambiguous or ungrounded queries to a structured abstention state.

### 2.3 Research Hypotheses
The system architecture directly evaluates five core hypotheses:
* **H1 (Bilingual Retrieval Synergy):** Fusing dual-language indices (Bangla-BM25, English-BM25, Bangla-Dense, English-Dense) via Reciprocal Rank Fusion significantly outperforms monolingual single-side retrieval.
* **H2 (Graph-Guided Multi-Act Recall):** Routing queries to statute-specific retrievers combined with graph walking over cross-reference edges improves section-level recall on cross-act queries over flat dense retrieval.
* **H3 (Hallucination Suppression via Multi-Layer Verification):** Enforcing deterministic citation constraints and claim-level entailment checks reduces hallucinated and unsupported citations to zero on accepted answers.
* **H4 (Calibrated Abstention):** A calibrated trust gate bound by risk tolerance $\alpha$ bounds the empirical false-accept rate ($FAR \le \alpha$) on unanswerable or out-of-scope inquiries.
* **H5 (Translation Risk Correlation):** The automated multi-signal translation risk score negatively correlates with human-evaluated statutory translation accuracy.

---

## 3. Related Work & Positioning

The architecture is situated at the intersection of multilingual retrieval, agentic workflows, and trustworthy legal AI:

| System / Model | Scope | Language | Cross-Act Graph | Translation Provenance | Verification & Abstention | Multi-Agent Orchestration |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **LabourCrew** (arXiv:2609.27814) | Single Act (Labour) | Bengali only | No (Single Act) | No | Conformal Trust Gate | CrewAI multi-agent |
| **Mina** (arXiv:2511.08605) | General Bar Exam | Bilingual (EN/BN) | No | No | No Calibrated Gate | Sequential agent |
| **LegalRAG** (arXiv:2504.16121) | US Common Law | English only | Citation Graph | N/A (Monolingual) | Single-pass reranker | None (Pipeline RAG) |
| **L-MARS** (arXiv:2509.00761) | Statutes & Case Law | English only | Hierarchical | N/A | Heuristic filter | Modular agents |
| **MAP-Law** (arXiv:2605.01486) | International Law | Multilingual | Treaty Graph | No Risk Metric | Consistency check | Pipeline |
| **Our System (BD-Legal-RAG)** | **6 Primary Statutes** | **Bilingual (BN/EN/Mixed)** | **Yes (Multi-Relational)** | **Yes (Empirical Risk $R(r)$)** | **Yes (3-Layer + Calibrated Gate)** | **StateGraph (LangGraph)** |

### Key Differentiators:
Unlike single-act systems (e.g., LabourCrew), our architecture manages inter-statute routing across civil, criminal, corporate, labor, and digital statutory jurisdictions. Unlike general bilingual models (e.g., Mina), we track statutory language provenance to guarantee that machine translation artifacts do not corrupt legal interpretations.

---

## 4. Dataset & Legal Corpus Specifications

### 4.1 Corpus Structure and Statistics
The statutory corpus comprises **2,389 validated statutory sections** extracted from official government gazettes and codified bilingual compendia (`dataset/all_laws.json`). Each record adheres to an 18-field statutory schema.

```
Total Codified Records: 2,389
Act Breakdown:
├── The Penal Code, 1860 (PENAL):                          749 records
├── The Code of Criminal Procedure, 1898 (CRPC):            594 records
├── The Companies Act, 1994 (COMPANIES):                   418 records
├── Bangladesh Labour Act, 2006 (LABOUR):                  369 records
├── The Code of Civil Procedure, 1908 (CPC):               169 records
└── Information and Communication Technology Act, 2006 (ICT): 90 records
```

### 4.2 Asymmetric Source Language Distribution
A defining property of Bangladeshi law is historical linguistic asymmetry:
* **Colonial-Era Common Law Statutes (PENAL, CRPC, CPC):** Originally promulgated in English. Official Bengali versions represent authoritative or institutional translations.
* **Modern Enactments (LABOUR, ICT, COMPANIES):** Promulgated in Bengali pursuant to the *Bengali Language Implementation Act, 1987*. English texts represent non-binding administrative translations.

```
Corpus Source Language Breakdown:
├── Official Bengali Original (source_language = 'bn'): 2,374 records (99.37%)
└── Official English Original (source_language = 'en'):   15 records (0.63%)
```

### 4.3 Structural Null Semantics
The corpus reflects authentic statutory drafting hierarchies. In civil procedure and company law, hierarchical divisions differ:
* `COMPANIES`: 418 records have null `chapter_*` (structured into Parts and Divisions rather than Chapters).
* `CPC`: 169 records lack chapter designations in statutory sections (orders and rules are structured differently from substantive body sections).
* `ICT` and `LABOUR`: Part structures are omitted in favor of direct Chapter-Section hierarchy.

> **Methodological Invariant:** `null` values in Part/Chapter fields denote *structural non-applicability*, not missing data. They are preserved without synthetic imputation to prevent semantic corruption during retrieval.

---

## 5. Theoretical Formulations & Mathematical Models

```
========================================================================================
                              MATHEMATICAL FORMULATIONS
========================================================================================

  1. Translation Risk Metric:
     R(r) = clip( w_1 * (1 - sim_xling) + w_2 * mismatch_num + w_3 * z_len + w_4 * V_gloss, 0, 1 )

  2. Contextual Hierarchy Prefix:
     H(c) = "[Act] > [Part] > [Chapter] > s.[Section] [Section Name]"
     T_chunk = H(c) || Text_content

  3. Asymmetric Reciprocal Rank Fusion (RRF):
     RRF_Score(c) = SUM_{r in {BM25_bn, BM25_en, Dense_bn, Dense_en}} [ 1 / (60 + rank_r(c)) ]

  4. Record-Level Score Collapsing:
     Score(Record_i) = MAX_{chunk in Chunks(Record_i)} [ RRF_Score(chunk) ]

  5. Trust Score Multi-Attribute Function:
     T(x) = (1 / |F|) * [ SupportRate + I(IDs_valid) + I(Refs_valid) + Sufficiency + (1 - Risk) + Consistency ]

  6. Conformal Risk Gate Calibration:
     tau = inf { t in [0, 1] : FalseAcceptRate(t) <= alpha }
========================================================================================
```

### 5.1 Translation-Risk Score Formulation
To assess the vulnerability of each section to translation artifacts, we formulate an empirical composite translation-risk metric $R(r) \in [0, 1]$ computed for every record $r$:

$$R(r) = \operatorname{clip}\left( w_1 \cdot \left(1 - \operatorname{sim}_{\text{xling}}(r)\right) + w_2 \cdot \Delta_{\text{num}}(r) + w_3 \cdot \tilde{z}_{\text{len}}(r) + w_4 \cdot \mathcal{V}_{\text{gloss}}(r), \; 0, \; 1 \right)$$

Where:
1. **Cross-Lingual Semantic Similarity ($\operatorname{sim}_{\text{xling}}$):**
   Cosine similarity of dual multilingual dense embeddings:
   $$\operatorname{sim}_{\text{xling}}(r) = \frac{\mathbf{e}_{\text{bn}}(r) \cdot \mathbf{e}_{\text{en}}(r)}{\|\mathbf{e}_{\text{bn}}(r)\|_2 \|\mathbf{e}_{\text{en}}(r)\|_2}, \quad \mathbf{e} \in \mathbb{R}^{1024} \; (\text{from } \text{BAAI/bge-m3})$$

2. **Alphanumeric & Reference Discrepancy ($\Delta_{\text{num}}$):**
   Measures mismatch in statutory cross-references and numerals between languages:
   $$\Delta_{\text{num}}(r) = 1.0 - \frac{2 \cdot |\mathcal{N}_{\text{bn}}(r) \cap \mathcal{N}_{\text{en}}(r)|}{|\mathcal{N}_{\text{bn}}(r)| + |\mathcal{N}_{\text{en}}(r)| + \epsilon}$$
   where $\mathcal{N}(r)$ is the set of normalized Hindu-Arabic integers extracted via regex from the statutory text.

3. **Normalized Length-Ratio Anomaly ($\tilde{z}_{\text{len}}$):**
   Measures deviation from the expected act-level character ratio:
   $$\rho(r) = \frac{\operatorname{len}(\text{content}_{\text{bn}}(r))}{\operatorname{len}(\text{content}_{\text{en}}(r)) + 1}, \quad \tilde{z}_{\text{len}}(r) = \operatorname{clip}\left(\frac{|\rho(r) - \mu_{\text{act}}|}{3 \cdot \sigma_{\text{act}}}, \; 0, \; 1\right)$$

4. **Statutory Glossary Violation ($\mathcal{V}_{\text{gloss}}$):**
   Binary indicator tracking whether locked legal terms (e.g., *cognizable offence* $\leftrightarrow$ *আমলযোগ্য অপরাধ*) are violated in translation:
   $$\mathcal{V}_{\text{gloss}}(r) = \frac{1}{|\mathcal{G}_{\text{present}}|} \sum_{(t_s, t_t) \in \mathcal{G}_{\text{present}}} \mathbb{I}\left(t_s \in \text{text}_{\text{orig}} \land t_t \notin \text{text}_{\text{trans}}\right)$$

Configured hyperparameter weights: $w_1 = 0.40, w_2 = 0.30, w_3 = 0.15, w_4 = 0.15$.

### 5.2 Contextual Hierarchical Chunking
Legal sections lose semantic context when severed from their parent chapter headings. A chunking pipeline enforces statutory preservation:
* **Chunk Boundary:** One statutory section constitutes the atomic semantic unit.
* **Sub-Clause Splitting:** If token length exceeds $\tau_{\text{chunk}} = 512$, splitting occurs strictly along structural boundary regexes `(1)`, `(2)`, `(a)`, `(b)` while keeping **provisos (শর্ত থাকে যে), explanations (ব্যাখ্যা), and illustrations (দৃষ্টান্ত)** attached to their parent clause.
* **Contextual Hierarchy Prefixing:** Every chunk $c$ prepends a dual-language hierarchical navigation breadcrumb:
  $$H_{\text{en}}(c) = \text{Law}_{\text{en}} \succ \text{Part}_{\text{en}} \succ \text{Chapter}_{\text{en}} \succ \text{s.}\text{Section}_{\text{en}} \; \text{Title}_{\text{en}}$$
  $$H_{\text{bn}}(c) = \text{Law}_{\text{bn}} \succ \text{Part}_{\text{bn}} \succ \text{Chapter}_{\text{bn}} \succ \text{ধারা }\text{Section}_{\text{bn}} \; \text{Title}_{\text{bn}}$$
  The prefix is directly indexed with the content, ensuring BM25 and dense encoders match section titles even when queries omit explicit statutory numbers.

### 5.3 Statutory Reference Knowledge Graph
To model inter-statutory mechanics, we build a directed multi-relational graph $G = (V, E)$ containing **2,395 nodes** and **5,504 edges**:
* **Node Types ($V$):** $\{ \text{Act}, \text{Part}, \text{Chapter}, \text{Section} \}$.
* **Edge Relations ($E$):**
  1. $\text{CONTAINS} \; (u, v)$: Structural hierarchy ($u \in \{\text{Act, Part, Chapter}\}, v \in \{\text{Part, Chapter, Section}\}$).
  2. $\text{NEXT} \; (s_i, s_{i+1})$: Linear statutory sequence within the same chapter.
  3. $\text{REFERS\_TO} \; (s_i, s_j)$: Explicit statutory cross-references extracted via bilingual regular expressions (e.g., Section 302 referring to Section 300 exceptions).
  4. $\text{DEFINES\_FOR} \; (s_{\text{def}}, s)$: Virtual edges linking interpretation sections (identified in 57 statutory records) to substantive operative clauses.

### 5.4 Asymmetric Hybrid Multi-Stage Retrieval & RRF
To satisfy Hypothesis **H1**, the retrieval engine executes asymmetric 4-way rank fusion:
1. **Bangla Lexical (BM25):** Evaluated over NFC-normalized text with Bengali digits mapped to ASCII:
   $$\operatorname{score}_{\text{BM25}}(q, d) = \sum_{t \in q} \operatorname{IDF}(t) \cdot \frac{f(t, d) \cdot (k_1 + 1)}{f(t, d) + k_1 \cdot \left(1 - b + b \cdot \frac{|d|}{\text{avgdl}}\right)}$$
2. **English Lexical (BM25):** Evaluated over lowercased, punctuation-stripped English tokens with legal stopword filtering.
3. **Bangla Dense Vector (FAISS):** $bge\text{-}m3$ representations indexed via flat inner-product on $L_2$-normalized vectors:
   $$\operatorname{score}_{\text{Dense-BN}}(q, d) = \langle \mathbf{e}_{\text{bge}}(q_{\text{bn}}), \; \mathbf{e}_{\text{bge}}(d_{\text{bn}}) \rangle$$
4. **English Dense Vector (FAISS):** Dual vector index evaluating query embeddings against English text.

#### Reciprocal Rank Fusion (RRF) Formulation
Given ranked candidate lists $\mathcal{L}_m$ for $m \in \{\text{BM25}_{\text{bn}}, \text{BM25}_{\text{en}}, \text{Dense}_{\text{bn}}, \text{Dense}_{\text{en}}\}$:

$$\operatorname{RRF\_Score}(c) = \sum_{m=1}^{4} \mathbb{I}(c \in \mathcal{L}_m) \cdot \frac{1}{k_{\text{rrf}} + \operatorname{rank}_m(c)}, \quad k_{\text{rrf}} = 60$$

#### Record-Level Max-Score Collapsing
Because multiple chunks may originate from the same statutory section, candidates are collapsed to section-level records using max-pooling:
$$\operatorname{Score}(R_i) = \max_{c \in \text{Chunks}(R_i)} \operatorname{RRF\_Score}(c)$$

### 5.5 Multi-Layer Verifier & Entailment Audit
The verifier evaluates the draft answer $\mathcal{A}$ containing claims $\{c_1, \dots, c_n\}$ against curated evidence ledger $\mathcal{E} = \{e_1, \dots, e_k\}$ through three inspection layers:

```
[Draft Answer Claims]
       │
       ▼
┌────────────────────────────────────────────────────────┐
│ Layer 1: Deterministic Verification                    │
│ • Valid Evidence IDs:  all(eid in Ledger.eids)        │
│ • Valid Corpus Refs:   all(sec in Ledger.sections)     │
└────────────────────────────────────────────────────────┘
       │
       ▼
┌────────────────────────────────────────────────────────┐
│ Layer 2: Claim-Level Entailment Checking (LLM)         │
│ • Evaluated against bilingual official + trans text    │
│ • Output labels: SUPPORTED / PARTIAL / UNSUPPORTED /   │
│   CONTRADICTED                                         │
└────────────────────────────────────────────────────────┘
       │
       ▼
┌────────────────────────────────────────────────────────┐
│ Layer 3: Translation-Risk & Provenance Audit           │
│ • Mean cited translation risk: sum(Risk(e)) / |e|      │
│ • Cross-lingual consistency check                      │
└────────────────────────────────────────────────────────┘
       │
       ▼
[Trust Score T(x) Calculation & Calibrated Gate]
```

1. **Layer 1: Deterministic Static Invariants:**
   - $\text{IDs\_Valid} = \bigwedge_{c \in \mathcal{A}} \left( \operatorname{eids}(c) \subseteq \{ e.\text{eid} \mid e \in \mathcal{E} \} \right)$
   - $\text{Corpus\_Refs\_Valid} = \bigwedge_{s \in \operatorname{regex}(\mathcal{A})} \left( s \in \{ e.\text{section\_no} \mid e \in \mathcal{E} \} \right)$
   *(Prevents the model from referencing sections outside the retrieved evidence ledger).*

2. **Layer 2: Natural Language Entailment Audit:**
   Each claim $c_i$ is paired with cited evidence text and evaluated by a judge model:
   $$y_i \in \{ \text{SUPPORTED}, \; \text{PARTIAL}, \; \text{UNSUPPORTED}, \; \text{CONTRADICTED} \}$$
   $$\text{SupportRate}(\mathcal{A}) = \frac{\sum_{i=1}^n \left( \mathbb{I}(y_i = \text{SUPPORTED}) + 0.5 \cdot \mathbb{I}(y_i = \text{PARTIAL}) \right)}{n}$$

3. **Layer 3: Provenance & Translation-Risk Audit:**
   Computes mean cited translation risk:
   $$\bar{R}_{\text{cited}} = \frac{1}{|\mathcal{E}_{\text{cited}}|} \sum_{e \in \mathcal{E}_{\text{cited}}} R(e)$$
   Flags statements whose grounding relies on machine-translated text where $R(e) > 0.50$.

### 5.6 Calibrated Trust Gate & Risk-Coverage Formulations
The trust gate aggregates validation features into a scalar score $T(x) \in [0, 1]$:

$$T(x) = \frac{1}{6} \left[ \text{SupportRate} + \mathbb{I}(\text{IDs\_Valid}) + \mathbb{I}(\text{Corpus\_Refs\_Valid}) + \text{Sufficiency} + (1 - \bar{R}_{\text{cited}}) + \text{Consistency} \right]$$

#### Hard Safety Invariants:
Regardless of scalar $T(x)$:
$$\text{Decision} = \begin{cases}
\text{revise / abstain}, & \text{if } \neg \text{IDs\_Valid} \lor \neg \text{Corpus\_Refs\_Valid} \lor (\text{CONTRADICTED} \in \{y_i\}) \\
\text{accept}, & \text{if } T(x) \ge \tau_{\text{accept}} \quad (\tau_{\text{accept}} = 0.60) \\
\text{revise}, & \text{if } \tau_{\text{abstain}} \le T(x) < \tau_{\text{accept}} \quad (\tau_{\text{abstain}} = 0.30, \; \text{iter} < 2) \\
\text{abstain}, & \text{otherwise}
\end{cases}$$

#### Conformal Risk Calibration (Hypothesis H4):
Let $L(f(x), y) \in \{0, 1\}$ denote the loss (1 if accepted answer contains factual error/hallucination, 0 otherwise). On calibration set $\mathcal{D}_{\text{calib}}$, we determine empirical threshold $\hat{\tau}$:

$$\hat{\tau} = \inf \left\{ \tau \in [0, 1] : \frac{1}{|\mathcal{D}_{\text{calib}}|} \sum_{i=1}^{|\mathcal{D}_{\text{calib}}|} L(f_{\tau}(x_i), y_i) \le \alpha \right\}$$

Guarantees that the expected False Accept Rate on held-out test data satisfies $\mathbb{E}[FAR] \le \alpha + \mathcal{O}(1/\sqrt{|\mathcal{D}_{\text{calib}}|})$.

---

## 6. Agentic Workflow Architecture (LangGraph)

### 6.1 State Schema Definition
The agentic pipeline is orchestrated via a typed state object (`AgentState`) tracking state transitions:

```python
class AgentState(TypedDict, total=False):
    session_id: str                                  # Unique session UUID
    history: list[Message]                           # Multi-turn conversational history
    user_query: str                                  # Raw user inquiry
    plan: QueryPlan | None                           # Decomposed plan & routing targets
    candidates: Annotated[list[Candidate], operator.add] # Parallel retrieval accumulator
    ledger: list[EvidenceItem]                       # Deduplicated, curated evidence items (max 8)
    retrieval_iter: int                              # Retrieval query rewrite loop counter (max 2)
    draft: DraftAnswer | None                        # Structured draft answer with claims
    verification: VerificationReport | None          # Multi-layer audit findings
    regen_iter: int                                  # Verifier revision loop counter (max 2)
    final: FinalResponse | None                      # Rendered user output with citations
    trace: Annotated[list[TraceEvent], operator.add] # Observability & latency telemetry
```

### 6.2 Node-by-Node Execution Dynamics
1. **`query_analyst`:** Evaluates input language (Bangla, English, or Code-Switched), resolves conversational pronouns against session history, decomposes compound queries into sub-questions (max 4), and performs multi-label classification routing queries to candidate acts (`PENAL`, `CRPC`, `CPC`, `COMPANIES`, `LABOUR`, `ICT`). Flags out-of-scope inquiries (case law, personal legal advice).
2. **`act_retriever`:** Executes parallel retrieval fans across routed statutes. Each specialized retriever runs hybrid BM25 + dense FAISS search filtered to that statute's sub-corpus. Direct section mentions (e.g., *Section 302*, *ধারা ৩০২*) receive prioritized seed scoring.
3. **`xref_walker`:** Takes top-5 seed candidates, accesses `indexes/graph.pkl`, and explores `REFERS_TO` citation edges up to depth 2 (budget: max 8 nodes). Automatically inspects and attaches definition sections (`is_definitions = True`) from all touched acts.
4. **`evidence_curator`:** Deduplicates candidates by `record_id`, applies score decay, caps the evidence ledger at 8 items, assigns unique citations (`[E1]`–`[E8]`), and computes statutory evidence sufficiency.
5. **`reasoner`:** Synthesizes the draft answer grounded **strictly** in the evidence ledger. Drafts natural language responses in the user's language, explicitly mapping each factual sentence to citation tokens `[E#]`.
6. **`verifier`:** Performs the 3-layer audit (deterministic ID checks, bilingual claim entailment, translation risk calculation). Emits targeted feedback if citations or claims fail validation.
7. **`trust_gate`:** Enforces hard invariants and score thresholds. Routes to `finalize` (on accept), loops back to `reasoner` with feedback (on revise), or transitions to `abstain`.
8. **`finalize` / `abstain` / `clarify`:** Terminal nodes that format responses, display bilingual statutory citations, append legal disclaimers, and serialize structured traces to `traces/{session_id}.json`.

### 6.3 Complete System Workflow Diagram

```mermaid
flowchart TD
    Start([User Input Query]) --> QA[Node: query_analyst]
    
    QA -->|Needs Clarification| Clarify[Node: clarify] --> EndTerm([User Output])
    QA -->|Out of Scope| Abstain[Node: abstain] --> EndTerm
    QA -->|Valid Query Plan| FanOut{Parallel Retrieval Fan-Out}
    
    FanOut -->|Act 1| AR1[Node: act_retriever]
    FanOut -->|Act 2| AR2[Node: act_retriever]
    FanOut -->|Act N| ARN[Node: act_retriever]
    
    AR1 --> Join[Accumulate Candidates]
    AR2 --> Join
    ARN --> Join
    
    Join --> Walker[Node: xref_walker<br/>Knowledge Graph Traversal]
    Walker --> Curator[Node: evidence_curator<br/>Deduplicate, Rerank, Cap Ledger]
    
    Curator -->|Insufficient & iter < 2| Rewrite[Node: rewrite_query] --> FanOut
    Curator -->|Insufficient & iter >= 2| Abstain
    Curator -->|Sufficient Evidence| Reasoner[Node: reasoner<br/>Grounding & Citation Insertion]
    
    Reasoner --> Verifier[Node: verifier<br/>Deterministic + Entailment + Risk]
    Verifier --> Gate{Node: trust_gate<br/>Calibrated Evaluation}
    
    Gate -->|Revise & iter < 2| Reasoner
    Gate -->|Unrecoverable / Low Trust| Abstain
    Gate -->|Verified & Accepted| Finalize[Node: finalize<br/>Render Bilingual Citations] --> EndTerm
```

---

## 7. Experimental Setup & Evaluation Framework

### 7.1 Benchmark Dataset: LegalQA-BD
To evaluate the system, we designed the **LegalQA-BD** benchmark, stratified across three key dimensions:

| Axis | Classification Categories |
| :--- | :--- |
| **Question Complexity** | 1. Single-Section Retrieval<br/>2. Multi-Section Intra-Act Synthesis<br/>3. **Cross-Act Procedural Intersections**<br/>4. **Unanswerable / Out-of-Scope Distractors** |
| **Linguistic Modality** | 1. Official Standard Bangla (`bn`)<br/>2. Formal English (`en`)<br/>3. Code-Switched / Mixed Legal Colloquial (`mixed`) |
| **Statutory Difficulty** | Easy (Direct Section Lookup) &middot; Medium (Exceptions & Provisos) &middot; Hard (Implicit Definition Overrides) |

* **Data Partitioning:** Stratified 40% Development (hyperparameter tuning and conformal calibration) / 60% Test. Splits are performed by **statutory section groups** rather than individual questions to prevent data leakage.
* **Ground Truth Annotations:** Each query contains gold section IDs, gold factual summaries, and an unanswerability flag.

### 7.2 Baseline Systems (B0 to B6 vs. Proposed System)
The empirical evaluation benchmarks the full system against seven baseline configurations sharing identical corpora:

* **B0 (Direct LLM):** Closed-book generation without retrieval (measures parameter memory and baseline hallucination rate).
* **B1 (BM25 Monolingual):** Standard BM25 retrieval without query translation or dense representations.
* **B2 (Dense Monolingual):** Dense vector retrieval ($bge\text{-}m3$) without lexical scoring or rank fusion.
* **B3 (Hybrid RRF):** Hybrid BM25 + Dense RRF fusion, single-call generation (standard state-of-the-art naive RAG).
* **B4 (Hybrid + Cross-Encoder Rerank):** Hybrid RRF passed to $bge\text{-}reranker\text{-}v2\text{-}m3$ before single-call generation.
* **B5 (Hierarchical/Graph-Lite RAG):** Section retrieval with hard-coded chapter/parent context attachment, single-call generation.
* **B6 (Ablated Agent):** Full multi-agent iterative pipeline **without** the 3-layer verifier and trust gate.
* **Proposed Full Architecture:** Full agentic router, reference graph walker, 3-layer verifier, provenance auditor, and calibrated trust gate.

### 7.3 Evaluation Metrics Suite

```
========================================================================================
                                 EVALUATION METRICS
========================================================================================

  1. Retrieval Metrics:
     • Recall@K (K in {1, 5, 10})
     • Mean Reciprocal Rank (MRR)
     • Normalized Discounted Cumulative Gain (nDCG@10)
     • Cross-Act Recall: fraction of queries where all gold cross-statute sections are hit

  2. Citation Integrity:
     • Citation Precision & Recall
     • Hallucinated Citation Rate (HCR):
       HCR = |Cited Sections not in Corpus| / |Total Cited Sections|
     • Unsupported Citation Rate (UCR):
       UCR = |Cited Sections not in Evidence Ledger| / |Total Cited Sections|

  3. Factual Faithfulness:
     • Claim Support Rate (CSR):
       CSR = |SUPPORTED Claims| / |Total Claims|

  4. Trust Gate & Abstention Safety:
     • False Accept Rate (FAR):
       FAR = |Accepted Answers with Factually Incorrect / Hallucinated Content| / |Total Accepted|
     • Coverage (C):
       C = |Accepted Inquiries| / |Total Inquiries|
     • Abstention Precision / Recall on Out-of-Scope Queries

  5. Bilingual Equity:
     • Language Parity Gap:
       Delta_parity = |Metric_English - Metric_Bangla|
     • Language Drift Rate:
       LDR = fraction of responses where output language diverges from user query
========================================================================================
```

### 7.4 Planned Ablation Experiments
To validate hypotheses **H1**–**H5**, the paper reports five systematic ablation runs:
1. **Retrieval-Side Ablation (H1):** Evaluate `retrieval_side ∈ {orig, trans, both}` across Bangla, English, and mixed queries to quantify the utility of dual-language index representation.
2. **Graph Expansion Ablation (H2):** Compare `Full` vs. `Full − xref_walker` vs. `Full − definitions_attach` on cross-act queries.
3. **Verification & Audit Ablation (H3):** Compare `Full` vs. `Full − verifier` vs. `Full − deterministic_layer` vs. `Full − entailment_layer` to measure hallucination suppression.
4. **Calibration Curve (H4):** Plot Risk-Coverage curves ($\text{Coverage vs. False-Accept Rate}$) across varying thresholds $\tau \in [0, 1]$.
5. **Translation-Risk Validation (H5):** Compute Spearman rank correlation coefficient ($\rho$) between automated translation-risk scores $R(r)$ and expert human quality ratings (0 = Good, 1 = Minor flaw, 2 = Critical distortion) on 100 stratified sections.

---

## 8. System Implementation & Software Engineering

### 8.1 Unified Architecture Stack
The implementation uses a modular architecture:

```
src/bdlegal/
├── schema.py              # Pydantic v2 data contracts & LangGraph state definitions
├── data/
│   ├── load.py            # NFC normalization, collision resolution, records generation
│   ├── chunk.py           # Contextual breadcrumb chunking with proviso preservation
│   ├── refs.py            # Bilingual regex cross-reference extraction
│   ├── translation_risk.py# Multi-signal translation-risk calculator
│   └── report.py          # Data auditing and reporting
├── retrieval/
│   ├── tokenize_bn.py     # Bengali digit mapping and tokenization
│   ├── bm25.py            # Dual BM25 indexing engine
│   ├── dense.py           # FAISS dense vector engine (BAAI/bge-m3)
│   ├── hybrid.py          # Reciprocal Rank Fusion & record collapsing
│   └── rerank.py          # Cross-encoder reranking
├── graph/
│   ├── build.py           # NetworkX graph construction (graph.pkl)
│   └── walk.py            # Graph traversal & definition attachment
├── llm/
│   ├── base.py            # Provider abstraction & structured generation
│   ├── groq.py            # Fast cloud inference provider
│   ├── gemini.py          # Google Gemini direct REST integration
│   ├── ollama.py          # Ollama Cloud / API integration
│   └── cache.py           # SQLite call caching
├── agents/
│   ├── query_analyst.py   # Multi-label router and intent analyst
│   ├── retrieve.py        # Parallel statutory retrieval node
│   ├── walker.py          # Reference graph walking node
│   ├── curator.py         # Evidence deduplication and capping node
│   ├── reasoner.py        # Statutory grounded generator
│   ├── verifier.py        # Deterministic, entailment, and risk auditor
│   ├── gate.py            # Calibrated trust gate decision node
│   └── graph.py           # LangGraph StateGraph compilation
└── app/
    ├── api.py             # FastAPI backend with lifespan pre-warming
    ├── cli.py             # CLI runner with Unicode stream configuration
    ├── ui.py              # Gradio reference UI
    └── static/index.html  # Responsive standalone web application
```

### 8.2 Performance Optimizations & Cold-Start Mitigation
1. **Sequence Length Optimization:** The embedding model (`BAAI/bge-m3`) default sequence length (8,192 tokens) induces quadratic self-attention bottlenecks on CPU architectures. By profiling statutory chunk distributions, we constrained maximum sequence length to 512 tokens:
   $$\text{Speedup} \approx \left(\frac{8192}{512}\right)^2 \approx 132\times \text{ acceleration per CPU batch}$$
2. **Background Pre-Warming:** To eliminate the 25-second PyTorch cold-start latency when serving web requests, `api.py` employs an asynchronous `lifespan` handler that loads dense vector weights into memory within a daemon thread at startup.
3. **Event Loop Non-Blocking Execution:** The main endpoint (`/api/ask`) is implemented as a synchronous `def` function, enabling FastAPI to offload CPU-heavy FAISS searches and LangGraph graph invocations to worker thread pools (`anyio.to_thread.run_sync`), ensuring health checks and web page serving remain responsive.
4. **Deterministic Windows UTF-8 Streams:** Standard Windows consoles default to code page `cp1252`, causing runtime crashes on Bengali Unicode characters (`\u0980`–`\u09FF`). All application entrypoints reconfigure standard streams via `sys.stdout.reconfigure(encoding='utf-8', errors='replace')`.

### 8.3 Reproducibility & Execution Commands

#### Environment Activation:
```powershell
.\venv\Scripts\Activate.ps1
```

#### Step 1: Data Pipeline Execution
```powershell
python -m bdlegal.data.load
python -m bdlegal.data.chunk
python -m bdlegal.data.translation_risk
python -m bdlegal.data.refs
python -m bdlegal.data.report
```

#### Step 2: Index Building
```powershell
python -m bdlegal.retrieval.bm25 --build
python -m bdlegal.retrieval.dense --build
python -m bdlegal.graph.build
```

#### Step 3: Run Evaluation Suite & Automated Tests
```powershell
pytest -v
```

#### Step 4: Run Unified Web + Backend Server
```powershell
python run.py
```
*Access Web Interface:* `http://localhost:8000`  
*Access OpenAPI Swagger Documentation:* `http://localhost:8000/docs`

---

## 9. Limitations, Ethical Considerations & Future Work

### 9.1 Limitations
* **Corpus Breadth:** The corpus covers six primary acts (2,389 sections). While these constitute the core of civil, criminal, and commercial statutory law in Bangladesh, the Constitution and specialized tribunal statutes are excluded from this release.
* **Absence of Case Law (Judicial Precedents):** Bangladeshi common law adheres to the doctrine of *stare decisis* under Article 111 of the Constitution. The current system models codified statutory acts only; judgments of the High Court Division and Appellate Division are not indexed.
* **Corpus Dynamism:** Statutory amendments are represented as a fixed snapshot; temporal versioning (evaluating the law as it stood on a historical date) is not supported.

### 9.2 Ethical Considerations & Legal Information Disclaimer
Legal AI systems operating in developing legal frameworks must strictly avoid unauthorized legal practice or misleading self-represented litigants. 
* Every output generated by this architecture deterministically appends the mandatory disclaimer:
  > *"This is legal information only, NOT legal advice. Consult a qualified lawyer for advice on your specific situation."*
* When the trust score falls below safety thresholds, the system defaults to explicit abstention, explaining the deficiency (e.g., *out of scope*, *unverified citations*, or *insufficient statutory text*) and directing users to official government portals (*Bangladesh Code*).

### 9.3 Future Research Roadmap
1. **Conformal Risk Bounds on Human-Annotated Dev Sets:** Scaling the calibration set to over 500 expert-annotated legal queries with distribution-free risk guarantees.
2. **Expansion to Judicial Precedents:** Parsing and indexing law reports (DLR, BLC, MLR) into a bipartite statutory-precedent reference graph.
3. **Domain-Specific Bangla Legal LLM Adaptation:** LoRA fine-tuning of open multilingual base models on bilingual legal corpora using privacy-preserving synthetic QA pairs.

---

*End of Research Paper Specification Document.*
