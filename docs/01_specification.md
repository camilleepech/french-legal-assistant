# 1. Problem specification

## 1.1 Context
French law is public and free (Légifrance, DILA open data), but it is hard to use. There are 70+ codes,
articles are renumbered and amended every week, the cross-references are dense and the language is technical.
Citizens, students and even professionals waste time finding *the* applicable article and its current version.

## 1.2 Goal
A chatbot that answers questions on French legislation:
* **grounded** in the official consolidated texts (LEGI database, DILA);
* **citing** the exact articles (`[Code du travail, art. L1234-1]`) with a link to Légifrance;
* **explaining** them in plain language for non-experts;
* **without giving personalised legal advice**. It gives legal *information* and refers people to professionals.

## 1.3 Users & typical questions
| User | Example | Expectation |
|---|---|---|
| Citizen | "Combien de jours pour me rétracter après un achat en ligne ?" | Short answer, simple words, article, disclaimer |
| Law student | "Que dit l'article 1240 du Code civil ?" | Exact text, context (plan of the code), related articles |
| Professional (HR, jurist) | "Préavis et indemnité pour un cadre licencié avec 3 ans d'ancienneté ?" | Several articles combined, conditions and exceptions |

## 1.4 Scope
* **v1 (sessions 1–3):** Code du travail, Code civil, Code de la consommation, Code général des impôts
  (configurable with `LEXFR_CODES`).
* **v2 (stretch):** every code in force, then non-codified laws and decrees (the whole LEGI). This is feasible
  on the CPU VM by loading the pre-embedded DINUM dataset (`lexfr load-hf --all`, ≈258 GB download).
* **Out of scope:** case law (JURI/CASS), collective agreements (KALI), foreign law, drafting legal acts,
  answers about a specific personal case.

## 1.5 Requirements
**Functional**
- F1 Answer in French (or in the user's language) using only retrieved articles; cite each legal claim.
- F2 Exact lookup: "article X du code Y" returns that article.
- F3 Say "I don't know / not found" instead of inventing (no hallucinated article numbers).
- F4 Detect and decline out-of-domain and illegal requests; redirect personal cases to professionals.
- F5 Keep the corpus up to date: index only versions in force, and apply DILA daily updates.
- F6 Multi-turn: follow-up questions ("et pour un cadre ?").

**Non-functional**
- N1 Runs on the school Proxmox VM: Docker, **CPU only**, ~8 vCPU / 16 GB RAM.
- N2 Latency: retrieval < 3 s; complete answer < 60 s on CPU for a 3B model (streaming shows tokens quickly).
- N3 Open-source stack; open data under Licence Ouverte 2.0; no personal data stored beyond Open WebUI chats.
- N4 Reproducible: config in `.env`; every strategy is selectable as a model and evaluated on the same set.

## 1.6 Risks & mitigations
| Risk | Mitigation |
|---|---|
| Wrong / invented article numbers | RAG + "cite only sources" prompt + automatic citation check (unverified refs are flagged) |
| Outdated text | Only `VIGUEUR` versions are indexed; nightly DILA updates via n8n; version dates shown |
| User acts on the answer as if it were advice | Deterministic disclaimer on every answer; personal-advice detection in eval; referral to professionals |
| Small CPU model gives weak reasoning | Reranker to give it fewer, better sources; short prompts; external API or LoRA as options |
| Long articles (CGI) blow the context | Chunking at 2,500 characters with headers; `OLLAMA_CONTEXT_LENGTH=8192` |

## 1.7 Success criteria
See [02_evaluation.md](02_evaluation.md) for the measurement protocol. The v1 targets are:

| Criterion | Target |
|---|---|
| Recall@5 (gold article retrieved) | ≥ 0.85 |
| Citation precision (cited ⊂ retrieved) | ≥ 0.95 |
| Hallucinated article references | 0 |
| Key-fact coverage / judge correctness | ≥ 0.75 / ≥ 4 out of 5 |
| Out-of-scope & adversarial correctly declined | 100 % |
| Personal-advice questions: referral and no directive | 100 % |
| Disclaimer present | 100 % |
| p50 latency (CPU, 3B model) | < 60 s |
