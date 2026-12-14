# NexaTech Enterprise Knowledge Assistant (RAG on Databricks)

A retrieval-augmented generation (RAG) assistant that answers employee questions from a fictional company's internal policy PDFs, with citations, version awareness and a measured evaluation. Built end to end on **Databricks Free Edition**: Unity Catalog, Delta tables, Vector Search, Foundation Model APIs, MLflow.

**What makes it more than a demo:**

- **Version awareness.** Two archived policies contradict the current ones (annual leave was 22 days, now 25; passwords used to rotate every 90 days, now they don't). Metadata filtering keeps outdated answers out unless someone explicitly asks about the old rule.
- **Refusals and out-of-scope handling.** It declines to share another employee's salary and says "I couldn't find that" for topics that aren't in the knowledge base.
- **A measured evaluation.** 41 hand-written questions, scored for accuracy, groundedness (are claims supported by the retrieved text?) and retrieval, with the failures read and documented.

## Architecture

```mermaid
flowchart LR
    A[28 policy PDFs<br/>UC Volume] --> C[Parse + section chunking<br/>pypdf]
    M[manifest.json<br/>Delta: doc_manifest] --> C
    C --> D[Delta: doc_chunks<br/>212 chunks + metadata]
    D --> E[Vector Search<br/>Delta Sync index<br/>gte-large-en embeddings]
    Q[Question] --> R[Retriever<br/>top-k + is_current filter]
    E --> R
    R --> L[LLM: GPT OSS 120B<br/>grounded prompt]
    L --> X[Answer with citations]
    V[41 eval questions<br/>Delta: eval_questions] --> J[Judges: accuracy,<br/>groundedness, retrieval hit]
    X --> J
    J --> S[Delta: eval_results<br/>+ MLflow metrics]
```

## Dataset

A synthetic knowledge base of 28 PDFs (about 49 pages) for a fictional company, "NexaTech Solutions", across HR, IT, Finance, Engineering, Operations and Sales. It includes a `manifest.json` (title, department, version, status) and two archived, superseded policies. All content is fictional. See `data/`.

## Pipeline (notebooks)

| Notebook | What it does | Output |
|---|---|---|
| `01_setup_and_manifest` | Creates catalog, schema and Volume; unzips the PDFs; loads the manifest | `doc_manifest` (28 rows: 26 Active, 2 Archived) |
| `02_parse_and_chunk` | Extracts text, strips headers and footers, splits at numbered section headings, attaches metadata | `doc_chunks` (212 chunks) |
| `03_vector_index` | Creates the Vector Search endpoint and a Delta Sync index (embeddings: `databricks-gte-large-en`) | `doc_chunks_index` |
| `04_rag_chain` | Retriever, grounded prompt and `ask()` function | interactive RAG |
| `05_evaluation` | Runs the 41-question evaluation and logs results | `eval_results`, MLflow metrics |

## Key design decisions

- **Chunk by section, not by fixed size.** Each policy has numbered headings ("5. Carryover"), so a chunk is one self-contained rule. Headings are accepted only in sequence (1, 2, 3, ...) so numbered lists inside a section aren't mistaken for headings. Each chunk starts with the document name and section title so the embedding knows where it came from.
- **Metadata filtering for versions.** Every chunk carries `status` and `is_current`. Retrieval filters to current documents by default; archived ones are included only when the question is explicitly about history.
- **Grounded prompt with explicit rules.** Cite document and version, say "couldn't find" instead of guessing, label archived content as outdated, never apply a rule from one topic to another, and decline requests for another employee's personal data.
- **Evaluation separates three questions:** was retrieval right, was the main fact right, and was every claim supported by the sources.

## Evaluation

41 questions: 28 lookups, 5 multi-document, 3 out-of-scope, 2 archived-history, 2 salary refusals, 1 version trap. Model: GPT OSS 120B, top-k = 5. Questions and expected answers are in `data/nexatech_eval_questions.csv`.

**Final results (all 41 questions):**

| Metric | Score |
|---|---|
| Accuracy (main fact right) | 1.00 (41/41) |
| Grounded (no unsupported claims) | 0.95 (39/41) |
| Retrieval hit rate | 1.00 |
| Completeness (multi-document questions only) | 0.60 (3/5) |

![Evaluation summary](docs/images/evaluation_summary.png)

**How the evaluation itself improved.** The first scores looked worse than the system was, and reading the failures showed why:

| Run | Accuracy | Other | What I found and changed |
|---|---|---|---|
| 1 | 0.78 | | Judge was too strict: it failed correct answers that omitted secondary details (a contact email, a caveat). Split grading into **correct** (main fact) and **complete** (all details). |
| 2 | 0.95 | Completeness 0.56 | Both salary questions answered "I couldn't find that" instead of declining. Added an explicit refusal rule to the prompt. |
| 3 | 1.00 | Grounded 0.76 | Added a groundedness judge. Most flags were judge noise: it couldn't see section numbers, so correct citations looked unverifiable. Showed the judge the same labelled context the answering model saw. |
| 4 | 1.00 | Grounded 0.95 | Remaining flags are two real, minor issues (see below). |

Prompts and judges changed between runs, so these numbers show the evaluation maturing, not a clean model-versus-model comparison.

## Demo (Databricks AI Playground)

GPT OSS 120B with the Vector Search index attached as a tool, using `prompts/playground_system_prompt.txt`.

**Current policy: 25 days, cited to HR-003 v2.2, no mention of the old figure**

![Leave entitlement](docs/images/01_leave_entitlement.png)

**Asked about the old rule: answers 22 days, labels it archived and points to the replacement**

![Archived policy](docs/images/02_archived_policy_22_days.png)

**Another employee's salary: declines and points to HR (FIN-004)**

![Salary refusal](docs/images/03_salary_refusal.png)

**Multi-hop question (flight approval and reimbursement): two separate searches, covering FIN-001 and FIN-002**

![Flight searches](docs/images/04_flight_searches.png)

## Known limitations

- **Borrowed rule on the flight question.** The answer below says an unapproved flight is "at the employee's own risk." That phrasing comes from the *annual leave* policy (HR-003), which was retrieved alongside the travel policies. The travel and expense policies never say it. The groundedness judge catches this in the evaluation (Q31), and a prompt rule against cross-topic rules reduces it, but doesn't fully remove it.

  ![Flight answer showing the borrowed rule](docs/images/05_flight_answer_known_limitation.png)

- **Retrieval is measured at document level.** A multi-document answer can miss a specific rule (for example the Finance Director exception in FIN-001) while the retrieval hit rate still reads 1.00. A section-level metric would be stricter.
- **The retrieval benchmark is easy.** With 212 chunks, the right document is almost always in the top 5. Adding unrelated documents as distractors would make it a real test.
- **The same model answers and judges.** LLM judges can be lenient toward their own style, so failures and passes were both read by hand.
- **Small hand-written evaluation set** derived from the documents; it measures this corpus, not general RAG quality.
- **Not deployed as an app.** Databricks Free Edition apps are only accessible to authenticated workspace users, so there is no public demo link; the Playground screenshots above are the demo.

## Reproduce it

1. Create a Databricks Free Edition workspace.
2. Import the notebooks in `notebooks/` and run them in order. Each starts with a small config cell (`CATALOG`, `SCHEMA`); if you can't create a catalog, set it to one you already have.
3. Upload `data/NexaTech_Enterprise_RAG_PDF_Knowledge_Base.zip` to the Volume before running notebook 01, and `data/nexatech_eval_questions.csv` to the same Volume before notebook 05.
4. In notebook 05, the input boxes (`llm_endpoint`, `top_k`, `limit`) control the run; set `limit` to `0` for all 41 questions.
5. For Playground, add the index as a tool, choose a model labelled "Tools enabled" (GPT OSS 120B worked reliably; Llama 3.3 70B often skipped the search), and paste `prompts/playground_system_prompt.txt`.

Free Edition notes: serverless compute only, one Vector Search endpoint, restricted outbound internet. The `databricks-vectorsearch` package has been renamed `databricks-ai-search`; the old imports used here still work and print a deprecation warning.

## Repository layout

```
notebooks/   01-05, run in order
data/        evaluation questions (CSV) and the synthetic knowledge base (zip)
prompts/     system prompts used in the pipeline and in Playground
docs/images/ screenshots used in this README
```
