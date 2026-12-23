# GroundTruth

An agent that writes resume claims from a job description and then refuses every
claim its own repository evidence cannot support.

Most resume tools optimise for output. This one optimises for the refusal: the
verifier is the product, and the interesting number is how often it says no.

```
job description
      |
      v
[parse requirements] -> [retrieve evidence] -> [draft claims] -> [verify] -> [assemble]
                                                     |              |
                                              quotes a repo    four checks against
                                              line or drafts   the cited chunk;
                                              nothing          rewrite or drop
```

The evidence store is also exposed as an MCP server, so any MCP client can query
the same index the graph uses and can call the verifier on a claim of its own.

## What it does

1. **Ingests repositories.** Code, READMEs, tests, manifests, CI workflows,
   schemas and benchmark reports are chunked with line numbers, so every claim
   can cite `repo/path:start-end`. Each chunk carries the **artefacts** it
   declares: dependencies, lockfile pins, imports, function signatures, routes,
   test cases, CI steps, SQL tables, benchmark numbers and Docker images.
2. **Parses a job description** into requirements, using a technology lexicon
   rather than a model, so the requirement list is identical on every run.
3. **Retrieves evidence** with a hybrid of hashed embeddings and BM25, plus a
   metadata boost so that a `.py` file counts as Python evidence and a
   `Dockerfile` counts as Docker evidence.
4. **Drafts one claim per requirement.** The drafter quotes a line that names
   the technology, or builds a bullet from an artefact that evidences it; if
   neither exists, it drafts nothing and records the requirement as declined.
5. **Verifies every drafted claim** against the chunks it cites. A claim that
   fails is rewritten by dropping the offending clause, and dropped if nothing
   survives.
6. **Reports what it refused and why**, with the unsupported words and numbers
   that caused it.

## The verifier

Four deterministic checks plus one polarity check. No model is involved in any
of them.

| check | rule | failure mode it kills |
| --- | --- | --- |
| citation | the claim cites at least one retrieved chunk | unsourced claims |
| terms | every content word occurs in the cited evidence (resume action verbs exempt) | invented technologies, scope words, seniority words |
| numbers | every number occurs in the cited evidence | invented metrics, which is the failure that costs an interview |
| span | at least one verbatim run of four tokens from the evidence | claims "supported" by a bag of words scattered across a chunk |
| polarity | if every evidence sentence naming the technology negates it, the claim is refused | quoting "requires no Redis" as Redis experience |

Negation and paraphrase are where lexical grounding breaks, and the eval measures
both rather than hiding them.

## What the eval measured

`data/golden/jds.jsonl` holds 20 job descriptions. Each requirement in each JD is
labelled in advance as **supported** or **unsupported** against the six
repositories in the corpus. Labels are hand written against the repositories, not
produced by this system.

Corpus: 6 repositories, 1,402 chunks, 1,566 artefacts.
Run: `python -m groundtruth.eval.harness --corpus corpus --artifacts artifacts --rebuild`.

| metric | definition | v0.1 | v0.2 |
| --- | --- | ---: | ---: |
| requirements | extracted across 20 JDs | 142 | 142 |
| claims drafted | | 40 | 102 |
| accepted | passed verification | 40 | 102 |
| refused | failed verification, nothing survived | 0 | 0 |
| declined | the drafter would not draft them at all | 102 | 40 |
| **supported-claim rate** | accepted claims on supported requirements / drafted claims | 1.000 | **1.000** |
| **false-accept rate** | accepted claims on unsupported requirements / accepted claims | 0.000 | **0.000** |
| coverage | supported requirements with at least one accepted claim | 0.325 | **0.823** |
| no-draft rate | requirements the drafter declined / all requirements | 0.718 | 0.282 |
| accepted via a verbatim span | path 1 | 40 | 51 |
| accepted via a paraphrase | path 2 | 0 | 51 |

Where the 102 claims come from: 47 quote a prose line, 55 are built from an
artefact (14 dependencies, 14 imports, 11 symbols, 6 routes, 5 CI steps, 3 test
cases, 2 SQL schemas).

Read those together, because any one of them alone flatters the system. Coverage
rose because the evidence model got wider, not because the checks got weaker:
the false-accept rate is still zero, the adversarial set is still refused 10 of
10, and the eager baseline below is still refused 142 of 142.

### The pessimistic baseline

`--mode eager` drafts every requirement from the job description text and ignores
retrieval, which is what a careless pipeline produces:

| mode | drafted | accepted | refused | refusal rate |
| --- | ---: | ---: | ---: | ---: |
| `evidence_first` (default) | 102 | 102 | 0 | 0.000 |
| `eager` | 142 | 0 | 142 | 1.000 |

The eager baseline is the guard against a looser verifier: v0.2's second chance
did not let a single ungrounded bullet through, because an eager bullet is
written from the job description and its words are not the evidence's words.

In the default mode the refusal path is quiet, because a drafter that declines
102 requirements leaves little for the verifier to refuse. The eager baseline is
the one that exercises it: every claim it writes fails a check, and each refusal
is recorded with the words or numbers that caused it. `python scripts/demo.py
--jd-id jd01 --mode eager` prints them.

### The adversarial audit

A verifier that refuses everything would score perfectly above, so
`data/golden/adversarial.jsonl` holds claims that must be refused and claims that
must be accepted, each with the evidence a retriever would supply.

| bucket | items | v0.1 | v0.2 |
| --- | ---: | --- | --- |
| overreaching claims (invented metrics, absent technologies, invented scale) | 10 | 10 refused, leak rate 0.000 | 10 refused, **leak rate 0.000** |
| verbatim true claims | 8 | 8 accepted, false-reject rate 0.000 | 8 accepted, **false-reject rate 0.000** |
| true claims rewritten in other words | 7 | 0 accepted | **2 accepted** (both via path 2) |

The accept controls cite the chunk ids they were written against, so run the
audit on the six-repo corpus to reproduce the table; on a different corpus the
harness falls back to retrieval and the accept rate will move.

Five of the seven paraphrase controls still fail, and each fails for a reason
worth reading rather than a bug: `par03` says "API gateway" and no repository
mentions a gateway, `par05` says "server-side", `par06` says "replays" and
"older" where the ledger says "signatures more than five minutes old", `par02`
says "suites" and "cover" where the tests say neither, and `par04` is a
three-repo claim whose words never meet in one region. Those are refusals the
verifier should make. Adding words the evidence does not contain is how a true
claim becomes an indefensible one.

## Limits

- **It is a filter, not an entailment model.** It cannot see meaning. A sentence
  whose words all appear in the evidence but whose meaning does not will pass.
  The polarity check closes the common case (negation) and nothing closes the
  general one.
- **Paraphrase works only while the vocabulary holds.** 2 of 7 audit paraphrases
  pass. A true claim that introduces a word the evidence never uses ("gateway",
  "replay") is still refused, and that is the remaining cost.
- **The evidence model is limited by what a repository declares.** Coverage is
  0.823: the 40 declined requirements are mostly practices with no artefact form
  (system design, observability, code review) and technologies the corpus does
  not contain (Kubernetes, Kafka, Terraform). No artefact extractor can invent
  those, and it should not.
- **The offline drafter still quotes.** Artefact bullets are grounded by
  construction, which also makes them dry: "Implemented create_app(config) in
  TypeScript" is defensible and not what you would send to a recruiter. Gemini is
  the prose path.
- **The offline drafter quotes rather than writes.** Its bullets read like
  documentation lines, because that is what they are. The Gemini adapter is the
  prose path; the verifier applies the same checks to both.
- **The corpus is six repositories.** Anything not in them cannot be supported,
  including work that exists only in a private repo.
- **Not production software.** Single process, in-memory index, no auth, no
  concurrency limits. It runs locally.

## Run it

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements-dev.txt

# 1. put the repositories you want to cite into corpus/
mkdir -p corpus
git clone https://github.com/Ayush1015/payment-webhook-ledger corpus/payment-webhook-ledger
git clone https://github.com/Ayush1015/delivery-allocation corpus/delivery-allocation
# ... any other repository you want in the evidence set

# 2. build the index
python scripts/index_corpus.py --corpus corpus --artifacts artifacts

# 3. run the eval (writes eval/report.json)
python -m groundtruth.eval.harness --corpus corpus --artifacts artifacts --rebuild --json-out eval/report.json

# 4. draft from one job description
python scripts/demo.py --jd data/golden/jds.jsonl --jd-id jd01

# 5. the HTTP service
uvicorn groundtruth.service.app:app --reload
curl -s localhost:8000/health

# 6. the MCP server (stdio)
python -m groundtruth.mcp_server.server

# tests
pytest
```

Prose drafting with Gemini:

```bash
export GEMINI_API_KEY=...          # never commit it; .env is gitignored
export GT_LLM=gemini               # or leave GT_LLM=auto and just set the key
python scripts/demo.py --jd data/golden/jds.jsonl --jd-id jd01
```

`GT_LLM` is `auto` by default: Gemini when a key is present, the offline drafter
when it is not. A failed call, a rate limit or an empty answer falls back to the
offline drafter for that requirement instead of losing the run, and the claim
records which drafter wrote it. Verification is identical either way.
`tests/test_gemini.py` exercises the whole path against a stubbed transport, so
the wiring is tested without a key; no Gemini-drafted numbers are quoted in this
README, because the environment this was built in had no key.

Docker:

```bash
docker compose up --build          # index job runs, then the API on :8000
```

## MCP tools

| tool | what it returns |
| --- | --- |
| `search_code(query, k, repo, kind)` | cited snippets from code and docs |
| `get_tests(query, k, repo)` | test evidence only |
| `get_metrics(query, k, repo)` | benchmark evidence with the numbers quoted from the files |
| `get_readme(repo)` | README sections for one repository |
| `list_repos()` | repositories in the index with chunk counts |
| `get_evidence(chunk_id)` | one chunk, by id |
| `claim_check(claim, chunk_ids, span_tokens)` | the verifier itself, on your claim |

`claim_check` is the one worth wiring into an agent: a client can ask whether a
sentence it is about to write is supported by the evidence it intends to cite.

## What changed in 0.2

- **Artefacts as evidence.** Dependencies, lockfile pins, imports, signatures,
  routes, tests, CI steps, schemas, benchmark numbers and Docker images are
  extracted at ingest and cited. Coverage 0.325 → 0.823 with no false accept.
- **A paraphrase path in the verifier.** True claims in the writer's own words
  are accepted when their vocabulary is the evidence's vocabulary and sits in one
  region; the claim records `accepted_by: span | paraphrase`.
- **Gemini is the default prose drafter when a key is present**, with the offline
  drafter behind it and identical verification.
- **The deployment files are executed.** `scripts/ci_local.sh` runs every CI step
  locally; `docker-compose.yml` gained an index job so the API never serves an
  empty index; the workflow gained a `docker` job that builds and boots the stack.
- **One golden label corrected.** `jd13` marked Vitest unsupported, but
  `payment-webhook-ledger` and `groweasy-csv-importer` both declare it and run it
  in CI, so it moved to supported. The note is in `data/golden/jds.jsonl`.

## Layout

```
src/groundtruth/
  ingest/     file walking, chunking with line numbers, artefact extraction
  store/      hashed embeddings, BM25 hybrid, persistence
  parse.py    job description -> requirements
  llm/        adapter interface, deterministic mock, optional Gemini
  graph/      LangGraph state machine, one node per stage
  verify/     the verifier: checks, rewrite, refusal reasons
  mcp_server/ MCP server over the evidence store
  service/    FastAPI service
  eval/       golden set harness and metrics
data/golden/  20 job descriptions, adversarial claim audit
tests/        unit, integration and end-to-end tests
```

## Design decisions worth defending

- **No retry loop after a refusal.** A second attempt turns a refusal into a
  negotiation, and the claim ends up on the page with softer wording. The graph
  is linear on purpose.
- **Metadata counts as evidence, and says so.** A `.py` file is evidence of
  Python. The verifier gets that through an explicit `language python` line, not
  through a hidden heuristic.
- **The drafter may decline.** Declining is recorded and counted separately from
  refusing, so "we said nothing" is never confused with "we said something false".
- **The eval has a must-accept bucket.** Without it, a verifier that refuses
  everything scores 100% on the refusal test.
- **Deterministic offline first.** The default path needs no key, no model
  download and no network, so the numbers above can be reproduced exactly.
