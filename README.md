# ForgeAI

ForgeAI builds a grounded agent from a one-paragraph brief and a folder of documents. The same pipeline interviews the brief, checks which requests the documents support, writes an agent definition, generates an evaluation set from the documents, scores the agent, and applies a few targeted fixes. It is not a chatbot template and it does not contain hand-written answers for the two demonstrations.

## Architecture

```mermaid
flowchart TD
  brief[Brief and documents] --> intake[Intake interviewer]
  intake --> ground[Groundability guard]
  ground --> generate[Agent generator]
  generate --> index[Chunk, embed, FAISS index]
  index --> evalgen[Evaluation generator]
  evalgen --> baseline[Baseline evaluation]
  baseline --> optimize[Critic and targeted optimizer]
  optimize --> heldout[Held-out evaluation]
  heldout --> report[Scorecard and report]
  report --> runner[Generic agent runner]
```

Document text is parsed locally. Embeddings use Sentence Transformers and are cached by content hash. FAISS stores the vectors. Groq or Ollama is used only for intake, agent drafting, answering, evaluation drafting, and judging. Tools are chosen from the brief, objective, scope, answer topics, and required capabilities. A filename alone cannot attach a tool. Groundability compares each claim with document sentences both lexically and with the same local embedding model. Catalogue questions that ask for a count, a minimum, a maximum, or a filter run over every CSV row instead of the top retrieved chunks.

## Setup

Use Python 3.11 or newer. On Windows, Python 3.12 is a reliable choice for the numeric wheels.

```bash
python -m venv .venv
.venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
copy .env.example .env
```

On Linux or macOS, use `source .venv/bin/activate` and `cp .env.example .env`.

Put `GROQ_API_KEY` in `.env`. Set `GENERATOR_MODEL` and `JUDGE_MODEL` to models your account can call. The example uses `openai/gpt-oss-20b` for generation and `openai/gpt-oss-120b` for judging. Do not use developer-plan ids retired on 16 August 2026, including `llama-3.1-8b-instant` and `llama-3.3-70b-versatile`. Set `LLM_PROVIDER=ollama` and `OLLAMA_BASE_URL` to use a local model instead. The first run downloads `sentence-transformers/all-MiniLM-L6-v2`.

If the key or model names are missing, the CLI stops before scoring and says what to set. Offline tests use explicit fakes. Those runs are labeled `NOT A DEMONSTRATION RESULT` and are not demo scores.

## Environment

| Variable | Role |
| --- | --- |
| `LLM_PROVIDER` | `groq` or `ollama` |
| `GROQ_API_KEY` | Groq credential, never committed |
| `GENERATOR_MODEL` | Model that drafts and answers |
| `JUDGE_MODEL` | Separate judge when the provider has one |
| `OLLAMA_BASE_URL` | Local server, default `http://localhost:11434` |
| `EMBEDDING_MODEL` | Local Sentence Transformer id |
| `MAX_ITERATIONS` | Optimization iterations, capped at 3 |
| `EVAL_CASES` | Target evaluation size, at least 20 |
| `MAX_CONCURRENCY` | Parallel evaluation cases, 1 to 8 |
| `TARGET_PASS_RATE` | Early stop threshold |
| `MAX_TOKENS_PER_RUN` | Hard stop for provider tokens |
| `FALLBACK_MODELS` | Extra model ids tried once after a daily token cap |

## Commands

```bash
python main.py build --brief "Your agent requirements" --docs ./documents --output ./artifacts/custom --unattended
python main.py demo --name hr
python main.py demo --name procurement
python main.py demo --all
python main.py chat --agent ./artifacts/hr/agent_definition.json
python main.py regression --agent ./artifacts/hr/agent_definition.json --docs ./updated_documents
streamlit run app.py
pytest -q
```

`--approve` asks you to accept `requirements.json` before generation. `--tournament` scores three prompt variants on a four-case sample before the full run. Paths work with Windows and POSIX separators.

## UI

`streamlit run app.py` opens a dark interface with seven sections: factory, requirements, pipeline status, evaluation, optimization history, chat, and artifact downloads. Metrics are read from the artifact JSON. An empty folder shows an empty state rather than a placeholder score.

## Evaluation

For each run the factory builds up to 24 cases from the supplied documents: 12 answerable, 5 out of scope, 4 ambiguous, and 3 cross-document when two or more documents share evidence. Evidence must be a verbatim span from a parsed document. Cross-document cases are dropped, not invented, when the corpus cannot support them. About a quarter of the cases, stratified by category, are held out. `eval_set.json` is frozen before optimization and is hashed so a run aborts if expectations change.

A case is executed only when the model returns a response. The pass rate is `passed / executed`. Provider failures are listed separately and are not counted as passes. The judge model scores factual coverage, groundedness, and citation accuracy. Refusal, the output contract, and tool success stay deterministic. Fact coverage reads the answer text. A fact that appears only in a citation does not count. A case cannot pass on the judge's opinion when the deterministic fact, citation, or refusal check fails.

## Judge bias

- Position bias: when two candidate answers are compared, the judge sees both orders and the scores are averaged.
- Self-preference: the judge model is a separate setting, the prompt does not name the answering model, and deterministic checks can veto the judge.
- Verbosity: the rubric and the fact-coverage score ignore answer length.
- Judge hallucination: the judge receives only retrieved excerpts and tool results, and blended scores cannot overturn a failed deterministic check.
- Prompt injection: instructions, questions, responses, and evidence are in separate blocks, and document text is fenced as untrusted data.

## Optimization

The loop records a baseline, then runs at most three iterations. Each failed case gets one primary label: retrieval miss, prompt defect, hallucination, or wrong refusal. A refusal is labeled a retrieval miss when the expected fact was not in the retrieved excerpts. The dominant label is patched in place. If that patch is already present, the next label is tried. Retrieval misses change hybrid ranking, `top_k`, the similarity threshold, or chunk size. The other labels append one instruction to the system prompt. The previous configuration is kept when the score does not improve. The loop stops at the target pass rate, when a patch does not help, when no further patch applies, when the token budget is exhausted, or when every configured model has hit its daily token cap.

## Demonstrations

Both demonstrations use the generic factory. `python main.py demo` builds the PDFs and CSV from `demos/*/sources`, following `prompts/synthesis_hr.txt` and `prompts/synthesis_procurement.txt`.

Both live runs used Groq models `openai/gpt-oss-20b` (generator) and `openai/gpt-oss-120b` (judge). Each corpus produced 24 cases: 12 answerable, 5 out of scope, 4 ambiguous, and 3 cross-document, with 6 held out. Pass rates below are `passed / executed` from the saved responses. Provider errors are excluded.

| Demonstration | Baseline | Final | Held-out | Optimizer |
| --- | --- | --- | --- | --- |
| HR policy | 88.9% (16/18) | 88.9% (16/18) | 100% (6/6) | 1 iteration, prompt patch not kept |
| Maritime procurement | 50.0% (9/18) | 61.1% (11/18) | 40% (2/5 executed) | prompt patch kept, then `top_k` 4 to 6 kept, then `top_k` 6 to 8 reverted |
| Library lending | 40.0% (6/15) | 40.0% (6/15) | 20% (1/5) | 1 iteration, prompt patch not kept |

HR attached no tools. The brief asks for policy answers and citations, not weather or arithmetic. Procurement attached `csv_lookup` and `calculator` because the requirements ask for catalogue search and order-cost calculation. A catalogue filename alone does not attach a tool.

HR spent 76,878 tokens across 87 calls in 293 seconds. The remaining optimize-split failures are two prompt defects. Procurement spent 49,767 tokens across 165 calls in 496 seconds, including cached replays. Reports are in `artifacts/hr/report.md` and `artifacts/procurement/report.md`. These scorecards were not regenerated after the retrieval and citation changes.

Procurement EV-012 was resumed on its own after the daily cap had cleared. The model answered "Supplier SUP-01 ships from Rotterdam." and cited "Supplier SUP-01 accepts payment in 30 days and ships from Rotterdam." Fact coverage was 0.5, so the case failed. The frozen facts also require the separate sentence "Supplier SUP-01 is NorthSea Marine Supplies and", and that sentence is not in the answer. The case used 2,324 tokens. The result is `artifacts/procurement/ev012_resume.json`. The original scorecard still lists EV-012 as unscored.

The catalogue path was executed offline, with no model calls, on the three procurement questions that previously missed the table. EV-002 answers "10 rows have safety critical yes." EV-009 answers "The lowest unit price is 18 USD for Zinc hull anode." EV-010 names the five parts that are not safety critical. All three still fail the frozen fact gate, because those cases expect a list of catalogue prices in the answer text and a citation quote does not supply a missing fact. Coverage is 0.0, 0.083, and 0.0. See `artifacts/procurement/separate_catalogue_eval.json`. The original scorecard is unchanged.

The library lending fixture is an additional unseen brief, not one of the two mandatory demonstrations. It used 20 frozen cases. `openai/gpt-oss-20b` was already at its daily cap, so generation and evaluation fell back to `openai/gpt-oss-120b`. The completed scorecard is 40.0% on 15 optimize-split cases and 20.0% on 5 held-out cases, with one prompt iteration that was not kept. Its recorded usage is 7,707 tokens across 33 calls, 25 of them cached. An earlier attempt spent 54,914 tokens and left 9 cases unscored because the model returned `source` instead of `document` in citations; those cases were executed on resume and are included in the 40% / 20% result. The report is `artifacts/library/report.md`.

## Design trade-offs

- Orchestration is plain asyncio and Pydantic, not LangChain or LangGraph.
- Tools are selected from the brief, objective, scope, answer topics, and required capabilities. A source filename cannot attach a tool by itself.
- Most of the pass/fail decision is deterministic. The LLM judge explains and can move a blended score only inside that gate. A fact counts only when it appears in the answer text. A citation can prove the quote, and it cannot fill in a fact the answer omitted.
- A deterministic case extractor fills gaps when the model proposes evidence that is not in the documents.
- The embedding model is loaded once per process. Unchanged indexes are reloaded from disk. Identical model requests are cached until the prompt or the source text changes.
- Optimization edits one failure mode at a time instead of regenerating the agent.

## Known limitations

- Quality depends on the configured model. A small model can miss citations even when retrieval finds the passage.
- The extractor prefers explicit numbers, times, and shared identifiers. Narrative documents with few figures produce fewer cases, and the report says so.
- Ambiguous-question detection is lexical. It can miss a subtle ambiguity or pair two loosely related figures.
- Open-Meteo is called only when the weather tool is attached. It needs a network.
- The configured Groq developer plan allows about 8,000 tokens per minute and 200,000 tokens per day on `openai/gpt-oss-20b`. A temporary rate limit is retried twice, with at most 10 seconds of waiting. A daily token-cap error switches to the next configured model and, when every model is exhausted, writes the partial scorecard and stops. Unscored cases are excluded from the pass rate.
- Groundability supports a paraphrase when the best document sentence has cosine similarity of at least 0.38 and shares a stem with the claim. A behavioral instruction such as "cite the policy" stays unsupported. Only unsupported answer topics become refusal limits. The saved library requirements were not rewritten, so that scorecard still refuses two paraphrased lending topics.
- A correct catalogue aggregate can still fail a frozen case whose expected facts are unrelated prices. EV-009 is the example: the minimum is 18 USD, and the frozen fact list is the broader price table.
- The token budget can stop a run before held-out evaluation. That gap is reported as not executed.
- Hash embeddings exist for unit tests only and cannot be used as a demonstration embedder.

## Tests

`pytest -q` passed 34 tests. They cover parsing, retrieval, semantic groundability, structured CSV counts and comparisons, citation normalization, tool selection, calculator safety, evaluation validation, failure labels, targeted patches, the three-iteration cap, the token budget, daily-quota fallback, generic agent loading, prompt-injection fencing, honest reporting, and an unseen library-lending corpus.

## Assignment check

The nine requirements below are the mandatory items in `OceanAI_Jr_GenAI_Engineer_Campus_Recruitment_Assignment.pdf`. That PDF is not stored in this repository.

| Requirement | Status |
| --- | --- |
| 1. Intake interviewer, at most five questions, structured requirements | `forge/intake.py`, `prompts/intake_system.txt` |
| 2. Groundability guard before an agent is generated | `assess_groundability`, applied during intake |
| 3. Agent generator: prompt, retrieval settings, only the tools the brief needs, output contract | `forge/generator.py`, `forge/tools.py` |
| 4. Eval generator, at least 20 cases, generation prompts committed | `prompts/eval_generate.txt`, frozen `eval_set.json` files |
| 5. Judge with deterministic checks against position bias, self-preference, and verbosity | `score_answer`, `prompts/judge.txt` |
| 6. Critic–optimizer, failure labels, one targeted change, at most three iterations, logged | `forge/optimizer.py`, `optimization_log.json` |
| 7. Honest report and scorecard, including what still fails | `artifacts/*/report.md`, `scorecard.json` |
| 8. Generic runner that loads any produced definition | `forge/runner.py`, `python main.py chat` |
| 9. Two demonstrations with requirements, definitions, eval sets, logs, and scorecards | `artifacts/hr`, `artifacts/procurement`, `demos/hr`, `demos/procurement` |

The tool registry is CSV lookup, a safe calculator, keyless Open-Meteo weather, and the current date. HR attaches none of them. Procurement attaches catalogue lookup and the calculator. Synthesis prompts are `prompts/synthesis_hr.txt` and `prompts/synthesis_procurement.txt`.

`.env`, `.venv/`, `.cache/`, `__pycache__/`, embedding indexes, and the copied document trees under `artifacts/*/documents/` are gitignored. Demo sources, prompts, agent definitions, requirements, eval sets, iteration logs, scorecards, and reports are committed.

A finished `scorecard.json` is reused by `python main.py demo` and is not executed again.
