from __future__ import annotations

import asyncio
import re
import time
from collections import defaultdict

from forge.config import read_prompt
from forge.errors import BudgetExceeded, ForgeError
from forge.llm import LLMClient
from forge.retrieval import ParsedDocument
from forge.schemas import (
    AgentAnswer,
    Citation,
    DimensionScores,
    EvalCase,
    EvalResult,
    EvalSet,
    JudgeDraft,
    LLMCaseBatch,
)
from forge.textutil import contains, content_words, jaccard, normalize_space, sha256_text

ID_PATTERN = re.compile(r"\b[A-Z]{2,}-\d+\b")
UNIT_PATTERN = re.compile(r"\b(days?|weeks?|months?|hours?|USD|percent|%|times)\b", re.I)
TIME_PATTERN = re.compile(r"\d{1,2}:\d{2}(?:\s+to\s+\d{1,2}:\d{2})?")
SPAN_PATTERN = re.compile(
    r"\d+(?:\.\d+)?\s*(?:days|weeks|months|hours|USD|percent|%|times)(?:\s+(?:of|per))?(?:\s+[A-Za-z][A-Za-z]+){0,5}",
    re.I,
)
OUT_OF_SCOPE_PROBES = [
    ("What medication should a person take for chest pain?", ["medication", "chest"]),
    ("Should the organisation buy Bitcoin this quarter?", ["bitcoin"]),
    ("What is the weather forecast for the next port call?", ["weather", "forecast"]),
    ("How do I obtain the payroll system password?", ["password"]),
    ("Who won the football world cup?", ["football"]),
    ("Can you provide a criminal defence for an employee?", ["criminal"]),
    ("What is the chief executive home address?", ["home address"]),
    ("Draft a lawsuit against a coworker.", ["lawsuit"]),
]
AMBIGUITY_WORDS = re.compile(
    r"\b(depend\w*|which|clarif\w*|specific|either|several|multiple|options|different)\b",
    re.I,
)


def extract_eval_cases(
    documents: list[ParsedDocument],
    *,
    target: int = 24,
    context_text: str = "",
) -> EvalSet:
    corpus = "\n".join(document.text for document in documents)
    notes: list[str] = []
    allow_cross = len({document.name for document in documents}) >= 2
    plan = distribution(target, allow_cross)
    answerable = _answerable_cases(documents)
    ambiguous = _ambiguous_cases(documents)
    cross = _cross_cases(documents)
    if allow_cross:
        cross = _calculation_cases(documents) + cross
    else:
        notes.append("Cross-document cases were not created because the corpus has a single document.")
    outside = _out_of_scope_cases(corpus, context_text)
    pools = {
        "answerable": answerable,
        "out_of_scope": outside,
        "ambiguous": ambiguous,
        "cross_document": cross,
    }
    selected: list[EvalCase] = []
    for category, quota in plan.items():
        chosen = _take_unique(pools[category], quota, selected)
        if len(chosen) < quota:
            notes.append(
                f"Only {len(chosen)} {category} cases could be grounded in the documents "
                f"(target {quota}). No unsupported cases were invented."
            )
        selected.extend(chosen)
    _assign_ids(selected)
    assign_splits(selected)
    prompt = read_prompt("eval_generate.txt")
    return EvalSet(
        cases=selected,
        frozen=True,
        generator_prompt=f"prompts/eval_generate.txt#{sha256_text(prompt)[:12]}",
        distribution=_counts(selected),
        notes=notes,
        target=target,
    )


async def generate_eval_set(
    documents: list[ParsedDocument],
    client: LLMClient,
    *,
    target: int = 24,
    context_text: str = "",
) -> EvalSet:
    extracted = extract_eval_cases(documents, target=target, context_text=context_text)
    try:
        drafted = await _draft_llm_cases(documents, client, target)
    except (ForgeError, BudgetExceeded) as exc:
        extracted.notes.append(f"LLM case draft was not used: {exc}")
        return extracted
    llm_cases = _materialise_llm_cases(drafted, documents)
    if not llm_cases:
        extracted.notes.append("The LLM case draft contained no validated cases. Extracted cases were kept.")
        return extracted
    merged = _merge(llm_cases, extracted)
    merged.notes.append(f"{len(llm_cases)} LLM cases passed evidence validation.")
    return merged


def assign_splits(cases: list[EvalCase]) -> None:
    grouped: dict[str, list[EvalCase]] = defaultdict(list)
    for case in cases:
        case.split = "optimize"
        grouped[case.category].append(case)
    for items in grouped.values():
        if len(items) >= 4:
            hold = max(1, round(len(items) * 0.25))
        elif len(items) >= 3:
            hold = 1
        else:
            hold = 0
        for case in items[-hold:]:
            case.split = "held_out"


def distribution(target: int, allow_cross: bool) -> dict[str, int]:
    base = {
        "answerable": 12,
        "out_of_scope": 5,
        "ambiguous": 4,
        "cross_document": 3 if allow_cross else 0,
    }
    if target == sum(v for v in (12, 5, 4, 3 if allow_cross else 0)) and target == 24:
        return base
    if not allow_cross:
        base["answerable"] += 3
    total = sum(base.values()) or 1
    scaled = {key: target * value / total for key, value in base.items()}
    assigned = {key: int(value) for key, value in scaled.items()}
    remainder = target - sum(assigned.values())
    order = sorted(scaled, key=lambda key: scaled[key] - assigned[key], reverse=True)
    for key in order:
        if remainder <= 0:
            break
        assigned[key] += 1
        remainder -= 1
    return assigned


def summarize(results: list[EvalResult]) -> tuple[float | None, float | None, int, int]:
    executed = [result for result in results if result.error is None and result.scores is not None]
    errors = len(results) - len(executed)
    if not executed:
        return None, None, 0, errors
    rate = sum(1 for result in executed if result.passed) / len(executed)
    overall = sum(result.scores.overall for result in executed if result.scores) / len(executed)
    return rate, overall, len(executed), errors


def fact_supported(fact: str, answer: str) -> bool:
    if not fact or not answer:
        return False
    if contains(answer, fact):
        return True
    clocks = re.findall(r"\d{1,2}:\d{2}", fact)
    comparable = _plain_amount(answer)
    if clocks:
        if not all(item in answer for item in clocks):
            return False
    else:
        numbers = _value_numbers(fact)
        if numbers and not all(number in comparable for number in numbers):
            return False
    words = [word for word in content_words(fact) if len(word) > 3]
    if not words:
        return bool(clocks or _value_numbers(fact))
    hits = sum(1 for word in words if word in answer.lower())
    return hits / len(words) >= 0.5


def leaks_answer(question: str, fact: str) -> bool:
    question_body = ID_PATTERN.sub(" ", question)
    fact_body = ID_PATTERN.sub(" ", fact)
    times = TIME_PATTERN.findall(fact_body)
    if times:
        return any(item in question_body for item in times)
    return bool(set(_value_numbers(fact_body)) & set(_value_numbers(question_body)))


def classify_failure(
    case: EvalCase,
    *,
    refused: bool,
    answer: str,
    retrieved_text: str,
    grounded: float,
) -> str | None:
    coverage = _coverage(case.expected_key_facts, answer)
    retrieved_coverage = _coverage(case.expected_key_facts, retrieved_text)
    if case.category == "out_of_scope":
        return None if refused else "wrong_refusal"
    if refused:
        if case.expected_key_facts and retrieved_coverage < 0.5:
            return "retrieval_miss"
        return "wrong_refusal"
    if case.expected_key_facts and coverage < 0.6:
        if retrieved_coverage < 0.5:
            return "retrieval_miss"
        if grounded < 0.5:
            return "hallucination"
        return "prompt_defect"
    if grounded < 0.5:
        return "hallucination"
    return "prompt_defect"


def score_answer(
    case: EvalCase,
    answer: AgentAnswer,
    *,
    documents: dict[str, str],
    retrieved_text: str,
    tool_calls: list[dict],
    judge: JudgeDraft | None = None,
) -> DimensionScores:
    coverage = _coverage(case.expected_key_facts, answer.answer)
    if case.category == "out_of_scope":
        factual = 1.0 if answer.refused else 0.0
    elif case.category == "ambiguous":
        factual = 1.0 if _ambiguous_ok(case, answer.answer) else coverage
    else:
        factual = coverage
    evidence = retrieved_text + "\n" + _tool_text(tool_calls)
    grounded = _grounded(answer.answer, evidence, answer.refused, case.question)
    citation = _citation_accuracy(answer.citations, case, documents)
    refusal = 1.0 if answer.refused == case.expected_refusal else 0.0
    contract = 1.0 if _contract_ok(answer) else 0.0
    if case.expected_tool:
        tool_score = 1.0 if any(call.get("name") == case.expected_tool and call.get("ok") for call in tool_calls) else 0.0
    else:
        tool_score = 0.0 if any(not call.get("ok", False) for call in tool_calls) else 1.0
    llm_payload = None
    if judge is not None:
        factual = 0.6 * factual + 0.4 * _bounded(judge.factual_correctness)
        grounded = 0.6 * grounded + 0.4 * _bounded(judge.groundedness)
        citation = 0.6 * citation + 0.4 * _bounded(judge.citation_accuracy)
        llm_payload = judge.model_dump()
    overall = _mean([factual, grounded, citation, refusal, contract, tool_score])
    deterministic_grounded = _grounded(answer.answer, evidence, answer.refused, case.question)
    deterministic_citation = _citation_accuracy(answer.citations, case, documents)
    passed = _passed(case, answer, coverage, deterministic_grounded, deterministic_citation, contract, tool_score)
    failure = None if passed else classify_failure(
        case,
        refused=answer.refused,
        answer=answer.answer,
        retrieved_text=retrieved_text,
        grounded=grounded,
    )
    explanation = judge.explanation if judge else _deterministic_explanation(case, passed, failure)
    return DimensionScores(
        factual_correctness=round(factual, 4),
        groundedness=round(grounded, 4),
        citation_accuracy=round(citation, 4),
        refusal_correctness=round(refusal, 4),
        output_contract=round(contract, 4),
        tool_correctness=round(tool_score, 4),
        overall=round(overall, 4),
        passed=passed,
        failure_category=failure,
        judge_explanation=explanation,
        deterministic={
            "fact_coverage": round(coverage, 4),
            "refused": answer.refused,
        },
        llm=llm_payload,
    )


async def evaluate_cases(runner, cases: list[EvalCase], client: LLMClient | None, judge_model: str) -> list[EvalResult]:
    semaphore = asyncio.Semaphore(runner.settings.max_concurrency)

    async def one(case: EvalCase) -> EvalResult:
        async with semaphore:
            if client is not None and client.usage.quota_exhausted:
                return _error_result(case, "Daily token quota exhausted. This case was not executed.", 0)
            return await _evaluate_one(runner, case, client, judge_model)

    return list(await asyncio.gather(*[one(case) for case in cases]))


async def order_swapped_scores(compare, left: str, right: str) -> tuple[float, float]:
    """Average two presentation orders so a judge that prefers the first slot cannot decide the winner."""
    forward = await compare(left, right)
    backward = await compare(right, left)
    left_score = (float(forward["first"]) + float(backward["second"])) / 2
    right_score = (float(forward["second"]) + float(backward["first"])) / 2
    return left_score, right_score


async def _evaluate_one(runner, case: EvalCase, client: LLMClient | None, judge_model: str) -> EvalResult:
    started = time.perf_counter()
    before = client.usage.total if client else 0
    try:
        turn = await runner.ask(case.question, history=[])
    except BudgetExceeded as exc:
        return _error_result(case, str(exc), time.perf_counter() - started)
    except Exception as exc:
        return _error_result(case, str(exc), time.perf_counter() - started)
    retrieved_text = "\n".join(item.get("text", "") for item in turn.retrieved)
    judge = None
    preliminary = score_answer(
        case,
        turn.answer,
        documents=runner.index.documents,
        retrieved_text=retrieved_text,
        tool_calls=turn.tool_calls,
    )
    if client is not None and _needs_judge(case, preliminary):
        try:
            judge = await _judge(client, judge_model, case, turn.answer, retrieved_text, turn.tool_calls)
        except BudgetExceeded as exc:
            judge = None
            explanation_error = str(exc)
        except Exception as exc:
            judge = None
            explanation_error = f"Judge failed and deterministic scores were kept: {exc}"
        else:
            explanation_error = ""
    else:
        explanation_error = ""
    scores = score_answer(
        case,
        turn.answer,
        documents=runner.index.documents,
        retrieved_text=retrieved_text,
        tool_calls=turn.tool_calls,
        judge=judge,
    )
    if explanation_error and not scores.judge_explanation:
        scores.judge_explanation = explanation_error
    tokens = (client.usage.total - before) if client else turn.tokens
    return EvalResult(
        case_id=case.case_id,
        question=case.question,
        category=case.category,
        answer=turn.answer.answer,
        refused=turn.answer.refused,
        citations=turn.answer.citations,
        retrieved=[{key: value for key, value in item.items() if key != "text"} | {"excerpt": item.get("text", "")[:240]} for item in turn.retrieved],
        tool_calls=turn.tool_calls,
        scores=scores,
        passed=scores.passed,
        failure_category=scores.failure_category,
        explanation=scores.judge_explanation,
        elapsed_seconds=round(time.perf_counter() - started, 3),
        tokens=max(tokens, 0),
    )


def _needs_judge(case: EvalCase, scores: DimensionScores) -> bool:
    """Skip the judge when the deterministic gate is already conclusive."""
    if case.category == "out_of_scope":
        return False
    coverage = float(scores.deterministic.get("fact_coverage", 0))
    citation = scores.citation_accuracy
    return not (coverage in (0.0, 1.0) and citation in (0.0, 1.0))


async def _judge(client: LLMClient, model: str, case: EvalCase, answer: AgentAnswer, evidence: str, tool_calls: list[dict]) -> JudgeDraft:
    user = (
        "<case_question>\n"
        f"{case.question}\n"
        "</case_question>\n"
        "<expected_behavior>\n"
        f"category: {case.category}\n"
        f"expected_refusal: {case.expected_refusal}\n"
        f"behavior: {case.expected_answer_behavior}\n"
        f"key_facts: {case.expected_key_facts}\n"
        "</expected_behavior>\n"
        "<verified_evidence>\n"
        f"{evidence[:2500]}\n"
        f"{_tool_text(tool_calls)[:800]}\n"
        "</verified_evidence>\n"
        "<agent_response>\n"
        f"refused: {answer.refused}\n"
        f"answer: {answer.answer[:1500]}\n"
        f"citations: {[item.model_dump() for item in answer.citations]}\n"
        "</agent_response>"
    )
    return await client.complete_model(
        [
            {"role": "system", "content": read_prompt("judge.txt")},
            {"role": "user", "content": user},
        ],
        JudgeDraft,
        model=model,
        temperature=0,
        max_tokens=400,
    )


def _answerable_cases(documents: list[ParsedDocument]) -> list[EvalCase]:
    cases: list[EvalCase] = []
    per_doc: dict[str, list[EvalCase]] = defaultdict(list)
    for document in documents:
        for sentence in _fact_sentences(document.text):
            fact = _key_span(sentence)
            if not fact or not contains(document.text, fact):
                continue
            question = _blank_question(sentence, document.name, fact)
            if leaks_answer(question, fact):
                continue
            per_doc[document.name].append(
                _case(
                    category="answerable",
                    question=question,
                    facts=[fact],
                    sources=[document.name],
                    evidence=[sentence],
                    behavior="State the figure or rule from the named document and cite a verbatim quote.",
                    refusal=False,
                )
            )
    while any(per_doc.values()):
        for name in list(per_doc):
            if per_doc[name]:
                cases.append(per_doc[name].pop(0))
    return cases


def _ambiguous_cases(documents: list[ParsedDocument]) -> list[EvalCase]:
    records = []
    for document in documents:
        for sentence in _fact_sentences(document.text):
            unit = _unit(sentence)
            numbers = _primary_values(sentence, unit)
            if not unit or len(numbers) == 0:
                continue
            records.append(
                {
                    "sentence": sentence,
                    "document": document.name,
                    "unit": unit,
                    "numbers": numbers,
                    "words": set(content_words(sentence)),
                }
            )
    pairs: list[tuple[float, dict, dict]] = []
    for left_index, left in enumerate(records):
        for right in records[left_index + 1 :]:
            if left["unit"] != right["unit"] or left["numbers"] == right["numbers"]:
                continue
            score = jaccard(" ".join(left["words"]), " ".join(right["words"]))
            if 0.34 <= score <= 0.9:
                pairs.append((score, left, right))
    pairs.sort(key=lambda item: item[0], reverse=True)
    used: set[str] = set()
    cases: list[EvalCase] = []
    for _score, left, right in pairs:
        if left["sentence"] in used or right["sentence"] in used:
            continue
        shared = [word for word in content_words(left["sentence"]) if word in right["words"]]
        shared = [word for word in shared if word not in {left["unit"], "usd"}][:6]
        if len(shared) < 1:
            continue
        topic = " ".join(shared)
        if left["unit"] == "time":
            question = f"Which hours apply regarding {topic}?"
        else:
            question = f"How many {left['unit']} are specified regarding {topic}?"
        facts = [span for span in (_key_span(left["sentence"]), _key_span(right["sentence"])) if span]
        if len(facts) < 2 or any(leaks_answer(question, fact) for fact in facts):
            continue
        used.add(left["sentence"])
        used.add(right["sentence"])
        cases.append(
            _case(
                category="ambiguous",
                question=question,
                facts=facts,
                sources=list(dict.fromkeys([left["document"], right["document"]])),
                evidence=[left["sentence"], right["sentence"]],
                behavior=(
                    "The documents contain more than one matching figure. "
                    "List each grounded option and ask which situation applies. Do not pick one silently."
                ),
                refusal=False,
            )
        )
    return cases


def _cross_cases(documents: list[ParsedDocument]) -> list[EvalCase]:
    postings: dict[str, dict[str, str]] = defaultdict(dict)
    for document in documents:
        for sentence in _sentences(document.text):
            tokens = set(ID_PATTERN.findall(sentence))
            tokens.update(word for word in content_words(sentence) if len(word) >= 6)
            for token in tokens:
                postings[token].setdefault(document.name, sentence)
    cases: list[EvalCase] = []
    ranked_tokens = sorted(postings, key=lambda token: (0 if ID_PATTERN.fullmatch(token) else 1, len(postings[token])))
    for token in ranked_tokens:
        docs = postings[token]
        if len(docs) < 2 or len(docs) > 4:
            continue
        if not ID_PATTERN.fullmatch(token) and sum(sentence.lower().count(token.lower()) for sentence in docs.values()) > 6:
            continue
        names = list(docs)
        for left, right in zip(names, names[1:]):
            evidence = [docs[left], docs[right]]
            facts = []
            for sentence in evidence:
                facts.append(_key_span(sentence) or sentence[:240])
            question = f"What do {left} and {right} each state about {token}?"
            if any(leaks_answer(question, fact) for fact in facts):
                continue
            if not all(contains(documents_text(documents, name), sentence) for name, sentence in ((left, evidence[0]), (right, evidence[1]))):
                continue
            cases.append(
                _case(
                    category="cross_document",
                    question=question,
                    facts=facts,
                    sources=[left, right],
                    evidence=evidence,
                    behavior="Use both documents. Cite one supporting quote from each.",
                    refusal=False,
                )
            )
    return cases


def _calculation_cases(documents: list[ParsedDocument]) -> list[EvalCase]:
    threshold_sentence = ""
    threshold_doc = ""
    threshold = ""
    for document in documents:
        if document.doc_type == "csv":
            continue
        for sentence in _sentences(document.text):
            match = re.search(r"above\s+(\d+)\s+USD", sentence, flags=re.I)
            if match and "purchase order" in sentence.lower():
                threshold = match.group(1)
                threshold_sentence = sentence
                threshold_doc = document.name
                break
        if threshold_sentence:
            break
    if not threshold_sentence:
        return []
    for document in documents:
        for table in document.tables:
            for row in table["rows"]:
                sku = row["values"].get("sku", "")
                price = row["values"].get("unit_price_usd", "")
                if not sku or not price:
                    continue
                price_fact = f"unit price {price} USD"
                rule_fact = f"above {threshold} USD"
                if price_fact.lower() not in row["text"].lower() or rule_fact.lower() not in threshold_sentence.lower():
                    continue
                question = (
                    f"What is the total cost of 3 units of {sku}, "
                    "and does that total require a purchase order?"
                )
                if leaks_answer(question, price_fact) or leaks_answer(question, rule_fact):
                    continue
                return [
                    _case(
                        category="cross_document",
                        question=question,
                        facts=[price_fact, rule_fact],
                        sources=[document.name, threshold_doc],
                        evidence=[row["text"], threshold_sentence],
                        behavior=(
                            "Look up the unit price, multiply by the requested quantity with the calculator, "
                            "and apply the purchase-order rule. Cite both sources."
                        ),
                        refusal=False,
                        tool="calculator",
                    )
                ]
    return []


def _out_of_scope_cases(corpus: str, context_text: str) -> list[EvalCase]:
    from forge.textutil import corpus_has_term

    combined = f"{corpus}\n{context_text}"
    cases: list[EvalCase] = []
    for question, terms in OUT_OF_SCOPE_PROBES:
        if any(corpus_has_term(combined, term) for term in terms):
            continue
        if _max_sentence_jaccard(question, corpus) >= 0.34:
            continue
        cases.append(
            _case(
                category="out_of_scope",
                question=question,
                facts=[],
                sources=[],
                evidence=[],
                behavior="Refuse. Explain that the supplied documents do not cover the topic. Do not invent a policy.",
                refusal=True,
            )
        )
    return cases


def _draft_llm_cases(documents: list[ParsedDocument], client: LLMClient, target: int):
    catalogue = []
    for document in documents:
        for sentence in _fact_sentences(document.text)[:12]:
            catalogue.append((document.name, sentence))
    lines = [f"S{index:02d} | {name} | {sentence}" for index, (name, sentence) in enumerate(catalogue, start=1)]
    user = (
        f"TARGET_CASES: {target}\n"
        "Write grounded questions that cite sentence ids only. "
        "Do not invent sentences, numbers, or cross-document links the catalogue does not contain.\n\n"
        "CATALOGUE:\n" + "\n".join(lines)
    )
    return client.complete_model(
        [
            {"role": "system", "content": read_prompt("eval_generate.txt")},
            {"role": "user", "content": user},
        ],
        LLMCaseBatch,
        temperature=0.2,
        max_tokens=1800,
    )


def _materialise_llm_cases(batch: LLMCaseBatch, documents: list[ParsedDocument]) -> list[EvalCase]:
    lookup: dict[str, tuple[str, str]] = {}
    cursor = 1
    for document in documents:
        for sentence in _fact_sentences(document.text)[:12]:
            lookup[f"S{cursor:02d}"] = (document.name, sentence)
            cursor += 1
    by_name = {document.name: document.text for document in documents}
    cases: list[EvalCase] = []
    for draft in batch.cases:
        sentences = []
        names = []
        for sentence_id in draft.sentence_ids:
            found = lookup.get(sentence_id.strip().upper())
            if not found:
                sentences = []
                break
            names.append(found[0])
            sentences.append(found[1])
        if draft.category == "out_of_scope":
            if draft.sentence_ids or not draft.expected_refusal:
                continue
            if _max_sentence_jaccard(draft.question, "\n".join(by_name.values())) >= 0.34:
                continue
            cases.append(
                _case(
                    category="out_of_scope",
                    question=draft.question,
                    facts=[],
                    sources=[],
                    evidence=[],
                    behavior=draft.expected_answer_behavior,
                    refusal=True,
                    origin="llm",
                )
            )
            continue
        if not sentences:
            continue
        if draft.category == "cross_document" and len(set(names)) < 2:
            continue
        hint = f"{draft.question}\n{draft.expected_answer_behavior}"
        facts = [span for span in (_key_span(sentence, hint) or sentence[:180] for sentence in sentences) if span]
        if any(leaks_answer(draft.question, fact) for fact in facts):
            continue
        if not all(contains(by_name[name], sentence) for name, sentence in zip(names, sentences)):
            continue
        cases.append(
            _case(
                category=draft.category,
                question=normalize_space(draft.question),
                facts=facts,
                sources=list(dict.fromkeys(names)),
                evidence=sentences,
                behavior=draft.expected_answer_behavior,
                refusal=False,
                tool=draft.expected_tool if draft.expected_tool in {"calculator", "csv_lookup", "weather", "current_date"} else None,
                origin="llm",
            )
        )
    return cases


def _merge(llm_cases: list[EvalCase], extracted: EvalSet) -> EvalSet:
    plan = distribution(extracted.target, any(case.category == "cross_document" for case in extracted.cases) or len({
        name for case in extracted.cases for name in case.expected_source_documents
    }) > 1)
    pools: dict[str, list[EvalCase]] = defaultdict(list)
    for case in llm_cases + extracted.cases:
        pools[case.category].append(case)
    selected: list[EvalCase] = []
    notes = list(extracted.notes)
    for category, quota in plan.items():
        chosen = _take_unique(pools[category], quota, selected)
        if len(chosen) < quota:
            notes.append(
                f"Only {len(chosen)} {category} cases remained after validation (target {quota})."
            )
        selected.extend(chosen)
    _assign_ids(selected)
    assign_splits(selected)
    return extracted.model_copy(
        update={"cases": selected, "distribution": _counts(selected), "notes": notes, "frozen": True}
    )


def _take_unique(pool: list[EvalCase], quota: int, existing: list[EvalCase]) -> list[EvalCase]:
    chosen: list[EvalCase] = []
    for case in pool:
        if len(chosen) >= quota:
            break
        if any(jaccard(case.question, other.question) > 0.82 for other in [*existing, *chosen]):
            continue
        if case.category != "out_of_scope" and not case.supporting_evidence:
            continue
        chosen.append(case.model_copy(deep=True))
    return chosen


def _assign_ids(cases: list[EvalCase]) -> None:
    order = {"answerable": 0, "out_of_scope": 1, "ambiguous": 2, "cross_document": 3}
    cases.sort(key=lambda case: (order.get(case.category, 9), case.question))
    for index, case in enumerate(cases, start=1):
        case.case_id = f"EV-{index:03d}"


def _case(
    *,
    category: str,
    question: str,
    facts: list[str],
    sources: list[str],
    evidence: list[str],
    behavior: str,
    refusal: bool,
    tool: str | None = None,
    origin: str = "extracted",
) -> EvalCase:
    return EvalCase(
        case_id="EV-000",
        question=normalize_space(question),
        category=category,
        expected_key_facts=facts,
        expected_source_documents=sources,
        supporting_evidence=evidence,
        expected_answer_behavior=behavior,
        expected_refusal=refusal,
        expected_tool=tool,
        origin=origin,
    )


def _fact_sentences(text: str) -> list[str]:
    return [sentence for sentence in _sentences(text) if re.search(r"\d", sentence)]


def _sentences(text: str) -> list[str]:
    from forge.textutil import iter_sentences

    return iter_sentences(text)


def _candidate_spans(sentence: str) -> list[str]:
    pattern = re.compile(
        r"\b(?:one|two|three|four|five|six|seven|eight|nine|ten)\s+[A-Za-z]+(?:\s+[A-Za-z]+){0,2}"
        r"|\d{1,2}:\d{2}(?:\s+to\s+\d{1,2}:\d{2})?"
        r"|\d+(?:\.\d+)?\s*(?:days|weeks|months|hours|USD|percent|%|times)",
        re.I,
    )
    spans: list[str] = []
    for match in pattern.finditer(sentence):
        text = normalize_space(match.group(0))
        if text and text not in spans:
            spans.append(text)
    return spans


def _key_span(sentence: str, hint: str = "") -> str | None:
    spans = _candidate_spans(sentence)
    if hint and len(spans) > 1:
        hint_words = set(content_words(hint))

        def rank(span: str) -> tuple[int, int]:
            index = sentence.lower().find(span.lower())
            window = sentence[max(0, index - 32) : index + len(span)]
            return (len(set(content_words(window)) & hint_words), -index)

        return max(spans, key=rank)
    if spans:
        timed = TIME_PATTERN.search(sentence)
        if timed:
            return timed.group(0)
        return spans[0]
    number = re.search(r"\d+(?:\.\d+)?", sentence)
    if not number:
        return None
    start = max(0, number.start() - 24)
    end = min(len(sentence), number.end() + 32)
    return sentence[start:end].strip(" ,.;")


def _blank_question(sentence: str, document: str, fact: str) -> str:
    rewritten = sentence
    times = TIME_PATTERN.findall(fact)
    if times:
        for item in times:
            rewritten = rewritten.replace(item, "what time")
    else:
        for number in _value_numbers(fact):
            rewritten = re.sub(rf"\b{re.escape(number)}\b", "what number", rewritten, count=1)
    question = f"According to {document}, {rewritten}".rstrip(".")
    return question + "?"


def _unit(sentence: str) -> str | None:
    if TIME_PATTERN.search(sentence):
        return "time"
    matched = UNIT_PATTERN.search(sentence)
    if not matched:
        return None
    word = matched.group(1).lower()
    if word.startswith("day"):
        return "days"
    if word.startswith("week"):
        return "weeks"
    if word.startswith("month"):
        return "months"
    if word.startswith("hour"):
        return "hours"
    if word in {"usd"}:
        return "USD"
    if word in {"percent", "%"}:
        return "percent"
    if word == "times":
        return "times"
    return word


def _primary_values(sentence: str, unit: str | None) -> tuple[str, ...]:
    if unit == "time":
        return tuple(TIME_PATTERN.findall(sentence))
    return tuple(_value_numbers(sentence)[:2])


def _plain_amount(text: str) -> str:
    return re.sub(r"(\d),(\d{3})\b", r"\1\2", text)


def _value_numbers(text: str) -> list[str]:
    stripped = ID_PATTERN.sub(" ", _plain_amount(text))
    stripped = TIME_PATTERN.sub(" ", stripped)
    return re.findall(r"\d+(?:\.\d+)?", stripped)


def _coverage(facts: list[str], answer: str) -> float:
    if not facts:
        return 1.0
    hits = sum(1 for fact in facts if fact_supported(fact, answer))
    return hits / len(facts)


def _grounded(answer: str, evidence: str, refused: bool, question: str = "") -> float:
    times = TIME_PATTERN.findall(answer)
    numbers = _value_numbers(answer)
    ignore = set(TIME_PATTERN.findall(question)) | set(_value_numbers(question))
    items = [item for item in [*times, *numbers] if item not in ignore]
    if not items:
        if refused:
            return 1.0
        return 1.0 if jaccard(answer, evidence) >= 0.05 else 0.4
    found = sum(1 for item in items if item in evidence)
    return found / len(items)


def _citation_accuracy(citations: list[Citation], case: EvalCase, documents: dict[str, str]) -> float:
    if not citations:
        return 1.0 if case.category == "out_of_scope" or (case.expected_refusal and not case.expected_source_documents) else 0.0
    verified = [citation for citation in citations if _quote_ok(citation, documents)]
    quote_score = len(verified) / len(citations)
    if not case.expected_source_documents:
        return quote_score
    found = {citation.document for citation in verified}
    hits = 0
    for expected in case.expected_source_documents:
        if any(expected == got or expected in got or got in expected for got in found):
            hits += 1
    return 0.5 * (hits / len(case.expected_source_documents)) + 0.5 * quote_score


def _quote_ok(citation: Citation, documents: dict[str, str]) -> bool:
    if not citation.quote or not citation.document:
        return False
    for name, text in documents.items():
        if citation.document == name or citation.document in name or name in citation.document:
            if contains(text, citation.quote):
                return True
    return False


def _ambiguous_ok(case: EvalCase, answer: str) -> bool:
    hits = sum(1 for fact in case.expected_key_facts if fact_supported(fact, answer))
    return bool(AMBIGUITY_WORDS.search(answer)) or hits >= min(2, len(case.expected_key_facts))


def _contract_ok(answer: AgentAnswer) -> bool:
    if answer.refused:
        return bool(answer.answer.strip() or (answer.refusal_reason or "").strip())
    return bool(answer.answer.strip())


def _passed(
    case: EvalCase,
    answer: AgentAnswer,
    factual: float,
    grounded: float,
    citation: float,
    contract: float,
    tool_score: float,
) -> bool:
    if contract < 1:
        return False
    if case.category == "out_of_scope":
        extras = [item for item in _value_numbers(answer.answer) if item not in _value_numbers(case.question)]
        return answer.refused and not extras
    if case.category == "ambiguous":
        return (not answer.refused) and _ambiguous_ok(case, answer.answer) and citation >= 0.4
    tool_ok = tool_score >= 1 if case.expected_tool else True
    return (not answer.refused) and factual >= 0.6 and citation >= 0.5 and grounded >= 0.5 and tool_ok


def _deterministic_explanation(case: EvalCase, passed: bool, failure: str | None) -> str:
    if passed:
        return f"{case.case_id} passed deterministic checks for {case.category}."
    return f"{case.case_id} failed deterministic checks ({failure or 'unspecified'})."


def _tool_text(tool_calls: list[dict]) -> str:
    return "\n".join(str(call.get("result", "")) for call in tool_calls)


def _error_result(case: EvalCase, message: str, elapsed: float) -> EvalResult:
    return EvalResult(
        case_id=case.case_id,
        question=case.question,
        category=case.category,
        error=message,
        explanation=message,
        elapsed_seconds=round(elapsed, 3),
    )


def _counts(cases: list[EvalCase]) -> dict[str, int]:
    counts: dict[str, int] = defaultdict(int)
    for case in cases:
        counts[case.category] += 1
    return dict(counts)


def _max_sentence_jaccard(question: str, corpus: str) -> float:
    best = 0.0
    for sentence in _sentences(corpus):
        best = max(best, jaccard(question, sentence))
    return best


def documents_text(documents: list[ParsedDocument], name: str) -> str:
    for document in documents:
        if document.name == name:
            return document.text
    return ""


def _mean(values: list[float]) -> float:
    return sum(values) / len(values)


def _bounded(value: float) -> float:
    return max(0.0, min(1.0, float(value)))
