from __future__ import annotations

from collections.abc import Callable

from forge.config import read_prompt
from forge.llm import LLMClient
from forge.retrieval import ParsedDocument
from forge.schemas import DocumentInventoryItem, GroundingItem, InterviewDraft, Requirements
from forge.textutil import content_words, contains

AskFn = Callable[[list[str]], list[str]]


def inventory_from(documents: list[ParsedDocument]) -> list[DocumentInventoryItem]:
    items: list[DocumentInventoryItem] = []
    for document in documents:
        items.append(
            DocumentInventoryItem(
                name=document.name,
                doc_type=document.doc_type,
                pages=document.page_count,
                rows=document.row_count,
                characters=len(document.text),
                summary=document.summary,
            )
        )
    return items


async def interview(
    brief: str,
    documents: list[ParsedDocument],
    client: LLMClient,
    *,
    unattended: bool,
    answers: list[str] | None = None,
    ask_fn: AskFn | None = None,
) -> Requirements:
    inventory = inventory_from(documents)
    draft = await _draft(brief, inventory, client, unattended=unattended, answers=answers)
    questions = [question.strip() for question in draft.clarifying_questions if question.strip()][:5]
    assumptions = [item.strip() for item in draft.assumptions if item.strip()]
    if unattended:
        for question in questions:
            assumptions.append(f"Unattended mode assumed an answer was unnecessary for: {question}")
        questions = []
    elif questions and not answers and ask_fn is not None:
        replies = ask_fn(questions)
        paired = [f"{question} Answer: {reply}" for question, reply in zip(questions, replies)]
        draft = await _draft(brief, inventory, client, unattended=True, answers=paired)
        assumptions.extend(item.strip() for item in draft.assumptions if item.strip())
        assumptions.extend(paired)
        questions = []
    elif answers:
        assumptions.extend(answers)
        questions = []
    return Requirements(
        agent_objective=draft.agent_objective.strip(),
        target_audience=draft.target_audience.strip(),
        scope=_clean_list(draft.scope),
        tone=draft.tone.strip() or "professional",
        must_answer_topics=_clean_list(draft.must_answer_topics),
        must_refuse_topics=_clean_list(draft.must_refuse_topics),
        required_capabilities=_clean_list(draft.required_capabilities),
        document_inventory=inventory,
        assumptions=assumptions,
        clarifying_questions=questions,
        brief=brief.strip(),
    )


async def _draft(
    brief: str,
    inventory: list[DocumentInventoryItem],
    client: LLMClient,
    *,
    unattended: bool,
    answers: list[str] | None,
) -> InterviewDraft:
    mode = (
        "Unattended mode: do not ask questions. Record every gap as an explicit assumption. "
        "clarifying_questions must be an empty list."
        if unattended
        else "Interactive mode: ask at most five clarifying questions that would change the agent design."
    )
    user = (
        f"BRIEF:\n{brief.strip()}\n\n"
        f"DOCUMENTS:\n{_inventory_block(inventory)}\n\n"
        f"PREVIOUS ANSWERS:\n{answers or []}\n\n"
        f"{mode}"
    )
    return await client.complete_model(
        [
            {"role": "system", "content": read_prompt("intake_system.txt")},
            {"role": "user", "content": user},
        ],
        InterviewDraft,
        temperature=0.1,
        max_tokens=1400,
    )


def assess_groundability(requirements: Requirements, documents: list[ParsedDocument], embedder=None) -> list[GroundingItem]:
    items: list[GroundingItem] = []
    seen: set[str] = set()
    claims: list[str] = []
    for claim in [*requirements.must_answer_topics, *requirements.required_capabilities, *requirements.scope]:
        key = claim.strip()
        if not key or key.lower() in seen:
            continue
        seen.add(key.lower())
        claims.append(key)
    semantic = _semantic_best(claims, documents, embedder)
    return [_score_claim(claim, documents, semantic.get(claim)) for claim in claims]


def apply_groundability(requirements: Requirements, items: list[GroundingItem]) -> Requirements:
    """Unsupported answer topics become limitations. Behavioral instructions do not."""
    knowledge = {topic.strip() for topic in requirements.must_answer_topics}
    limitations = list(requirements.knowledge_limitations)
    refusals = list(requirements.must_refuse_topics)
    for item in items:
        if item.status != "unsupported" or item.requirement.strip() not in knowledge:
            continue
        note = f"{item.requirement}: {item.explanation}"
        if note not in limitations:
            limitations.append(note)
        if item.requirement not in refusals:
            refusals.append(item.requirement)
    return requirements.model_copy(
        update={
            "groundability": items,
            "knowledge_limitations": limitations,
            "must_refuse_topics": refusals,
        }
    )


def _stem(word: str) -> str:
    for suffix, minimum in (("ation", 6), ("tion", 6), ("ing", 6), ("ed", 5)):
        if len(word) > minimum and word.endswith(suffix):
            word = word[: -len(suffix)]
            break
    if len(word) > 4 and word.endswith("s") and not word.endswith("ss"):
        word = word[:-1]
    return word


def _terms(text: str) -> set[str]:
    terms: set[str] = set()
    for word in content_words(text):
        terms.add(word)
        terms.add(_stem(word))
    return terms


def _semantic_best(claims: list[str], documents: list[ParsedDocument], embedder) -> dict[str, tuple[float, str, str]]:
    """Best sentence cosine for each claim. Hash embeddings are lexical-only."""
    if embedder is None or str(getattr(embedder, "name", "")).startswith("hash") or not claims:
        return {}
    from forge.textutil import iter_sentences

    sentences: list[tuple[str, str]] = []
    for document in documents:
        for sentence in iter_sentences(document.text):
            sentences.append((document.name, sentence))
    if not sentences:
        return {}
    try:
        import numpy as np

        sent_vecs = np.asarray(embedder.encode([text for _, text in sentences]), dtype=np.float32)
        claim_vecs = np.asarray(embedder.encode(claims), dtype=np.float32)
        sent_vecs = _unit_rows(sent_vecs)
        claim_vecs = _unit_rows(claim_vecs)
        scores = claim_vecs @ sent_vecs.T
    except Exception:
        return {}
    found: dict[str, tuple[float, str, str]] = {}
    for index, claim in enumerate(claims):
        best = int(scores[index].argmax())
        name, sentence = sentences[best]
        found[claim] = (float(scores[index, best]), name, sentence)
    return found


def _unit_rows(matrix):
    import numpy as np

    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


def _score_claim(
    claim: str,
    documents: list[ParsedDocument],
    semantic: tuple[float, str, str] | None = None,
) -> GroundingItem:
    words = _terms(claim)
    if not words:
        return GroundingItem(
            requirement=claim,
            status="partially_supported",
            references=[],
            explanation="The requirement has too little lexical content to match against documents.",
        )
    ranked: list[tuple[float, str]] = []
    for document in documents:
        overlap = len(words & _terms(document.text)) / len(words)
        phrase = 1.0 if contains(document.text, claim) else 0.0
        score = max(overlap, phrase)
        if score > 0:
            ranked.append((score, document.name))
    ranked.sort(reverse=True)
    best = ranked[0][0] if ranked else 0.0
    references = [name for score, name in ranked if score >= 0.25][:3]
    semantic_score, semantic_name, semantic_sentence = semantic or (0.0, "", "")
    paraphrased = semantic_score >= 0.38 and bool(_terms(claim) & _terms(semantic_sentence))
    if paraphrased and semantic_name not in references:
        references = [semantic_name, *references][:3]
    if best >= 0.5 or any(score >= 0.99 for score, _ in ranked) or paraphrased:
        status = "supported"
        explanation = (
            "A paraphrased sentence in the supplied documents supports this requirement."
            if paraphrased and best < 0.5
            else "Matching terminology was found in the supplied documents."
        )
    elif best >= 0.25 or semantic_score >= 0.30:
        status = "partially_supported"
        explanation = "Only part of the requirement's terminology appears in the supplied documents."
    else:
        status = "unsupported"
        explanation = "The supplied documents do not contain this requirement. The agent must treat it as a limitation."
    return GroundingItem(
        requirement=claim,
        status=status,
        references=references,
        explanation=explanation,
    )


def _inventory_block(inventory: list[DocumentInventoryItem]) -> str:
    blocks = []
    for item in inventory:
        blocks.append(
            f"- {item.name} ({item.doc_type}, pages={item.pages}, rows={item.rows}, chars={item.characters})\n"
            f"  excerpt: {item.summary}"
        )
    return "\n".join(blocks)


def _clean_list(values: list[str]) -> list[str]:
    cleaned: list[str] = []
    for value in values:
        text = value.strip()
        if text and text not in cleaned:
            cleaned.append(text)
    return cleaned
