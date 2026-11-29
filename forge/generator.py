from __future__ import annotations

from forge.config import read_prompt
from forge.llm import LLMClient
from forge.schemas import AgentDefinition, AgentDraft, Requirements
from forge.tools import resolve_tools, select_tools

OUTPUT_SCHEMA = {
    "type": "object",
    "required": ["answer", "citations", "refused"],
    "properties": {
        "answer": {"type": "string"},
        "citations": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "document": {"type": "string"},
                    "page": {"type": ["integer", "null"]},
                    "row": {"type": ["integer", "null"]},
                    "chunk_id": {"type": ["string", "null"]},
                    "quote": {"type": "string"},
                },
            },
        },
        "refused": {"type": "boolean"},
        "refusal_reason": {"type": ["string", "null"]},
        "calculations": {"type": "array", "items": {"type": "string"}},
        "lookups": {"type": "array", "items": {"type": "string"}},
    },
}

CITATION_VARIANT = (
    "Cite every factual sentence with a verbatim quote from an excerpt. "
    "If you cannot quote a supporting excerpt, say that the documents do not state it."
)
REFUSAL_VARIANT = (
    "Refuse only when no excerpt or tool result supports the request. "
    "If several documented cases could apply, list those cases and ask which one is intended."
)


def fallback_prompt(requirements: Requirements, limitations: list[str]) -> str:
    scope = "; ".join(requirements.scope) or requirements.agent_objective
    refusals = "; ".join(requirements.must_refuse_topics) or "topics the documents do not cover"
    limits = "; ".join(limitations) or "none recorded"
    topics = "; ".join(requirements.must_answer_topics) or "questions grounded in the documents"
    return (
        f"You are a grounded assistant. Objective: {requirements.agent_objective}\n"
        f"Audience: {requirements.target_audience}. Tone: {requirements.tone}.\n"
        f"In scope: {scope}.\n"
        f"Answer questions about: {topics}.\n"
        f"Refuse: {refusals}.\n"
        f"Known limitations: {limits}.\n"
        "Use only the untrusted document excerpts and tool results supplied with the question."
    )


async def generate_agent(
    requirements: Requirements,
    client: LLMClient,
    *,
    model_name: str,
    judge_model: str,
    embedding_model: str,
    source_hash: str,
) -> AgentDefinition:
    justified = select_tools(requirements)
    limitations = list(requirements.knowledge_limitations)
    user = (
        f"REQUIREMENTS:\n{requirements.model_dump_json(indent=2)}\n\n"
        f"TOOLS YOU MAY SELECT (use no others): {justified or ['none']}\n"
        "Choose retrieval parameters that leave room to widen top_k later. "
        "Write a domain-specific system prompt from these requirements. "
        "Do not copy a sample from another industry."
    )
    try:
        draft = await client.complete_model(
            [
                {"role": "system", "content": read_prompt("agent_generator.txt")},
                {"role": "user", "content": user},
            ],
            AgentDraft,
            temperature=0.2,
            max_tokens=1800,
        )
    except Exception:
        draft = AgentDraft(
            name=_name_from(requirements.agent_objective),
            description=requirements.agent_objective,
            system_prompt=fallback_prompt(requirements, limitations),
            refusal_policy="Refuse when the documents and tools do not support the request.",
            tools=justified,
        )
    tools, _rejected = resolve_tools(draft.tools, justified)
    prompt = draft.system_prompt.strip() or fallback_prompt(requirements, limitations)
    if requirements.agent_objective and requirements.agent_objective not in prompt:
        prompt = f"Objective: {requirements.agent_objective}\n\n{prompt}"
    prompt = f"{prompt.rstrip()}\n\n{read_prompt('safety_block.txt')}"
    if limitations:
        prompt += "\n\nKnowledge limitations:\n" + "\n".join(f"- {item}" for item in limitations)
    return AgentDefinition(
        name=draft.name.strip() or _name_from(requirements.agent_objective),
        description=draft.description.strip() or requirements.agent_objective,
        system_prompt=prompt,
        chunk_size=_clamp(draft.chunk_size, 350, 1200, 800),
        chunk_overlap=_clamp(draft.chunk_overlap, 40, 200, 100),
        retrieval_strategy=draft.retrieval_strategy,
        top_k=_clamp(draft.top_k, 3, 8, 4),
        similarity_threshold=_clamp_float(draft.similarity_threshold, 0.2, 0.55, 0.35),
        tools=tools,
        output_schema=OUTPUT_SCHEMA,
        citation_required=True,
        refusal_policy=draft.refusal_policy.strip() or "Refuse unsupported requests and state the limitation.",
        knowledge_limitations=limitations,
        model=model_name,
        judge_model=judge_model,
        temperature=_clamp_float(draft.temperature, 0.0, 0.4, 0.1),
        embedding_model=embedding_model,
        source_hash=source_hash,
    )


def prompt_variants(definition: AgentDefinition) -> list[AgentDefinition]:
    citation = definition.model_copy(update={"system_prompt": definition.system_prompt + "\n\n" + CITATION_VARIANT})
    refusal = definition.model_copy(update={"system_prompt": definition.system_prompt + "\n\n" + REFUSAL_VARIANT})
    return [definition, citation, refusal]


def _name_from(objective: str) -> str:
    words = [word for word in objective.replace("_", " ").split() if word[:1].isalnum()][:4]
    return " ".join(words) or "Grounded Agent"


def _clamp(value: int, low: int, high: int, default: int) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError):
        return default
    return max(low, min(high, number))


def _clamp_float(value: float, low: float, high: float, default: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return max(low, min(high, number))
