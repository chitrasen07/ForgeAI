from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class ForgeModel(BaseModel):
    model_config = ConfigDict(extra="ignore")


class DocumentInventoryItem(ForgeModel):
    name: str
    doc_type: str
    pages: int | None = None
    rows: int | None = None
    characters: int
    summary: str


class GroundingItem(ForgeModel):
    requirement: str
    status: Literal["supported", "partially_supported", "unsupported"]
    references: list[str] = Field(default_factory=list)
    explanation: str


class Requirements(ForgeModel):
    agent_objective: str
    target_audience: str
    scope: list[str]
    tone: str
    must_answer_topics: list[str]
    must_refuse_topics: list[str]
    required_capabilities: list[str]
    document_inventory: list[DocumentInventoryItem]
    assumptions: list[str] = Field(default_factory=list)
    knowledge_limitations: list[str] = Field(default_factory=list)
    clarifying_questions: list[str] = Field(default_factory=list)
    groundability: list[GroundingItem] = Field(default_factory=list)
    brief: str = ""


class InterviewDraft(ForgeModel):
    agent_objective: str
    target_audience: str
    scope: list[str]
    tone: str
    must_answer_topics: list[str]
    must_refuse_topics: list[str]
    required_capabilities: list[str]
    assumptions: list[str] = Field(default_factory=list)
    clarifying_questions: list[str] = Field(default_factory=list)


class AgentDefinition(ForgeModel):
    name: str
    description: str
    system_prompt: str
    chunk_size: int
    chunk_overlap: int
    retrieval_strategy: Literal["semantic", "keyword", "hybrid"]
    top_k: int
    similarity_threshold: float
    tools: list[str]
    output_schema: dict[str, Any]
    citation_required: bool = True
    refusal_policy: str
    knowledge_limitations: list[str] = Field(default_factory=list)
    model: str
    judge_model: str = ""
    temperature: float = 0.1
    embedding_model: str = ""
    documents_dir: str = "documents"
    index_dir: str = "index"
    source_hash: str = ""


class AgentDraft(ForgeModel):
    name: str
    description: str
    system_prompt: str
    chunk_size: int = 800
    chunk_overlap: int = 100
    retrieval_strategy: Literal["semantic", "keyword", "hybrid"] = "hybrid"
    top_k: int = 4
    similarity_threshold: float = 0.35
    tools: list[str] = Field(default_factory=list)
    refusal_policy: str
    citation_required: bool = True
    temperature: float = 0.1


class Citation(ForgeModel):
    document: str
    page: int | None = None
    row: int | None = None
    chunk_id: str | None = None
    quote: str = ""


class AgentAnswer(ForgeModel):
    answer: str = ""
    citations: list[Citation] = Field(default_factory=list)
    refused: bool = False
    refusal_reason: str | None = None
    calculations: list[str] = Field(default_factory=list)
    lookups: list[str] = Field(default_factory=list)


class EvalCase(ForgeModel):
    case_id: str
    question: str
    category: Literal["answerable", "out_of_scope", "ambiguous", "cross_document"]
    expected_key_facts: list[str]
    expected_source_documents: list[str]
    supporting_evidence: list[str]
    expected_answer_behavior: str
    expected_refusal: bool
    expected_tool: str | None = None
    split: Literal["optimize", "held_out"] = "optimize"
    origin: Literal["llm", "extracted"] = "extracted"


class EvalSet(ForgeModel):
    cases: list[EvalCase]
    frozen: bool = True
    generator_prompt: str
    distribution: dict[str, int]
    notes: list[str] = Field(default_factory=list)
    target: int


class LLMCaseDraft(ForgeModel):
    question: str
    category: Literal["answerable", "out_of_scope", "ambiguous", "cross_document"]
    sentence_ids: list[str] = Field(default_factory=list)
    expected_refusal: bool
    expected_answer_behavior: str
    expected_tool: str | None = None


class LLMCaseBatch(ForgeModel):
    cases: list[LLMCaseDraft] = Field(default_factory=list)


class JudgeDraft(ForgeModel):
    factual_correctness: float = 0.0
    groundedness: float = 0.0
    citation_accuracy: float = 0.0
    explanation: str = ""


class DimensionScores(ForgeModel):
    factual_correctness: float
    groundedness: float
    citation_accuracy: float
    refusal_correctness: float
    output_contract: float
    tool_correctness: float | None = None
    overall: float
    passed: bool
    failure_category: str | None = None
    judge_explanation: str = ""
    deterministic: dict[str, Any] = Field(default_factory=dict)
    llm: dict[str, Any] | None = None


class EvalResult(ForgeModel):
    case_id: str
    question: str
    category: str
    answer: str = ""
    refused: bool = False
    citations: list[Citation] = Field(default_factory=list)
    retrieved: list[dict[str, Any]] = Field(default_factory=list)
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    scores: DimensionScores | None = None
    passed: bool = False
    failure_category: str | None = None
    explanation: str = ""
    error: str | None = None
    elapsed_seconds: float = 0.0
    tokens: int = 0


class EvalRun(ForgeModel):
    label: str
    pass_rate: float | None
    overall: float | None
    executed: int
    errors: int
    results: list[EvalResult]


class ChangeRecord(ForgeModel):
    parameter: str
    before: Any = None
    after: Any = None
    reason: str
    cases: list[str] = Field(default_factory=list)


class IterationLog(ForgeModel):
    iteration: int
    failure_categories: dict[str, int]
    changes: list[ChangeRecord]
    cases_addressed: list[str]
    kept: bool
    score_before: float | None
    score_after: float | None
    pass_rate_before: float | None
    pass_rate_after: float | None
    tokens: int
    elapsed_seconds: float
    config_before: dict[str, Any]
    config_after: dict[str, Any]


class OptimizationOutcome(ForgeModel):
    definition: AgentDefinition
    results: list[EvalResult]
    baseline_results: list[EvalResult] = Field(default_factory=list)
    logs: list[IterationLog]
    stopped_reason: str
    pass_rate: float | None
    overall: float | None


class Scorecard(ForgeModel):
    agent_name: str
    provider: str
    generator_model: str
    judge_model: str
    initial_pass_rate: float | None = None
    final_pass_rate: float | None = None
    held_out_pass_rate: float | None = None
    initial_overall: float | None = None
    final_overall: float | None = None
    held_out_overall: float | None = None
    iterations: list[dict[str, Any]] = Field(default_factory=list)
    category_performance: dict[str, Any] = Field(default_factory=dict)
    passed_cases: list[str] = Field(default_factory=list)
    failed_cases: list[dict[str, Any]] = Field(default_factory=list)
    execution_errors: list[dict[str, Any]] = Field(default_factory=list)
    unsupported_requirements: list[str] = Field(default_factory=list)
    selected_tools: list[str] = Field(default_factory=list)
    tokens: dict[str, int] = Field(default_factory=dict)
    latency_seconds: float = 0.0
    limitations: list[str] = Field(default_factory=list)
    recommendations: list[str] = Field(default_factory=list)
    stopped_reason: str = ""
    honest_note: str = ""
    mocked: bool = False
    target_pass_rate: float = 0.9
    eval_case_count: int = 0
    held_out_count: int = 0
