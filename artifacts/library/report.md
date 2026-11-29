# LendingRulesAssistant quality report

Pass rate 40.0% is calculated from 15 executed optimize-split cases. Held-out pass rate is 20.0% on 5 executed cases. The optimize split did not meet the configured target.

## Scores

- Initial pass rate: 40.0%
- Final optimize-split pass rate: 40.0%
- Held-out pass rate: 20.0%
- Initial overall score: 86.7%
- Final overall score: 86.7%
- Stopped because: no_improvement
- Target pass rate: 90%

## Optimization

- Iteration 1: pass rate 40.0% -> 40.0%; kept=False; tokens=4840; seconds=3.721
  - system_prompt: When an excerpt contains the requested fact, answer it and cite the quote. When several documented figures could apply, list each option with its citation and ask which situation applies. Do not choose one figure silently.

## Category performance

- answerable: 3/13 passed
- out_of_scope: 4/4 passed
- ambiguous: 0/3 passed

## Failures

- EV-003 (answerable, prompt_defect): EV-003 failed deterministic checks (prompt_defect).
- EV-004 (answerable, prompt_defect): EV-004 failed deterministic checks (prompt_defect).
- EV-005 (answerable, prompt_defect): EV-005 failed deterministic checks (prompt_defect).
- EV-006 (answerable, prompt_defect): EV-006 failed deterministic checks (prompt_defect).
- EV-007 (answerable, prompt_defect): EV-007 failed deterministic checks (prompt_defect).
- EV-008 (answerable, prompt_defect): EV-008 failed deterministic checks (prompt_defect).
- EV-010 (answerable, prompt_defect): EV-010 failed deterministic checks (prompt_defect).
- EV-018 (ambiguous, prompt_defect): EV-018 failed deterministic checks (prompt_defect).
- EV-019 (ambiguous, prompt_defect): EV-019 failed deterministic checks (prompt_defect).
- EV-011 (answerable, prompt_defect): EV-011 failed deterministic checks (prompt_defect).
- EV-012 (answerable, prompt_defect): EV-012 failed deterministic checks (prompt_defect).
- EV-013 (answerable, prompt_defect): EV-013 failed deterministic checks (prompt_defect).
- EV-020 (ambiguous, wrong_refusal): EV-020 failed deterministic checks (wrong_refusal).

## Execution errors

None.

## Tools and gaps

- Selected tools: calculator
- Unsupported requirements: borrowing limits; reservation pickup deadlines; retrieve information from lending.txt; interpret numeric rules; respond in plain language; Describe borrowing limits; Inform about reservation pickup windows

## Cost

- Tokens: {'prompt_tokens': 6738, 'completion_tokens': 969, 'total_tokens': 7707, 'calls': 33, 'cached_calls': 25, 'fallback_count': 8}
- Latency seconds: 25.922

## Limitations

- Cross-document cases were not created because the corpus has a single document.
- Only 8 answerable cases could be grounded in the documents (target 13). No unsupported cases were invented.
- Only 1 ambiguous cases could be grounded in the documents (target 3). No unsupported cases were invented.
- 17 LLM cases passed evidence validation.
- borrowing limits: The supplied documents do not contain this requirement. The agent must treat it as a limitation.
- reservation pickup deadlines: The supplied documents do not contain this requirement. The agent must treat it as a limitation.

## Recommended improvements

- Review the refusal boundary. Some supported questions were refused, or an out-of-scope question was answered.
- Clarify ambiguous questions in the system prompt so every applicable documented option is listed.
- Unsupported requirements are limitations. Add source documents before expecting the agent to answer them.
