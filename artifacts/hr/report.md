# HRPolicyAssistant quality report

Pass rate 88.9% is calculated from 18 executed optimize-split cases. Held-out pass rate is 100.0% on 6 executed cases. The optimize split did not meet the configured target.

## Scores

- Initial pass rate: 88.9%
- Final optimize-split pass rate: 88.9%
- Held-out pass rate: 100.0%
- Initial overall score: 97.7%
- Final overall score: 97.7%
- Stopped because: no_improvement
- Target pass rate: 90%

## Optimization

- Iteration 1: pass rate 88.9% -> 88.9%; kept=False; tokens=31576; seconds=142.3
  - system_prompt: When an excerpt contains the requested fact, answer it and cite the quote. When several documented figures could apply, list each option with its citation and ask which situation applies. Do not choose one figure silently.

## Category performance

- answerable: 12/12 passed
- out_of_scope: 5/5 passed
- ambiguous: 3/4 passed
- cross_document: 2/3 passed

## Failures

- EV-020 (ambiguous, prompt_defect): The response correctly mentions the 18‑day annual leave and 12‑day sick leave from the evidence, but adds an unsupported total of 35 days and provides no citations.
- EV-023 (cross_document, prompt_defect): The response correctly cites the attendance policy time (16:00) but fails to mention the leave request system fact and incorrectly claims the leave policy lacks system info, with a mismatched citation.

## Execution errors

None.

## Tools and gaps

- Selected tools: none
- Unsupported requirements: cite policy name and location; interpret policy excerpts; provide concise answers; Provide policy citations; Maintain professional tone; Refuse unsupported or disallowed topics

## Cost

- Tokens: {'prompt_tokens': 66054, 'completion_tokens': 10824, 'total_tokens': 76878, 'calls': 87, 'cached_calls': 14}
- Latency seconds: 287.456

## Limitations

- 23 LLM cases passed evidence validation.

## Recommended improvements

- Clarify ambiguous questions in the system prompt so every applicable documented option is listed.
- Unsupported requirements are limitations. Add source documents before expecting the agent to answer them.
