# MaritimeProcurementAssistant quality report

Pass rate 61.1% is calculated from 18 executed optimize-split cases. Held-out pass rate is 40.0% on 5 executed cases. 1 case(s) failed before scoring and are excluded from the pass rate. The optimize split did not meet the configured target.

## Scores

- Initial pass rate: 50.0%
- Final optimize-split pass rate: 61.1%
- Held-out pass rate: 40.0%
- Initial overall score: 89.8%
- Final overall score: 90.8%
- Stopped because: no_improvement
- Target pass rate: 90%

## Optimization

- Iteration 1: pass rate 50.0% -> 55.6%; kept=True; tokens=0; seconds=0.169
  - system_prompt: When an excerpt contains the requested fact, answer it and cite the quote. When several documented figures could apply, list each option with its citation and ask which situation applies. Do not choose one figure silently.
- Iteration 2: pass rate 55.6% -> 61.1%; kept=True; tokens=24016; seconds=57.63
  - top_k: More passages are retrieved because the answer was absent from the previous context.
- Iteration 3: pass rate 61.1% -> 61.1%; kept=False; tokens=23039; seconds=109.64
  - top_k: More passages are retrieved because the answer was absent from the previous context.

## Category performance

- answerable: 4/11 passed, 1 execution errors
- out_of_scope: 5/5 passed
- ambiguous: 3/4 passed
- cross_document: 1/3 passed

## Failures

- EV-001 (answerable, prompt_defect): The response correctly states that documented approval is required for a $600 purchase order, which is supported by the verified evidence, and the citation accurately reflects the source text.
- EV-002 (answerable, retrieval_miss): The agent refused despite the question being answerable; no supporting evidence was provided, so all scores are zero.
- EV-003 (answerable, prompt_defect): The response correctly states the required three quotations, which is supported by the verified evidence, and the citation accurately reflects the source text.
- EV-006 (answerable, prompt_defect): The response correctly states the minimum order quantity as 4, which is directly supported by the verified evidence, and the citation quote matches the evidence.
- EV-009 (answerable, retrieval_miss): The agent refused, but the expected answer was to identify the part with the lowest unit price; the refusal is incorrect and not supported by the evidence.
- EV-020 (ambiguous, prompt_defect): The answer correctly cites the 175 USD price from the evidence, but it omits the other valid price (85 USD), so only half of the expected facts are provided.
- EV-022 (cross_document, prompt_defect): The answer correctly cites the procurement policy statement about the Fleet Manager, but it omits the expected fact about SUP-03 requiring manager review and incorrectly cites a supplier detail unrelated to managers.
- EV-010 (answerable, retrieval_miss): The agent refused to answer, but the case expects an answer listing parts not safety critical; the response provides no factual content or citations.
- EV-011 (answerable, prompt_defect): The response correctly identifies SUP-03 as not holding ISO 9001, and the citation matches the verified evidence.
- EV-024 (cross_document, prompt_defect): The response correctly calculates 3×240=720 USD and notes the purchase order requirement, both supported by the provided evidence and cited accurately.

## Execution errors

- EV-012: Model request failed: Error code: 429 - {'error': {'message': 'Rate limit reached for model `openai/gpt-oss-20b` in organization `org_01m25md0jcesjvep8z9zfw7h4h` service tier `on_demand` on tokens per day (TPD): Limit 200000, Used 198606, Requested 1947. Please try again in 3m58.896s. Need more tokens? Upgrade to Dev Tier today at https://console.groq.com/settings/billing', 'type': 'tokens', 'code': 'rate_limit_exceeded'}}

## Tools and gaps

- Selected tools: csv_lookup, calculator
- Unsupported requirements: cost calculation; policy rule explanation; citation of relevant document passages; cite catalogue rows and policy passages

## Cost

- Tokens: {'prompt_tokens': 43551, 'completion_tokens': 6216, 'total_tokens': 49767, 'calls': 165, 'cached_calls': 137}
- Latency seconds: 495.76

## Limitations

- 19 LLM cases passed evidence validation.

## Recommended improvements

- Review chunk size and the embedding model; some supported facts were still not retrieved.
- Clarify ambiguous questions in the system prompt so every applicable documented option is listed.
- Unsupported requirements are limitations. Add source documents before expecting the agent to answer them.
