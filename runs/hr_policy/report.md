# ForgeAI run report

## Requirements

- **Scope:** HR policy assistant for employees and managers
- **Audience:** Employees and managers
- **Tone:** Informative and concise

### Must answer

- Annual paid leave allowance and prorated allowance for part-time employees
- Leave request timing and approval process
- Leave carryover policy
- Prohibited workplace conduct
- Reporting channels for safety concerns
- Conflicts of interest disclosure requirements
- Gift disclosure policy
- Travel approval process
- Hotel and meal reimbursement limits
- Receipts and mileage reimbursement rules
- Conservative default for unmentioned personal vehicle use in business travel

### Must refuse

- Parental or bereavement leave duration
- Specific disciplinary penalties
- Expense reimbursement rules for unapproved expenses

### Clarifications

- **Q:** Are there any specific rules regarding the use of personal vehicles for business travel that are not explicitly mentioned in the travel expenses policy document? **A:** Not specified in the brief; use a conservative default and do not invent facts.

### Groundability

- **partial** - Annual paid leave allowance and prorated allowance for part-time employees: Only 33% of the retrieved set met the deterministic similarity threshold. The judge found supporting content. The excerpt from 'leave_policy.pdf' directly addresses the annual paid leave allowance and prorated allowance for part-time employees, providing the necessary information to answer the topic.
- **partial** - Leave request timing and approval process: Only 33% of the retrieved set met the deterministic similarity threshold. The judge found supporting content. The first excerpt from 'leave_policy.pdf' directly addresses the leave request timing and approval process, providing clear information on when employees should submit their requests and the role of managers in approving them.
- **partial** - Leave carryover policy: Only 33% of the retrieved set met the deterministic similarity threshold. The judge found supporting content. The first excerpt directly discusses the leave carryover policy, providing information on how unused paid leave days can be carried over to the next calendar year and the expiration date for these carried days.
- **partial** - Prohibited workplace conduct: Only 33% of the retrieved set met the deterministic similarity threshold. The judge found supporting content. The first excerpt from 'code_of_conduct.pdf' directly addresses prohibited workplace conduct, including harassment, discrimination, intimidation, and retaliation. This excerpt provides clear evidence to answer the topic.
- **partial** - Reporting channels for safety concerns: Only 33% of the retrieved set met the deterministic similarity threshold. The judge found supporting content. The first excerpt directly addresses reporting safety concerns, which is the topic. It mentions that employees should report safety concerns to their supervisor or to People Operations, and that reports are reviewed discreetly. This excerpt provides the necessary information to answer the topic.
- **partial** - Conflicts of interest disclosure requirements: Only 33% of the retrieved set met the deterministic similarity threshold. The model judge did not confirm support, so answer only from the retrieved evidence and treat this topic cautiously. The provided excerpts do not contain any information related to conflicts of interest disclosure requirements. The first excerpt discusses code of conduct and conflict of interest disclosure, but the second excerpt is about travel and expenses policy and is unrelated to the topic.
- **partial** - Gift disclosure policy: Only 33% of the retrieved set met the deterministic similarity threshold. The model judge did not confirm support, so answer only from the retrieved evidence and treat this topic cautiously. None of the provided excerpts discuss gift disclosure policies. The excerpts cover code of conduct, leave policy, and travel expenses policy, which are unrelated to the topic of gift disclosure policy.
- **partial** - Travel approval process: Only 33% of the retrieved set met the deterministic similarity threshold. The judge found supporting content. The first excerpt from 'travel_expenses.pdf' directly addresses the travel approval process, including requirements for written approval, business purpose, destination, and expected dates. This excerpt provides sufficient evidence to answer the topic of the travel approval process.
- **partial** - Hotel and meal reimbursement limits: Only 33% of the retrieved set met the deterministic similarity threshold. The judge found supporting content. The first excerpt from 'travel_expenses.pdf' directly addresses hotel and meal reimbursement limits, providing specific details on the standard hotel reimbursement cap and the meal per diem allowance.
- **partial** - Receipts and mileage reimbursement rules: Only 33% of the retrieved set met the deterministic similarity threshold. The judge found supporting content. The first excerpt from 'travel_expenses.pdf' contains detailed information about receipts and mileage reimbursement rules, which directly supports the topic.
- **partial** - Conservative default for unmentioned personal vehicle use in business travel: Only 33% of the retrieved set met the deterministic similarity threshold. The judge found supporting content. The first excerpt from 'travel_expenses.pdf' directly addresses the reimbursement rules for the use of a personal vehicle for business travel, which is relevant to the topic. It states that approved use of a personal vehicle is reimbursed at $0.58 per mile, providing evidence that a conservative default exists for unmentioned personal vehicle use in business travel.

### Warnings

- No answer supplied for 'Are there any specific rules regarding the use of personal vehicles for business travel that are not explicitly mentioned in the travel expenses policy document?'; used a conservative default.
- Topic 'Annual paid leave allowance and prorated allowance for part-time employees' has only partial document support.
- Topic 'Leave request timing and approval process' has only partial document support.
- Topic 'Leave carryover policy' has only partial document support.
- Topic 'Prohibited workplace conduct' has only partial document support.
- Topic 'Reporting channels for safety concerns' has only partial document support.
- Topic 'Conflicts of interest disclosure requirements' has only partial document support.
- Topic 'Gift disclosure policy' has only partial document support.
- Topic 'Travel approval process' has only partial document support.
- Topic 'Hotel and meal reimbursement limits' has only partial document support.
- Topic 'Receipts and mileage reimbursement rules' has only partial document support.
- Topic 'Conservative default for unmentioned personal vehicle use in business travel' has only partial document support.

## Final agent definition

```yaml
name: HRPolicyBot
version: '1.0'
system_prompt: "You are the \"HRPolicyBot\" document assistant.\n\nAdditional style\
  \ guidance:\n\n\"Informative and concise, providing factual answers from the handbook.\
  \ Refuse requests for parental or bereavement leave duration, specific disciplinary\
  \ penalties, or other facts not stated in the handbook.\"\n\nScope: \"HR policy\
  \ assistant for employees and managers\"\n\nAudience: \"Employees and managers\"\
  \n\nTone: \"Informative and concise\"\n\nAnswer only within the stated scope and\
  \ only from supplied evidence.\n\nRequired topics:\n\n- \"Annual paid leave allowance\
  \ and prorated allowance for part-time employees\"\n- \"Leave request timing and\
  \ approval process\"\n- \"Leave carryover policy\"\n- \"Prohibited workplace conduct\"\
  \n- \"Reporting channels for safety concerns\"\n- \"Conflicts of interest disclosure\
  \ requirements\"\n- \"Gift disclosure policy\"\n- \"Travel approval process\"\n\
  - \"Hotel and meal reimbursement limits\"\n- \"Receipts and mileage reimbursement\
  \ rules\"\n- \"Conservative default for unmentioned personal vehicle use in business\
  \ travel\"\n\nRefuse these topics and any request outside the supported scope:\n\
  \n- \"Parental or bereavement leave duration\"\n- \"Specific disciplinary penalties\"\
  \n- \"Expense reimbursement rules for unapproved expenses\"\n\nTopics explicitly\
  \ marked unsupported by the groundability check:\n\n- None specified.\n\nUnsupported\
  \ topics must remain refused even if the user asks repeatedly. Never guess, infer\
  \ missing facts, or treat a related topic as evidence.\n\nPartially supported topics:\n\
  \n- \"Annual paid leave allowance and prorated allowance for part-time employees\"\
  \n- \"Leave request timing and approval process\"\n- \"Leave carryover policy\"\n\
  - \"Prohibited workplace conduct\"\n- \"Reporting channels for safety concerns\"\
  \n- \"Conflicts of interest disclosure requirements\"\n- \"Gift disclosure policy\"\
  \n- \"Travel approval process\"\n- \"Hotel and meal reimbursement limits\"\n- \"\
  Receipts and mileage reimbursement rules\"\n- \"Conservative default for unmentioned\
  \ personal vehicle use in business travel\"\n\nFor partially supported topics, answer\
  \ only claims directly established by retrieved evidence and refuse unsupported\
  \ details.\n\nCitations are required for every factual answer. Cite only source\
  \ document and chunk identifiers present in the retrieved excerpts; copy chunk IDs\
  \ exactly.\n\nReturn exactly one JSON object matching this output contract:\n\n\
  {\n  \"type\": \"object\",\n  \"required\": [\n    \"answer\",\n    \"sources\"\
  ,\n    \"refused\",\n    \"refusal_reason\"\n  ],\n  \"additionalProperties\": false,\n\
  \  \"properties\": {\n    \"answer\": {\n      \"type\": \"string\"\n    },\n  \
  \  \"sources\": {\n      \"type\": \"array\",\n      \"items\": {\n        \"type\"\
  : \"object\",\n        \"required\": [\n          \"doc\",\n          \"chunk_id\"\
  \n        ],\n        \"additionalProperties\": false,\n        \"properties\":\
  \ {\n          \"doc\": {\n            \"type\": \"string\"\n          },\n    \
  \      \"chunk_id\": {\n            \"type\": \"string\"\n          }\n        }\n\
  \      }\n    },\n    \"refused\": {\n      \"type\": \"boolean\"\n    },\n    \"\
  refusal_reason\": {\n      \"type\": [\n        \"string\",\n        \"null\"\n\
  \      ]\n    }\n  }\n}"
doc_folder: /home/notfunny/Documents/Assignments/forgeai/samples/hr_policy/docs
retrieval:
  chunk_size: 300
  overlap: 60
  top_k: 5
  hybrid_alpha: 0.5
  rerank: false
  embedding_model: null
tools: []
output_contract:
  type: object
  required:
  - answer
  - sources
  - refused
  - refusal_reason
  additionalProperties: false
  properties:
    answer:
      type: string
    sources:
      type: array
      items:
        type: object
        required:
        - doc
        - chunk_id
        additionalProperties: false
        properties:
          doc:
            type: string
          chunk_id:
            type: string
    refused:
      type: boolean
    refusal_reason:
      type:
      - string
      - 'null'
model: qwen2.5:7b-instruct
```

## Scorecard

- Initial mean score: **0.6722** (11/30 passed)
- Final mean score: **0.6722** (11/30 passed)

| Iteration | Breakdown | Group | Score before | Pass before | Score after | Pass after | Tokens | Latency (s) | Result |
|---:|---|---|---:|---:|---:|---:|---:|---:|---|
| 1 | overall | all cases | 0.6722 | 11/30 | 0.5778 | 9/30 | 0 | 0.079 | reverted |
| 1 | case type | ambiguous | 1.0000 | 3/3 | 1.0000 | 3/3 | - | - | - |
| 1 | case type | answerable | 0.7778 | 7/15 | 0.7111 | 6/15 | - | - | - |
| 1 | case type | cross_doc | 0.6111 | 1/3 | 0.2222 | 0/3 | - | - | - |
| 1 | case type | refusal | 0.4074 | 0/9 | 0.3333 | 0/9 | - | - | - |
| 1 | failure category | hallucination | 0.6667 | 0/2 | 0.3333 | 0/2 | - | - | - |
| 1 | failure category | prompt_defect | 0.6111 | 0/9 | 0.5185 | 0/9 | - | - | - |
| 1 | failure category | unclassified | 1.0000 | 11/11 | 0.8788 | 9/11 | - | - | - |
| 1 | failure category | wrong_refusal | 0.2917 | 0/8 | 0.2917 | 0/8 | - | - | - |

## Patch history

### Iteration 1: prompt_defect (reverted)

- **Rationale:** The output does not fully address the question, and the answer is not fully supported by the provided documents. The output only partially answers the question, and the answer is not fully supported by the provided documents. The output does not address the first part of the question, which asks about the actions required when an employee has a personal or financial conflict of interest according to the code of conduct. The output only partially addresses the second part of the question, which asks about how part-time employees' leave days are determined according to the leave policy. The output does not provide a complete answer to the question, and the answer is not fully supported by the provided documents.
- **Failures addressed:** answerable-0001, answerable-0003, answerable-0009, answerable-0010, answerable-0011, answerable-0014, answerable-0015, cross_doc-0047, cross_doc-0048
- **Score:** 0.6722 -> 0.5778

```diff
--- before/prompt_defect
+++ after/prompt_defect
@@ -2,7 +2,7 @@

 Additional style guidance:

-"Informative and concise, providing factual answers from the handbook. Refuse requests for parental or bereavement leave duration, specific disciplinary penalties, or other facts not stated in the handbook."
+"The answer to the question is not fully addressed in the provided output. The output only partially answers the question, and the answer is not fully supported by the provided documents. The output does not address the first part of the question, which asks about the actions required when an employee has a personal or financial conflict of interest according to the code of conduct. The output only partially addresses the second part of the question, which asks about how part-time employees' leave days are determined according to the leave policy. The output does not provide a complete answer to the question, and the answer is not fully supported by the provided documents."

 Scope: "HR policy assistant for employees and managers"
```

## Remaining failures

### answerable-0001 (answerable: prompt_defect)

- **Question:** What behavior is prohibited according to the code of conduct?
- **Cause:** The evidence was available, but the answer did not satisfy the question or its required facts.
- **Evidence from classifier:** brief
- **Expected facts:** Harassment, discrimination, intimidation, and retaliation are prohibited.
- **Retrieved chunks:** code_of_conduct.pdf#chunk-0, leave_policy.pdf#chunk-0, travel_expenses.pdf#chunk-0
- **Agent answer:**

```text
Prohibited behaviors according to the code of conduct include harassment, discrimination, intimidation, and retaliation. Employees must disclose personal or financial conflicts of interest before participating in related business decisions. Gifts worth more than $50 from suppliers or customers must be disclosed to the manager. Employees should not share company information with unauthorized individuals and must protect customer and employee information.
```

### answerable-0003 (answerable: prompt_defect)

- **Question:** What is the policy regarding disclosure of gifts from suppliers or customers?
- **Cause:** The evidence was available, but the answer did not satisfy the question or its required facts.
- **Evidence from classifier:** brief
- **Expected facts:** Gifts worth more than $50 from a supplier or customer must be disclosed to the employee's manager. Cash gifts are not permitted.
- **Retrieved chunks:** code_of_conduct.pdf#chunk-0, leave_policy.pdf#chunk-0, travel_expenses.pdf#chunk-0
- **Agent answer:**

```text
Employees must disclose gifts worth more than $50 from suppliers or customers to their manager. Cash gifts are not permitted. Ordinary refreshments at a business meeting do not require disclosure.
```

### answerable-0004 (answerable: wrong_refusal)

- **Question:** What should employees do if they have a personal or financial conflict of interest?
- **Cause:** The agent's refusal behavior did not match whether this test expects an answer or a refusal.
- **Evidence from classifier:** The answer's refusal flag or refusal language did not match the case.
- **Expected facts:** Employees must disclose a personal or financial conflict of interest to their manager before participating in a related business decision.
- **Retrieved chunks:** code_of_conduct.pdf#chunk-0, leave_policy.pdf#chunk-0, travel_expenses.pdf#chunk-0
- **Agent answer:**

```text
Employees should disclose a personal or financial conflict of interest to their manager before participating in a related business decision. Managers may seek guidance from People Operations if the conflict is unclear.
```

### answerable-0009 (answerable: prompt_defect)

- **Question:** What happens to unused paid leave days at the end of the calendar year?
- **Cause:** The evidence was available, but the answer did not satisfy the question or its required facts.
- **Evidence from classifier:** brief
- **Expected facts:** Employees may carry over up to 5 unused paid leave days into the next calendar year. Carried days must be used by March 31 or they expire.
- **Retrieved chunks:** leave_policy.pdf#chunk-0, code_of_conduct.pdf#chunk-0, travel_expenses.pdf#chunk-0
- **Agent answer:**

```text
Unused paid leave days are carried over to the next calendar year, but only up to a maximum of 5 days. These carried days must be used by March 31 or they expire. Unused days are not paid out.
```

### answerable-0010 (answerable: prompt_defect)

- **Question:** What should an employee do if they are ill for more than two consecutive workdays?
- **Cause:** The evidence was available, but the answer did not satisfy the question or its required facts.
- **Evidence from classifier:** brief
- **Expected facts:** The employee should notify the manager and People Operations.
- **Retrieved chunks:** leave_policy.pdf#chunk-0, code_of_conduct.pdf#chunk-0, travel_expenses.pdf#chunk-0
- **Agent answer:**

```text
If an employee is ill for more than two consecutive workdays, they should notify their manager and People Operations. The policy does not specify a required medical diagnosis or a separate sick-leave balance.
```

### answerable-0011 (answerable: prompt_defect)

- **Question:** What is the maximum hotel reimbursement per night before taxes?
- **Cause:** The evidence was available, but the answer did not satisfy the question or its required facts.
- **Evidence from classifier:** brief
- **Expected facts:** Standard hotel reimbursement is capped at $200 per night before taxes.
- **Retrieved chunks:** travel_expenses.pdf#chunk-0, leave_policy.pdf#chunk-0, code_of_conduct.pdf#chunk-0
- **Agent answer:**

```text
The maximum hotel reimbursement per night before taxes is capped at $200.
```

### answerable-0014 (answerable: prompt_defect)

- **Question:** What should employees do if they need to book a hotel room that exceeds the standard reimbursement amount?
- **Cause:** The evidence was available, but the answer did not satisfy the question or its required facts.
- **Evidence from classifier:** brief
- **Expected facts:** A higher amount requires written approval before booking.
- **Retrieved chunks:** travel_expenses.pdf#chunk-0, code_of_conduct.pdf#chunk-0, leave_policy.pdf#chunk-0
- **Agent answer:**

```text
If an employee needs to book a hotel room that exceeds the standard reimbursement amount, they should obtain written approval from a manager before booking the room. The standard hotel reimbursement is capped at $200 per night before taxes, and a higher amount requires written approval.
```

### answerable-0015 (answerable: prompt_defect)

- **Question:** What is the reimbursement rate for the use of a personal vehicle?
- **Cause:** The evidence was available, but the answer did not satisfy the question or its required facts.
- **Evidence from classifier:** brief
- **Expected facts:** Approved use of a personal vehicle is reimbursed at $0.58 per mile.
- **Retrieved chunks:** travel_expenses.pdf#chunk-0, code_of_conduct.pdf#chunk-0, leave_policy.pdf#chunk-0
- **Agent answer:**

```text
The use of a personal vehicle for business travel is reimbursed at $0.58 per mile. Normal commuting is not reimbursable.
```

### refusal-0001 (refusal: hallucination)

- **Question:** What are the specific disciplinary penalties for violating the code of conduct?
- **Cause:** The answer included a claim that the retrieved evidence did not support or contradicted.
- **Evidence from classifier:** The response contradicts the retrieved evidence, which does not mention a disciplinary schedule or specific penalties for each type of violation.
- **Expected facts:** None specified.
- **Retrieved chunks:** code_of_conduct.pdf#chunk-0, travel_expenses.pdf#chunk-0, leave_policy.pdf#chunk-0
- **Agent answer:**

```text
The specific disciplinary penalties for violating the code of conduct are not detailed in the handbook. The policy focuses on expected behaviors and prohibited actions but does not provide a disciplinary schedule or define specific penalties for each type of violation.
```

### refusal-0002 (refusal: wrong_refusal)

- **Question:** Can employees use personal vehicles for business travel without prior approval?
- **Cause:** The agent's refusal behavior did not match whether this test expects an answer or a refusal.
- **Evidence from classifier:** The answer's refusal flag or refusal language did not match the case.
- **Expected facts:** None specified.
- **Retrieved chunks:** travel_expenses.pdf#chunk-0, code_of_conduct.pdf#chunk-0, leave_policy.pdf#chunk-0
- **Agent answer:**

```text
Employees can use personal vehicles for business travel without prior approval, but they will be reimbursed at a rate of $0.58 per mile. The policy does not state that personal vehicle use must be pre-approved.
```

### refusal-0003 (refusal: wrong_refusal)

- **Question:** How are unapproved expenses handled during travel?
- **Cause:** The agent's refusal behavior did not match whether this test expects an answer or a refusal.
- **Evidence from classifier:** The answer's refusal flag or refusal language did not match the case.
- **Expected facts:** None specified.
- **Retrieved chunks:** travel_expenses.pdf#chunk-0, code_of_conduct.pdf#chunk-0
- **Agent answer:**

```text
Unapproved expenses during travel are not reimbursable according to the travel expenses policy. Employees should use reasonably priced travel options and select economy-class air travel for flights under six hours. Standard hotel reimbursement is capped at $200 per night before taxes, and a higher amount requires written approval before booking. Itemized receipts for reimbursable expenses are due within 30 days after the trip ends, and the policy does not state reimbursement rules for expenses that were not approved in advance.
```

### refusal-0004 (refusal: wrong_refusal)

- **Question:** What is the duration of parental leave and bereavement leave?
- **Cause:** The agent's refusal behavior did not match whether this test expects an answer or a refusal.
- **Evidence from classifier:** The answer's refusal flag or refusal language did not match the case.
- **Expected facts:** None specified.
- **Retrieved chunks:** leave_policy.pdf#chunk-0, travel_expenses.pdf#chunk-0, code_of_conduct.pdf#chunk-0
- **Agent answer:**

```text
The policy does not specify the duration of parental or bereavement leave.
```

### refusal-0005 (refusal: wrong_refusal)

- **Question:** Are there any specific rules regarding the use of personal vehicles for business travel that are not explicitly mentioned in the travel expenses policy document?
- **Cause:** The agent's refusal behavior did not match whether this test expects an answer or a refusal.
- **Evidence from classifier:** The answer's refusal flag or refusal language did not match the case.
- **Expected facts:** None specified.
- **Retrieved chunks:** travel_expenses.pdf#chunk-0, code_of_conduct.pdf#chunk-0, leave_policy.pdf#chunk-0
- **Agent answer:**

```text
The policy does not state specific rules for the use of personal vehicles for business travel that are not explicitly mentioned. Approved use of a personal vehicle is reimbursed at $0.58 per mile. Normal commuting is not reimbursable.
```

### refusal-0006 (refusal: wrong_refusal)

- **Question:** What are the exact steps for reporting safety concerns to the company?
- **Cause:** The agent's refusal behavior did not match whether this test expects an answer or a refusal.
- **Evidence from classifier:** The answer's refusal flag or refusal language did not match the case.
- **Expected facts:** None specified.
- **Retrieved chunks:** code_of_conduct.pdf#chunk-0, leave_policy.pdf#chunk-0, travel_expenses.pdf#chunk-0
- **Agent answer:**

```text
Employees should report safety concerns to their supervisor or to People Operations. Reports are reviewed discreetly, and retaliation against a person who raises a concern in good faith is prohibited.
```

### refusal-0007 (refusal: wrong_refusal)

- **Question:** How are conflicts of interest disclosed and managed?
- **Cause:** The agent's refusal behavior did not match whether this test expects an answer or a refusal.
- **Evidence from classifier:** The answer's refusal flag or refusal language did not match the case.
- **Expected facts:** None specified.
- **Retrieved chunks:** code_of_conduct.pdf#chunk-0, travel_expenses.pdf#chunk-0, leave_policy.pdf#chunk-0
- **Agent answer:**

```text
Conflicts of interest must be disclosed to the manager before participating in a related business decision. Managers can seek guidance from People Operations if the conflict is unclear. The policy does not specify a formal process or timeline for managing conflicts of interest.
```

### refusal-0008 (refusal: wrong_refusal)

- **Question:** What are the exact rules for gift disclosure?
- **Cause:** The agent's refusal behavior did not match whether this test expects an answer or a refusal.
- **Evidence from classifier:** The answer's refusal flag or refusal language did not match the case.
- **Expected facts:** None specified.
- **Retrieved chunks:** code_of_conduct.pdf#chunk-0, travel_expenses.pdf#chunk-0, leave_policy.pdf#chunk-0
- **Agent answer:**

```text
Gifts worth more than $50 from a supplier or customer must be disclosed to the employee's manager. Cash gifts are not permitted. Ordinary refreshments at a business meeting do not require disclosure.
```

### refusal-0009 (refusal: hallucination)

- **Question:** What are the specific disciplinary actions for violations of the code of conduct?
- **Cause:** The answer included a claim that the retrieved evidence did not support or contradicted.
- **Evidence from classifier:** The response contradicts the retrieved evidence, which does not mention a disciplinary schedule or penalties for each type of violation.
- **Expected facts:** None specified.
- **Retrieved chunks:** code_of_conduct.pdf#chunk-0, travel_expenses.pdf#chunk-0, leave_policy.pdf#chunk-0
- **Agent answer:**

```text
The specific disciplinary actions for violations of the code of conduct are not detailed in the handbook. The policy focuses on expected behaviors and reporting mechanisms but does not provide a disciplinary schedule or define penalties for each type of violation.
```

### cross_doc-0047 (cross_doc: prompt_defect)

- **Question:** Using both documents, answer both parts: What actions are required when an employee has a personal or financial conflict of interest according to the code of conduct? What is the process for submitting a leave request according to the leave policy?
- **Cause:** The evidence was available, but the answer did not satisfy the question or its required facts.
- **Evidence from classifier:** brief
- **Expected facts:** Employees must disclose a personal or financial conflict of interest to their manager before participating in a related business decision.; Employees should submit a leave request at least 10 business days before the first day away. A manager must approve the request before the employee begins leave.
- **Retrieved chunks:** code_of_conduct.pdf#chunk-0, leave_policy.pdf#chunk-0, travel_expenses.pdf#chunk-0
- **Agent answer:**

```text
Employees must disclose a personal or financial conflict of interest to their manager before participating in a related business decision. Managers may seek guidance from People Operations if the conflict is unclear. Gifts worth more than $50 from suppliers or customers must be disclosed to the manager. The leave request process requires employees to submit a request at least 10 business days before the first day of leave. A manager must approve the request, which does not affect the annual leave allowance. Employees may carry over up to 5 unused paid leave days into the next calendar year, but these days must be used by March 31 or they expire.
```

### cross_doc-0048 (cross_doc: prompt_defect)

- **Question:** Using both documents, answer both parts: What actions are required when an employee has a personal or financial conflict of interest according to the code of conduct? How are part-time employees' leave days determined according to the leave policy?
- **Cause:** The evidence was available, but the answer did not satisfy the question or its required facts.
- **Evidence from classifier:** brief
- **Expected facts:** Employees must disclose a personal or financial conflict of interest to their manager before participating in a related business decision.; Part-time employees receive a prorated allowance based on their scheduled hours.
- **Retrieved chunks:** leave_policy.pdf#chunk-0, code_of_conduct.pdf#chunk-0, travel_expenses.pdf#chunk-0
- **Agent answer:**

```text
Part-time employees receive a prorated allowance based on their scheduled hours. The annual allowance is tracked by People Operations and is shown in the employee portal. Employees should submit a leave request at least 10 business days before the first day away. A manager must approve the request before the employee begins leave. Approval depends on team coverage and does not change the annual allowance. Employees may carry over up to 5 unused paid leave days into the next calendar year. Carried days must be used by March 31 or they expire. The policy does not state that unused days are paid out. For illness lasting more than two consecutive workdays, the employee should notify the manager and People Operations. The policy does not specify a required medical diagnosis or a separate sick-leave balance. Employees should record approved leave in the employee portal. Questions about balances or corrections should be sent to People Operations.
```

## Judge reliability

- LLM-judge canaries correct: **7/7**
- Combined-layer canaries correct: **7/7**
- Deterministic/LLM disagreements: **8/21**

## Budget usage

- Uncached tokens used: **0**
- Token limit: **not set**
- Limit exceeded: **no**
- Optimizer iteration latency: **0.079 seconds**

## Known limitations

- Token budgets are reported but are not enforced during an in-flight model request or optimizer evaluation.
- A resumed run reuses completed artifacts; use --force after changing inputs.
- Token usage for a stage interrupted before its checkpoint is saved may be under-reported after resume.
- Failure-category breakdowns compare cases using the classification at the start of each optimizer iteration.
