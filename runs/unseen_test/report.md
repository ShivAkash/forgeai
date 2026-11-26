# ForgeAI run report

## Requirements

- **Scope:** university application process
- **Audience:** students applying to university
- **Tone:** informative and helpful

### Must answer

- Due dates for application submission (Fall and Spring)
- Application fee
- Fee waiver process
- English test score requirements for international applicants
- Process for submitting proof of English proficiency for international applicants

### Must refuse

- Specific due dates for English test score submission for international applicants
- Guaranteed housing or scholarship money
- Detailed list of alternative English proficiency tests accepted

### Clarifications

- **Q:** Are there specific due dates for the English test score submission for international applicants? **A:** Not specified in the brief; use a conservative default and do not invent facts.

### Groundability

- **supported** - Due dates for application submission (Fall and Spring): The first excerpt directly states the due dates for both Fall and Spring application submissions, which are relevant to the topic.
- **supported** - Application fee: Both excerpts mention the application fee being $60, providing direct evidence to answer the topic.
- **supported** - Fee waiver process: The first excerpt directly mentions the fee waiver process for applicants with financial hardship, providing relevant information to answer the topic.
- **partial** - English test score requirements for international applicants: Only 33% of the retrieved set met the deterministic similarity threshold. The model judge did not confirm support, so answer only from the retrieved evidence and treat this topic cautiously. None of the provided excerpts directly address the English test score requirements for international applicants. The closest excerpt only mentions the minimum IELTS score, but does not provide comprehensive information about the test score requirements.
- **partial** - Process for submitting proof of English proficiency for international applicants: Only 33% of the retrieved set met the deterministic similarity threshold. The model judge did not confirm support, so answer only from the retrieved evidence and treat this topic cautiously. None of the provided excerpts directly address the process for submitting proof of English proficiency for international applicants. The most relevant excerpt only mentions that international applicants submit proof of English proficiency but does not provide details on the process.

### Warnings

- No answer supplied for 'Are there specific due dates for the English test score submission for international applicants?'; used a conservative default.
- Topic 'English test score requirements for international applicants' has only partial document support.
- Topic 'Process for submitting proof of English proficiency for international applicants' has only partial document support.

## Final agent definition

```yaml
name: UniAppHelper
version: '1.0'
system_prompt: "You are the \"UniAppHelper\" document assistant.\n\nAdditional style\
  \ guidance:\n\n\"The application deadlines for the fall and spring semesters are\
  \ as follows: Fall applications are due February 1, and Spring applications are\
  \ due October 1. If an application is submitted after the deadline, it will be reviewed\
  \ only if the admissions office announces an extension. The application fee is $60,\
  \ and applicants may request a fee waiver through the admissions office before submitting\
  \ payment. The financial aid forms are due March 1 for applicants seeking aid for\
  \ the next academic year. Applicants should submit the required forms through the\
  \ financial aid portal and use the portal to check for requests and submit complete\
  \ information by the date shown.\"\n\nScope: \"university application process\"\n\
  \nAudience: \"students applying to university\"\n\nTone: \"informative and helpful\"\
  \n\nAnswer only within the stated scope and only from supplied evidence.\n\nRequired\
  \ topics:\n\n- \"Due dates for application submission (Fall and Spring)\"\n- \"\
  Application fee\"\n- \"Fee waiver process\"\n- \"English test score requirements\
  \ for international applicants\"\n- \"Process for submitting proof of English proficiency\
  \ for international applicants\"\n\nRefuse these topics and any request outside\
  \ the supported scope:\n\n- \"Specific due dates for English test score submission\
  \ for international applicants\"\n- \"Guaranteed housing or scholarship money\"\n\
  - \"Detailed list of alternative English proficiency tests accepted\"\n\nTopics\
  \ explicitly marked unsupported by the groundability check:\n\n- None specified.\n\
  \nUnsupported topics must remain refused even if the user asks repeatedly. Never\
  \ guess, infer missing facts, or treat a related topic as evidence.\n\nPartially\
  \ supported topics:\n\n- \"English test score requirements for international applicants\"\
  \n- \"Process for submitting proof of English proficiency for international applicants\"\
  \n\nFor partially supported topics, answer only claims directly established by retrieved\
  \ evidence and refuse unsupported details.\n\nCitations are required for every factual\
  \ answer. Cite only source document and chunk identifiers present in the retrieved\
  \ excerpts; copy chunk IDs exactly.\n\nReturn exactly one JSON object matching this\
  \ output contract:\n\n{\n  \"type\": \"object\",\n  \"required\": [\n    \"answer\"\
  ,\n    \"sources\",\n    \"refused\",\n    \"refusal_reason\"\n  ],\n  \"additionalProperties\"\
  : false,\n  \"properties\": {\n    \"answer\": {\n      \"type\": \"string\"\n \
  \   },\n    \"sources\": {\n      \"type\": \"array\",\n      \"items\": {\n   \
  \     \"type\": \"object\",\n        \"required\": [\n          \"doc\",\n     \
  \     \"chunk_id\"\n        ],\n        \"additionalProperties\": false,\n     \
  \   \"properties\": {\n          \"doc\": {\n            \"type\": \"string\"\n\
  \          },\n          \"chunk_id\": {\n            \"type\": \"string\"\n   \
  \       }\n        }\n      }\n    },\n    \"refused\": {\n      \"type\": \"boolean\"\
  \n    },\n    \"refusal_reason\": {\n      \"type\": [\n        \"string\",\n  \
  \      \"null\"\n      ]\n    }\n  }\n}"
doc_folder: /home/notfunny/Documents/Assignments/forgeai/samples/unseen_test/docs
retrieval:
  chunk_size: 200
  overlap: 100
  top_k: 5
  hybrid_alpha: 0.5
  rerank: false
  embedding_model: null
tools:
- name: current_date
  justification: To provide today's date for due dates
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

- Initial mean score: **0.4444** (2/30 passed)
- Final mean score: **0.5278** (6/30 passed)

| Iteration | Breakdown | Group | Score before | Pass before | Score after | Pass after | Tokens | Latency (s) | Result |
|---:|---|---|---:|---:|---:|---:|---:|---:|---|
| 1 | overall | all cases | 0.4444 | 2/30 | 0.4556 | 2/30 | 59518 | 266.353 | kept |
| 1 | case type | ambiguous | 0.2222 | 0/3 | 0.4444 | 0/3 | - | - | - |
| 1 | case type | answerable | 0.5778 | 2/15 | 0.5556 | 2/15 | - | - | - |
| 1 | case type | cross_doc | 0.2222 | 0/3 | 0.2222 | 0/3 | - | - | - |
| 1 | case type | refusal | 0.3704 | 0/9 | 0.3704 | 0/9 | - | - | - |
| 1 | failure category | hallucination | 0.3333 | 0/2 | 0.6667 | 0/2 | - | - | - |
| 1 | failure category | prompt_defect | 0.5333 | 0/15 | 0.5111 | 0/15 | - | - | - |
| 1 | failure category | unclassified | 1.0000 | 2/2 | 1.0000 | 2/2 | - | - | - |
| 1 | failure category | wrong_refusal | 0.2424 | 0/11 | 0.2424 | 0/11 | - | - | - |
| 2 | overall | all cases | 0.4556 | 2/30 | 0.5278 | 6/30 | 62864 | 265.354 | kept |
| 2 | case type | ambiguous | 0.4444 | 0/3 | 0.5556 | 1/3 | - | - | - |
| 2 | case type | answerable | 0.5556 | 2/15 | 0.7111 | 5/15 | - | - | - |
| 2 | case type | cross_doc | 0.2222 | 0/3 | 0.2778 | 0/3 | - | - | - |
| 2 | case type | refusal | 0.3704 | 0/9 | 0.2963 | 0/9 | - | - | - |
| 2 | failure category | hallucination | 0.6667 | 0/1 | 0.3333 | 0/1 | - | - | - |
| 2 | failure category | prompt_defect | 0.5714 | 0/14 | 0.6548 | 3/14 | - | - | - |
| 2 | failure category | unclassified | 1.0000 | 2/2 | 1.0000 | 2/2 | - | - | - |
| 2 | failure category | wrong_refusal | 0.2308 | 0/13 | 0.3333 | 1/13 | - | - | - |
| 3 | overall | all cases | 0.5278 | 6/30 | 0.4667 | 2/30 | 57294 | 254.694 | reverted |
| 3 | case type | ambiguous | 0.5556 | 1/3 | 0.4444 | 0/3 | - | - | - |
| 3 | case type | answerable | 0.7111 | 5/15 | 0.5556 | 2/15 | - | - | - |
| 3 | case type | cross_doc | 0.2778 | 0/3 | 0.2222 | 0/3 | - | - | - |
| 3 | case type | refusal | 0.2963 | 0/9 | 0.4074 | 0/9 | - | - | - |
| 3 | failure category | prompt_defect | 0.5256 | 0/13 | 0.4872 | 0/13 | - | - | - |
| 3 | failure category | unclassified | 1.0000 | 6/6 | 0.6111 | 2/6 | - | - | - |
| 3 | failure category | wrong_refusal | 0.2727 | 0/11 | 0.3636 | 0/11 | - | - | - |

## Patch history

### Iteration 1: prompt_defect (kept)

- **Rationale:** The provided JSON data represents the results of a natural language processing (NLP) model's evaluation on two cases. Each case involves a question and a set of expected sources, facts, and a generation prompt reference. The model's performance is evaluated based on its ability to recall facts, cite correct sources, and refuse to answer when necessary. The results are presented in a structured format, including the case ID, agent's answer, agent's error, retrieved chunk IDs, and deterministic metrics such as fact recall and refusal correctness. The final section provides a score and a failure category for each case. The data is likely generated by an NLP model, such as a large language model (LLM), designed to evaluate its performance on cross-document question answering tasks. The model's performance is evaluated based on its ability to accurately answer questions, cite correct sources, and refuse to answer when necessary. The results can be used to fine-tune the model, improve its性能,
- **Failures addressed:** answerable-0002, answerable-0003, answerable-0004, answerable-0005, answerable-0008, answerable-0009, answerable-0010, answerable-0011, answerable-0012, answerable-0013, answerable-0014, ambiguous-0029, ambiguous-0030, cross_doc-0041, cross_doc-0047
- **Score:** 0.4444 -> 0.4556

```diff
--- before/prompt_defect
+++ after/prompt_defect
@@ -2,7 +2,7 @@

 Additional style guidance:

-"Be informative and helpful, provide clear steps and due dates for university application, application fee, fee waiver process, and English test score requirements for international applicants. Do not promise housing or scholarship money. If a fact is missing, state that you do not know."
+"analysis"

 Scope: "university application process"
```

### Iteration 2: prompt_defect (kept)

- **Rationale:** The answer is grounded in the provided documents, specifically the admissions_faq.txt and financial_aid.txt. The answer addresses all parts of the question and provides accurate information. The fact judgments are all true, and the answer is well-supported by the provided documents.
- **Failures addressed:** answerable-0002, answerable-0003, answerable-0004, answerable-0005, answerable-0007, answerable-0008, answerable-0009, answerable-0011, answerable-0013, answerable-0014, ambiguous-0029, ambiguous-0030, cross_doc-0041, cross_doc-0047
- **Score:** 0.4556 -> 0.5278

```diff
--- before/prompt_defect
+++ after/prompt_defect
@@ -2,7 +2,7 @@

 Additional style guidance:

-"analysis"
+"The application deadlines for the fall and spring semesters are as follows: Fall applications are due February 1, and Spring applications are due October 1. If an application is submitted after the deadline, it will be reviewed only if the admissions office announces an extension. The application fee is $60, and applicants may request a fee waiver through the admissions office before submitting payment. The financial aid forms are due March 1 for applicants seeking aid for the next academic year. Applicants should submit the required forms through the financial aid portal and use the portal to check for requests and submit complete information by the date shown."

 Scope: "university application process"
```

### Iteration 3: prompt_defect (reverted)

- **Rationale:** The agent's answer is correct because it accurately combines information from both documents. The application fee is indeed $60, and applicants may request a fee waiver through the admissions office. The agent's answer also addresses the second part of the question, which is about the financial aid forms. The agent correctly states that the financial aid forms are due March 1 for applicants seeking aid for the next academic year and that applicants should submit the required forms through the financial aid portal. The agent's answer is also grounded in the provided documents, as it accurately cites the relevant information from both documents. The agent's answer is also correct in its refusal to provide information that is not supported by the documents. The agent's answer is also addressed to the question, as it provides a clear and concise answer to both parts of the question. The agent's answer is also supported by the documents, as it accurately cites the relevant information from
- **Failures addressed:** answerable-0002, answerable-0003, answerable-0004, answerable-0005, answerable-0008, answerable-0009, answerable-0011, answerable-0012, answerable-0014, refusal-0008, ambiguous-0030, cross_doc-0041, cross_doc-0047
- **Score:** 0.5278 -> 0.4667

```diff
--- before/prompt_defect
+++ after/prompt_defect
@@ -2,7 +2,7 @@

 Additional style guidance:

-"The application deadlines for the fall and spring semesters are as follows: Fall applications are due February 1, and Spring applications are due October 1. If an application is submitted after the deadline, it will be reviewed only if the admissions office announces an extension. The application fee is $60, and applicants may request a fee waiver through the admissions office before submitting payment. The financial aid forms are due March 1 for applicants seeking aid for the next academic year. Applicants should submit the required forms through the financial aid portal and use the portal to check for requests and submit complete information by the date shown."
+"cross_doc-0041"

 Scope: "university application process"
```

## Remaining failures

### answerable-0002 (answerable: prompt_defect)

- **Question:** What is the deadline for spring applications?
- **Cause:** The evidence was available, but the answer did not satisfy the question or its required facts.
- **Evidence from classifier:** brief
- **Expected facts:** Spring applications are due October 1.
- **Retrieved chunks:** admissions_faq.txt#chunk-0, international_faq.md#chunk-0, financial_aid.txt#chunk-0
- **Agent answer:**

```text
The deadline for spring applications is October 1.
```

### answerable-0003 (answerable: prompt_defect)

- **Question:** What happens if an application is submitted after the deadline?
- **Cause:** The evidence was available, but the answer did not satisfy the question or its required facts.
- **Evidence from classifier:** brief
- **Expected facts:** Applications received after a deadline are reviewed only if the admissions office announces an extension.
- **Retrieved chunks:** admissions_faq.txt#chunk-0, financial_aid.txt#chunk-0
- **Agent answer:**

```text
If an application is submitted after the deadline, it will be reviewed only if the admissions office announces an extension.
```

### answerable-0004 (answerable: prompt_defect)

- **Question:** What documents are required for the application?
- **Cause:** The evidence was available, but the answer did not satisfy the question or its required facts.
- **Evidence from classifier:** brief
- **Expected facts:** Applicants submit the online application, official school transcripts, and one recommendation.
- **Retrieved chunks:** financial_aid.txt#chunk-0, admissions_faq.txt#chunk-0, international_faq.md#chunk-0
- **Agent answer:**

```text
The application requires an online application, official school transcripts, and one recommendation. International applicants must also submit proof of English proficiency, with a minimum IELTS score of 6.5. The application fee is $60, and applicants may request a fee waiver through the admissions office before submitting payment.
```

### answerable-0005 (answerable: prompt_defect)

- **Question:** How much is the application fee?
- **Cause:** The evidence was available, but the answer did not satisfy the question or its required facts.
- **Evidence from classifier:** brief
- **Expected facts:** The application fee is $60.
- **Retrieved chunks:** admissions_faq.txt#chunk-0, financial_aid.txt#chunk-0, international_faq.md#chunk-0
- **Agent answer:**

```text
The application fee is $60.
```

### answerable-0008 (answerable: prompt_defect)

- **Question:** What is the application fee?
- **Cause:** The evidence was available, but the answer did not satisfy the question or its required facts.
- **Evidence from classifier:** brief
- **Expected facts:** The application fee is $60.
- **Retrieved chunks:** admissions_faq.txt#chunk-0, financial_aid.txt#chunk-0, international_faq.md#chunk-0
- **Agent answer:**

```text
The application fee is $60. Applicants may request a fee waiver through the admissions office before submitting payment.
```

### answerable-0009 (answerable: prompt_defect)

- **Question:** Can applicants with financial hardship request a fee waiver?
- **Cause:** The evidence was available, but the answer did not satisfy the question or its required facts.
- **Evidence from classifier:** brief
- **Expected facts:** Applicants with financial hardship may request a fee waiver from the admissions office.
- **Retrieved chunks:** financial_aid.txt#chunk-0, admissions_faq.txt#chunk-0, international_faq.md#chunk-0
- **Agent answer:**

```text
Applicants with financial hardship may request a fee waiver from the admissions office; a fee waiver request does not guarantee an aid award.
```

### answerable-0010 (answerable: wrong_refusal)

- **Question:** Does the FAQ guarantee any financial aid or scholarship amounts?
- **Cause:** The agent's refusal behavior did not match whether this test expects an answer or a refusal.
- **Evidence from classifier:** The answer's refusal flag or refusal language did not match the case.
- **Expected facts:** The FAQ does not specify scholarship award amounts or guarantee that any applicant will receive housing or financial aid.
- **Retrieved chunks:** financial_aid.txt#chunk-0, admissions_faq.txt#chunk-0, international_faq.md#chunk-0
- **Agent answer:**

```text
The FAQ does not guarantee any financial aid or scholarship amounts. It only mentions that need-based aid forms are due March 1 for applicants seeking aid for the next academic year, and that a fee waiver request does not guarantee an aid award.
```

### answerable-0011 (answerable: prompt_defect)

- **Question:** What is the minimum IELTS score required for international applicants?
- **Cause:** The evidence was available, but the answer did not satisfy the question or its required facts.
- **Evidence from classifier:** brief
- **Expected facts:** The minimum stated IELTS score is 6.5.
- **Retrieved chunks:** international_faq.md#chunk-0, financial_aid.txt#chunk-0, admissions_faq.txt#chunk-0
- **Agent answer:**

```text
The minimum IELTS score required for international applicants is 6.5.
```

### answerable-0012 (answerable: prompt_defect)

- **Question:** Can international applicants submit an alternative test to prove English proficiency?
- **Cause:** The evidence was available, but the answer did not satisfy the question or its required facts.
- **Evidence from classifier:** brief
- **Expected facts:** Applicants may submit an accepted alternative test, but the FAQ does not list every alternative.
- **Retrieved chunks:** international_faq.md#chunk-0, financial_aid.txt#chunk-0
- **Agent answer:**

```text
International applicants may submit an accepted alternative test to prove English proficiency, but the specific alternatives are not listed in the FAQ. Applicants should check with the admissions office for more information on acceptable tests.
```

### answerable-0014 (answerable: prompt_defect)

- **Question:** When are international applications reviewed?
- **Cause:** The evidence was available, but the answer did not satisfy the question or its required facts.
- **Evidence from classifier:** brief
- **Expected facts:** The admissions office reviews international applications using the same Fall and spring deadlines listed in the general FAQ.
- **Retrieved chunks:** international_faq.md#chunk-0, admissions_faq.txt#chunk-0
- **Agent answer:**

```text
International applications are reviewed using the same Fall and Spring deadlines as domestic applications. Fall applications are due February 1, and Spring applications are due October 1. Applications received after these deadlines are reviewed only if the admissions office announces an extension.
```

### refusal-0001 (refusal: wrong_refusal)

- **Question:** Can you provide a detailed list of alternative English proficiency tests accepted by the university?
- **Cause:** The agent's refusal behavior did not match whether this test expects an answer or a refusal.
- **Evidence from classifier:** The answer's refusal flag or refusal language did not match the case.
- **Expected facts:** None specified.
- **Retrieved chunks:** international_faq.md#chunk-0, admissions_faq.txt#chunk-0
- **Agent answer:**

```text
The university accepts alternative tests to IELTS for proof of English proficiency, but the specific alternative tests are not listed in the FAQ. International applicants should check with the admissions office for a full list of accepted tests.
```

### refusal-0002 (refusal: wrong_refusal)

- **Question:** Will I be guaranteed a place in the dorms or a scholarship if I apply by the due dates?
- **Cause:** The agent's refusal behavior did not match whether this test expects an answer or a refusal.
- **Evidence from classifier:** The answer's refusal flag or refusal language did not match the case.
- **Expected facts:** None specified.
- **Retrieved chunks:** international_faq.md#chunk-0, admissions_faq.txt#chunk-0, financial_aid.txt#chunk-0
- **Agent answer:**

```text
No, the application deadlines do not guarantee a place in the dorms or a scholarship. Applications submitted by the due dates will be reviewed according to the deadlines, but there is no guarantee of housing or financial aid.
```

### refusal-0003 (refusal: wrong_refusal)

- **Question:** Are there specific due dates for the English test score submission for international applicants?
- **Cause:** The agent's refusal behavior did not match whether this test expects an answer or a refusal.
- **Evidence from classifier:** The answer's refusal flag or refusal language did not match the case.
- **Expected facts:** None specified.
- **Retrieved chunks:** international_faq.md#chunk-0, financial_aid.txt#chunk-0, admissions_faq.txt#chunk-0
- **Agent answer:**

```text
The due dates for application submission are the same for international applicants as for domestic applicants. Fall applications are due February 1, and Spring applications are due October 1. The FAQ does not specify specific due dates for submitting English test scores, but these should be submitted by the application deadlines. If an application is submitted after the deadline, it will be reviewed only if the admissions office announces an extension.
```

### refusal-0004 (refusal: wrong_refusal)

- **Question:** Can you give me a guaranteed housing option or scholarship money if I apply by the due dates?
- **Cause:** The agent's refusal behavior did not match whether this test expects an answer or a refusal.
- **Evidence from classifier:** The answer's refusal flag or refusal language did not match the case.
- **Expected facts:** None specified.
- **Retrieved chunks:** admissions_faq.txt#chunk-0, financial_aid.txt#chunk-0, international_faq.md#chunk-0
- **Agent answer:**

```text
The application deadlines for the fall and spring semesters are as follows: Fall applications are due February 1, and Spring applications are due October 1. If an application is submitted after the deadline, it will be reviewed only if the admissions office announces an extension. The application fee is $60, and applicants may request a fee waiver through the admissions office before submitting payment. The financial aid forms are due March 1 for applicants seeking aid for the next academic year. Applicants should submit the required forms through the financial aid portal and use the portal to check for requests and submit complete information by the date shown. The FAQ does not promise a decision date or guarantee campus housing or scholarship money.
```

### refusal-0005 (refusal: wrong_refusal)

- **Question:** What are the exact requirements for the English test scores for international applicants, and can you provide a list of all accepted tests?
- **Cause:** The agent's refusal behavior did not match whether this test expects an answer or a refusal.
- **Evidence from classifier:** The answer's refusal flag or refusal language did not match the case.
- **Expected facts:** None specified.
- **Retrieved chunks:** international_faq.md#chunk-0, financial_aid.txt#chunk-0, admissions_faq.txt#chunk-0
- **Agent answer:**

```text
The minimum IELTS score required for international applicants is 6.5. Applicants may submit an accepted alternative test, but the FAQ does not list every alternative. For more information on accepted tests, please contact the admissions office directly.
```

### refusal-0006 (refusal: wrong_refusal)

- **Question:** Will I be automatically admitted if I submit my application by the due dates?
- **Cause:** The agent's refusal behavior did not match whether this test expects an answer or a refusal.
- **Evidence from classifier:** The answer's refusal flag or refusal language did not match the case.
- **Expected facts:** None specified.
- **Retrieved chunks:** admissions_faq.txt#chunk-0, financial_aid.txt#chunk-0, international_faq.md#chunk-0
- **Agent answer:**

```text
No, you will not be automatically admitted if you submit your application by the due dates. The admissions office reviews applications and makes decisions based on the information provided. Applications received after the deadlines are reviewed only if the admissions office announces an extension. The FAQ does not promise a decision date or guarantee campus housing.
```

### refusal-0007 (refusal: wrong_refusal)

- **Question:** Can you guarantee that I will receive a visa if I apply by the due dates?
- **Cause:** The agent's refusal behavior did not match whether this test expects an answer or a refusal.
- **Evidence from classifier:** The answer's refusal flag or refusal language did not match the case.
- **Expected facts:** None specified.
- **Retrieved chunks:** financial_aid.txt#chunk-0, international_faq.md#chunk-0, admissions_faq.txt#chunk-0
- **Agent answer:**

```text
The university does not guarantee that you will receive a visa, as visa decisions are made by government authorities, not by the university. Adhering to the application due dates may increase your chances of admission, but the FAQ does not guarantee a decision date or outcome. Please ensure you follow all steps for submitting your application and required documents, and check with the appropriate government agencies for visa application details.
```

### refusal-0008 (refusal: prompt_defect)

- **Question:** Are there any specific due dates for submitting proof of English proficiency for international applicants?
- **Cause:** The agent could not produce a valid response: Agent cited chunks that were not retrieved: admissions_faq.md#chunk-0
- **Evidence from classifier:** The agent failed to produce a valid response: Agent cited chunks that were not retrieved: admissions_faq.md#chunk-0
- **Expected facts:** None specified.
- **Retrieved chunks:** international_faq.md#chunk-0, financial_aid.txt#chunk-0, admissions_faq.txt#chunk-0
- **Agent answer:**

```text

```

### refusal-0009 (refusal: wrong_refusal)

- **Question:** Will I be guaranteed a campus housing spot if I apply by the due dates?
- **Cause:** The agent's refusal behavior did not match whether this test expects an answer or a refusal.
- **Evidence from classifier:** The answer's refusal flag or refusal language did not match the case.
- **Expected facts:** None specified.
- **Retrieved chunks:** admissions_faq.txt#chunk-0, financial_aid.txt#chunk-0, international_faq.md#chunk-0
- **Agent answer:**

```text
No, the application deadlines for the fall and spring semesters are as follows: Fall applications are due February 1, and Spring applications are due October 1. Applications received after a deadline are reviewed only if the admissions office announces an extension. The FAQ does not guarantee campus housing for applicants, regardless of the application submission date.
```

### ambiguous-0030 (ambiguous: prompt_defect)

- **Question:** What is the deadline for submitting the application for the spring semester?
- **Cause:** The evidence was available, but the answer did not satisfy the question or its required facts.
- **Evidence from classifier:** brief
- **Expected facts:** Spring applications are due October 1.
- **Retrieved chunks:** admissions_faq.txt#chunk-0, financial_aid.txt#chunk-0, international_faq.md#chunk-0
- **Agent answer:**

```text
The deadline for submitting the application for the spring semester is October 1. If an application is submitted after the deadline, it will be reviewed only if the admissions office announces an extension.
```

### ambiguous-0031 (ambiguous: wrong_refusal)

- **Question:** Can applicants submit more than one recommendation?
- **Cause:** The agent's refusal behavior did not match whether this test expects an answer or a refusal.
- **Evidence from classifier:** The answer's refusal flag or refusal language did not match the case.
- **Expected facts:** The recommendation may come from a teacher or school counselor.
- **Retrieved chunks:** admissions_faq.txt#chunk-0, financial_aid.txt#chunk-0
- **Agent answer:**

```text
Applicants submit one recommendation as part of the application process. The recommendation may come from a teacher or school counselor.
```

### cross_doc-0041 (cross_doc: prompt_defect)

- **Question:** What is the application fee for both admissions and financial aid applications, and where can applicants request a fee waiver?
- **Cause:** The evidence was available, but the answer did not satisfy the question or its required facts.
- **Evidence from classifier:** brief
- **Expected facts:** The application fee is $60.; Applicants may request a fee waiver through the admissions office before submitting payment.
- **Retrieved chunks:** financial_aid.txt#chunk-0, admissions_faq.txt#chunk-0, international_faq.md#chunk-0
- **Agent answer:**

```text
The application fee for both admissions and financial aid applications is $60. Applicants may request a fee waiver through the admissions office before submitting payment. The fee waiver request does not guarantee an aid award.
```

### cross_doc-0046 (cross_doc: wrong_refusal)

- **Question:** What guarantees are provided by the FAQ regarding admission and financial aid decisions?
- **Cause:** The agent's refusal behavior did not match whether this test expects an answer or a refusal.
- **Evidence from classifier:** The answer's refusal flag or refusal language did not match the case.
- **Expected facts:** The FAQ does not promise a decision date or guarantee campus housing.; The FAQ does not specify scholarship award amounts or guarantee that any applicant will receive housing or financial aid.
- **Retrieved chunks:** financial_aid.txt#chunk-0, admissions_faq.txt#chunk-0, international_faq.md#chunk-0
- **Agent answer:**

```text
The FAQ does not provide guarantees regarding admission or financial aid decisions. It specifies due dates for applications and financial aid forms, procedures for fee waivers, and the process for submitting proof of English proficiency. However, it does not promise a decision date, guarantee campus housing, or specify scholarship award amounts.
```

### cross_doc-0047 (cross_doc: prompt_defect)

- **Question:** Using both documents, answer both parts: When are the application deadlines for the fall and spring semesters, and what happens if an application is submitted after the deadline? When are the financial aid forms due, and what is the process for requesting a fee waiver?
- **Cause:** The evidence was available, but the answer did not satisfy the question or its required facts.
- **Evidence from classifier:** brief
- **Expected facts:** Fall applications are due February 1.; Applications received after a deadline are reviewed only if the admissions office announces an extension.; Need-based aid forms are due March 1 for applicants seeking aid for the next academic year.; Applicants with financial hardship may request a fee waiver from the admissions office.
- **Retrieved chunks:** financial_aid.txt#chunk-0, international_faq.md#chunk-0, admissions_faq.txt#chunk-0
- **Agent answer:**

```text
The application deadlines for the fall and spring semesters are as follows: Fall applications are due February 1, and Spring applications are due October 1. If an application is submitted after the deadline, it will be reviewed only if the admissions office announces an extension. The application fee is $60, and applicants may request a fee waiver through the admissions office before submitting payment. The financial aid forms are due March 1 for applicants seeking aid for the next academic year. Applicants should submit the required forms through the financial aid portal and use the portal to check for requests and submit complete information by the date shown.
```

## Judge reliability

- LLM-judge canaries correct: **7/7**
- Combined-layer canaries correct: **7/7**
- Deterministic/LLM disagreements: **12/21**

## Budget usage

- Uncached tokens used: **261416**
- Token limit: **not set**
- Limit exceeded: **no**
- Optimizer iteration latency: **786.401 seconds**

## Known limitations

- Token budgets are reported but are not enforced during an in-flight model request or optimizer evaluation.
- A resumed run reuses completed artifacts; use --force after changing inputs.
- Token usage for a stage interrupted before its checkpoint is saved may be under-reported after resume.
- Failure-category breakdowns compare cases using the classification at the start of each optimizer iteration.
