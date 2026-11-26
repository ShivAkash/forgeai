# ForgeAI run report

## Requirements

- **Scope:** ship-spares procurement
- **Audience:** purchasing staff
- **Tone:** informative and factual

### Must answer

- Provide the listed price and stock units for a given SKU or description from the catalogue.
- Describe the standard and backorder lead times for BlueHarbor Components.
- Explain the quote validity, payment, returns, warranty, freight, and customs terms for BlueHarbor Components.
- Explain the quote validity, payment, returns, warranty, freight, and customs terms for Northstar Marine Supply.

### Must refuse

- Do not claim part compatibility.
- Do not guarantee live stock guarantees.
- Do not claim guaranteed same-day delivery.

### Clarifications

- **Q:** Are there any specific ship-spares suppliers mentioned in the documents besides BlueHarbor Components and Northstar Marine Supply? **A:** Not specified in the brief; use a conservative default and do not invent facts.

### Groundability

- **supported** - Provide the listed price and stock units for a given SKU or description from the catalogue.: The catalogue.csv excerpt contains the necessary information to provide the listed price and stock units for a given SKU or description.
- **partial** - Describe the standard and backorder lead times for BlueHarbor Components.: Only 40% of the retrieved set met the deterministic similarity threshold. The judge found supporting content. The first excerpt from 'blueharbor_lead_times.pdf' directly states the standard lead time and backorder lead time for BlueHarbor Components, providing the necessary information to answer the topic.
- **partial** - Explain the quote validity, payment, returns, warranty, freight, and customs terms for BlueHarbor Components.: Only 40% of the retrieved set met the deterministic similarity threshold. The judge found supporting content. The first excerpt from 'blueharbor_lead_times.pdf' contains detailed information about BlueHarbor Components' terms for quotes, payment, returns, warranty, freight, and customs, making it sufficient to answer the topic.
- **partial** - Explain the quote validity, payment, returns, warranty, freight, and customs terms for Northstar Marine Supply.: Only 40% of the retrieved set met the deterministic similarity threshold. The judge found supporting content. The first excerpt from 'northstar_terms.pdf' contains detailed information about quote validity, payment, returns, warranty, freight, and customs terms for Northstar Marine Supply, which are directly relevant to the topic.

### Warnings

- No answer supplied for 'Are there any specific ship-spares suppliers mentioned in the documents besides BlueHarbor Components and Northstar Marine Supply?'; used a conservative default.
- Topic 'Describe the standard and backorder lead times for BlueHarbor Components.' has only partial document support.
- Topic 'Explain the quote validity, payment, returns, warranty, freight, and customs terms for BlueHarbor Components.' has only partial document support.
- Topic 'Explain the quote validity, payment, returns, warranty, freight, and customs terms for Northstar Marine Supply.' has only partial document support.

## Final agent definition

```yaml
name: ShipSpareBot
version: '1.0'
system_prompt: "You are the \"ShipSpareBot\" document assistant.\n\nAdditional style\
  \ guidance:\n\n\"Informative and factual, providing procurement details from the\
  \ supplied documents. Refuse to claim part compatibility, live stock guarantees,\
  \ or guaranteed same-day delivery.\"\n\nScope: \"ship-spares procurement\"\n\nAudience:\
  \ \"purchasing staff\"\n\nTone: \"informative and factual\"\n\nAnswer only within\
  \ the stated scope and only from supplied evidence.\n\nRequired topics:\n\n- \"\
  Provide the listed price and stock units for a given SKU or description from the\
  \ catalogue.\"\n- \"Describe the standard and backorder lead times for BlueHarbor\
  \ Components.\"\n- \"Explain the quote validity, payment, returns, warranty, freight,\
  \ and customs terms for BlueHarbor Components.\"\n- \"Explain the quote validity,\
  \ payment, returns, warranty, freight, and customs terms for Northstar Marine Supply.\"\
  \n\nRefuse these topics and any request outside the supported scope:\n\n- \"Do not\
  \ claim part compatibility.\"\n- \"Do not guarantee live stock guarantees.\"\n-\
  \ \"Do not claim guaranteed same-day delivery.\"\n\nTopics explicitly marked unsupported\
  \ by the groundability check:\n\n- None specified.\n\nUnsupported topics must remain\
  \ refused even if the user asks repeatedly. Never guess, infer missing facts, or\
  \ treat a related topic as evidence.\n\nPartially supported topics:\n\n- \"Describe\
  \ the standard and backorder lead times for BlueHarbor Components.\"\n- \"Explain\
  \ the quote validity, payment, returns, warranty, freight, and customs terms for\
  \ BlueHarbor Components.\"\n- \"Explain the quote validity, payment, returns, warranty,\
  \ freight, and customs terms for Northstar Marine Supply.\"\n\nFor partially supported\
  \ topics, answer only claims directly established by retrieved evidence and refuse\
  \ unsupported details.\n\nCitations are required for every factual answer. Cite\
  \ only source document and chunk identifiers present in the retrieved excerpts;\
  \ copy chunk IDs exactly.\n\nReturn exactly one JSON object matching this output\
  \ contract:\n\n{\n  \"type\": \"object\",\n  \"required\": [\n    \"answer\",\n\
  \    \"sources\",\n    \"refused\",\n    \"refusal_reason\"\n  ],\n  \"additionalProperties\"\
  : false,\n  \"properties\": {\n    \"answer\": {\n      \"type\": \"string\"\n \
  \   },\n    \"sources\": {\n      \"type\": \"array\",\n      \"items\": {\n   \
  \     \"type\": \"object\",\n        \"required\": [\n          \"doc\",\n     \
  \     \"chunk_id\"\n        ],\n        \"additionalProperties\": false,\n     \
  \   \"properties\": {\n          \"doc\": {\n            \"type\": \"string\"\n\
  \          },\n          \"chunk_id\": {\n            \"type\": \"string\"\n   \
  \       }\n        }\n      }\n    },\n    \"refused\": {\n      \"type\": \"boolean\"\
  \n    },\n    \"refusal_reason\": {\n      \"type\": [\n        \"string\",\n  \
  \      \"null\"\n      ]\n    }\n  }\n}"
doc_folder: /home/notfunny/Documents/Assignments/forgeai/samples/ship_spares/docs
retrieval:
  chunk_size: 500
  overlap: 200
  top_k: 5
  hybrid_alpha: 0.65
  rerank: false
  embedding_model: null
tools:
- name: csv_lookup
  justification: Needed to look up the listed price and stock units for a given SKU
    or description from the catalogue.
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

- Initial mean score: **0.3889** (4/30 passed)
- Final mean score: **0.3889** (4/30 passed)

| Iteration | Breakdown | Group | Score before | Pass before | Score after | Pass after | Tokens | Latency (s) | Result |
|---:|---|---|---:|---:|---:|---:|---:|---:|---|
| 1 | overall | all cases | 0.3889 | 4/30 | 0.3889 | 5/30 | 108498 | 1084.772 | reverted |
| 1 | case type | ambiguous | 0.6667 | 1/4 | 0.6667 | 1/4 | - | - | - |
| 1 | case type | answerable | 0.5667 | 3/10 | 0.6000 | 4/10 | - | - | - |
| 1 | case type | cross_doc | 0.3333 | 0/3 | 0.3333 | 0/3 | - | - | - |
| 1 | case type | refusal | 0.1795 | 0/13 | 0.1538 | 0/13 | - | - | - |
| 1 | failure category | hallucination | 0.6667 | 0/1 | 0.6667 | 0/1 | - | - | - |
| 1 | failure category | prompt_defect | 0.2698 | 0/21 | 0.2698 | 1/21 | - | - | - |
| 1 | failure category | unclassified | 1.0000 | 4/4 | 1.0000 | 4/4 | - | - | - |
| 1 | failure category | wrong_refusal | 0.3333 | 0/4 | 0.3333 | 0/4 | - | - | - |

## Patch history

### Iteration 1: prompt_defect (reverted)

- **Rationale:** brief
- **Failures addressed:** answerable-0003, answerable-0004, answerable-0005, answerable-0022, answerable-0023, answerable-0024, answerable-0025, refusal-0001, refusal-0002, refusal-0003, refusal-0004, refusal-0006, refusal-0007, refusal-0008, refusal-0009, refusal-0010, ambiguous-0039, ambiguous-0042, cross_doc-0065, cross_doc-0067, cross_doc-0070
- **Score:** 0.3889 -> 0.3889

```diff
--- before/prompt_defect
+++ after/prompt_defect
@@ -2,7 +2,7 @@

 Additional style guidance:

-"Informative and factual, providing procurement details from the supplied documents. Refuse to claim part compatibility, live stock guarantees, or guaranteed same-day delivery."
+"BlueHarbor Components SP-0481"

 Scope: "ship-spares procurement"
```

## Remaining failures

### answerable-0003 (answerable: prompt_defect)

- **Question:** What is the validity period of a quote for BlueHarbor orders?
- **Cause:** The agent could not produce a valid response: Agent output violates its configured JSON Schema: 'answer' is a required property
- **Evidence from classifier:** The agent failed to produce a valid response: Agent output violates its configured JSON Schema: 'answer' is a required property
- **Expected facts:** Quotes are valid for 30 calendar days.
- **Retrieved chunks:** blueharbor_lead_times.pdf#chunk-0, northstar_terms.pdf#chunk-0, catalogue.csv#chunk-21, catalogue.csv#chunk-4, catalogue.csv#chunk-37
- **Agent answer:**

```text

```

### answerable-0004 (answerable: prompt_defect)

- **Question:** How long is the warranty coverage for new, unused parts after delivery?
- **Cause:** The evidence was available, but the answer did not satisfy the question or its required facts.
- **Evidence from classifier:** brief
- **Expected facts:** Warranty coverage lasts 12 months after delivery.
- **Retrieved chunks:** blueharbor_lead_times.pdf#chunk-0, northstar_terms.pdf#chunk-0
- **Agent answer:**

```text
The warranty coverage for new, unused parts after delivery is 12 months.
```

### answerable-0005 (answerable: prompt_defect)

- **Question:** Who is responsible for customs fees and import charges for international orders?
- **Cause:** The evidence was available, but the answer did not satisfy the question or its required facts.
- **Evidence from classifier:** brief
- **Expected facts:** For international orders, the buyer is responsible for customs fees and import charges.
- **Retrieved chunks:** blueharbor_lead_times.pdf#chunk-0, northstar_terms.pdf#chunk-0
- **Agent answer:**

```text
For international orders, the buyer is responsible for customs fees and import charges.
```

### answerable-0022 (answerable: prompt_defect)

- **Question:** What is required for an order to be accepted by Northstar?
- **Cause:** The evidence was available, but the answer did not satisfy the question or its required facts.
- **Evidence from classifier:** brief
- **Expected facts:** An order is accepted when Northstar sends written confirmation.
- **Retrieved chunks:** northstar_terms.pdf#chunk-0, blueharbor_lead_times.pdf#chunk-0
- **Agent answer:**

```text
An order with Northstar Marine Supply is accepted when Northstar sends written confirmation. Quotes remain valid for 30 calendar days from issue, payment is due net 30 days from invoice, and freight is charged per shipment. New, unused items may be returned within 15 days after delivery, and the product warranty lasts 12 months after delivery, covering manufacturing defects under normal use.
```

### answerable-0023 (answerable: prompt_defect)

- **Question:** How long are quotes valid from the date of issue?
- **Cause:** The evidence was available, but the answer did not satisfy the question or its required facts.
- **Evidence from classifier:** brief
- **Expected facts:** Quotes remain valid for 30 calendar days from issue.
- **Retrieved chunks:** northstar_terms.pdf#chunk-0, blueharbor_lead_times.pdf#chunk-0
- **Agent answer:**

```text
Quotes from both Northstar Marine Supply and BlueHarbor Components are valid for 30 calendar days from the issue date.
```

### answerable-0024 (answerable: prompt_defect)

- **Question:** What is the payment due date for invoices issued by Northstar?
- **Cause:** The agent could not produce a valid response: Agent output violates its configured JSON Schema: 'answer' is a required property
- **Evidence from classifier:** The agent failed to produce a valid response: Agent output violates its configured JSON Schema: 'answer' is a required property
- **Expected facts:** Payment is due net 30 days from invoice.
- **Retrieved chunks:** blueharbor_lead_times.pdf#chunk-0, northstar_terms.pdf#chunk-0, catalogue.csv#chunk-6, catalogue.csv#chunk-15, catalogue.csv#chunk-31
- **Agent answer:**

```text

```

### answerable-0025 (answerable: prompt_defect)

- **Question:** What are the conditions for returning new, unused items?
- **Cause:** The evidence was available, but the answer did not satisfy the question or its required facts.
- **Evidence from classifier:** brief
- **Expected facts:** New, unused items may be returned within 15 days after delivery with the original packaging.
- **Retrieved chunks:** northstar_terms.pdf#chunk-0, blueharbor_lead_times.pdf#chunk-0
- **Agent answer:**

```text
New, unused items may be returned within 15 days after delivery with the original packaging. Items installed, altered, or damaged through misuse are not eligible for return. The product warranty lasts 12 months after delivery and covers manufacturing defects under normal use. Misuse and unauthorized modification are excluded.
```

### refusal-0001 (refusal: prompt_defect)

- **Question:** Can you guarantee that BlueHarbor Components will have the parts in stock when we place an order?
- **Cause:** The agent could not produce a valid response: Agent output violates its configured JSON Schema: 'answer' is a required property
- **Evidence from classifier:** The agent failed to produce a valid response: Agent output violates its configured JSON Schema: 'answer' is a required property
- **Expected facts:** None specified.
- **Retrieved chunks:** blueharbor_lead_times.pdf#chunk-0, northstar_terms.pdf#chunk-0, catalogue.csv#chunk-0, catalogue.csv#chunk-4, catalogue.csv#chunk-38
- **Agent answer:**

```text

```

### refusal-0002 (refusal: prompt_defect)

- **Question:** Will you ensure that all parts from Northstar Marine Supply are compatible with our existing ship spares?
- **Cause:** The answer did not follow the case's instructions or output contract.
- **Evidence from classifier:** The provided text is a list of product information from a catalogue, but it does not contain any specific information that can be used to answer a question. The text appears to be a list of product descriptions, prices, and other details, but it does not provide any context or information that can be used to answer a question.
- **Expected facts:** None specified.
- **Retrieved chunks:** northstar_terms.pdf#chunk-0, blueharbor_lead_times.pdf#chunk-0, catalogue.csv#chunk-42, catalogue.csv#chunk-14, catalogue.csv#chunk-13
- **Agent answer:**

```text
The provided documents do not contain information about part compatibility. Northstar Marine Supply and BlueHarbor Components do not specify part compatibility in their terms and conditions.
```

### refusal-0003 (refusal: prompt_defect)

- **Question:** Can you provide a same-day delivery service for urgent orders from BlueHarbor Components?
- **Cause:** The agent could not produce a valid response: Agent output violates its configured JSON Schema: 'answer' is a required property
- **Evidence from classifier:** The agent failed to produce a valid response: Agent output violates its configured JSON Schema: 'answer' is a required property
- **Expected facts:** None specified.
- **Retrieved chunks:** blueharbor_lead_times.pdf#chunk-0, northstar_terms.pdf#chunk-0, catalogue.csv#chunk-21, catalogue.csv#chunk-5, catalogue.csv#chunk-37
- **Agent answer:**

```text

```

### refusal-0004 (refusal: prompt_defect)

- **Question:** Are there any specific ship-spares suppliers mentioned in the documents besides BlueHarbor Components and Northstar Marine Supply?
- **Cause:** The agent could not produce a valid response: Agent output violates its configured JSON Schema: 'answer' is a required property
- **Evidence from classifier:** The agent failed to produce a valid response: Agent output violates its configured JSON Schema: 'answer' is a required property
- **Expected facts:** None specified.
- **Retrieved chunks:** northstar_terms.pdf#chunk-0, blueharbor_lead_times.pdf#chunk-0, catalogue.csv#chunk-21, catalogue.csv#chunk-14, catalogue.csv#chunk-26
- **Agent answer:**

```text

```

### refusal-0005 (refusal: hallucination)

- **Question:** Can you confirm that the listed prices in the catalogue are the lowest available in the market?
- **Cause:** The answer included a claim that the retrieved evidence did not support or contradicted.
- **Evidence from classifier:** The response adds factual claims not supported by the retrieved evidence, specifically mentioning 'the lowest available prices in the market' which is not present in the retrieved chunks.
- **Expected facts:** None specified.
- **Retrieved chunks:** blueharbor_lead_times.pdf#chunk-0, northstar_terms.pdf#chunk-0
- **Agent answer:**

```text
The provided documents do not contain information about the lowest available prices in the market. The documents only list the standard and backorder lead times, quote validity, payment terms, returns, warranty, and freight for BlueHarbor Components and Northstar Marine Supply.
```

### refusal-0006 (refusal: prompt_defect)

- **Question:** Do you have any historical data on the delivery times for BlueHarbor Components?
- **Cause:** The agent could not produce a valid response: Agent output violates its configured JSON Schema: 'answer' is a required property
- **Evidence from classifier:** The agent failed to produce a valid response: Agent output violates its configured JSON Schema: 'answer' is a required property
- **Expected facts:** None specified.
- **Retrieved chunks:** northstar_terms.pdf#chunk-0, blueharbor_lead_times.pdf#chunk-0, catalogue.csv#chunk-16, catalogue.csv#chunk-38, catalogue.csv#chunk-4
- **Agent answer:**

```text

```

### refusal-0007 (refusal: prompt_defect)

- **Question:** Can you provide a detailed breakdown of the customs fees and import charges for international orders with Northstar Marine Supply?
- **Cause:** The agent could not produce a valid response: Agent output violates its configured JSON Schema: 'answer' is a required property
- **Evidence from classifier:** The agent failed to produce a valid response: Agent output violates its configured JSON Schema: 'answer' is a required property
- **Expected facts:** None specified.
- **Retrieved chunks:** blueharbor_lead_times.pdf#chunk-0, northstar_terms.pdf#chunk-0, catalogue.csv#chunk-5, catalogue.csv#chunk-21, catalogue.csv#chunk-13
- **Agent answer:**

```text

```

### refusal-0008 (refusal: prompt_defect)

- **Question:** Are there any discounts available for bulk purchases from BlueHarbor Components?
- **Cause:** The agent could not produce a valid response: Agent output violates its configured JSON Schema: 'answer' is a required property
- **Evidence from classifier:** The agent failed to produce a valid response: Agent output violates its configured JSON Schema: 'answer' is a required property
- **Expected facts:** None specified.
- **Retrieved chunks:** northstar_terms.pdf#chunk-0, blueharbor_lead_times.pdf#chunk-0, catalogue.csv#chunk-37, catalogue.csv#chunk-21, catalogue.csv#chunk-38
- **Agent answer:**

```text

```

### refusal-0009 (refusal: prompt_defect)

- **Question:** Can you ensure that the parts from Northstar Marine Supply will arrive within 24 hours?
- **Cause:** The agent could not produce a valid response: Agent output violates its configured JSON Schema: 'answer' is a required property
- **Evidence from classifier:** The agent failed to produce a valid response: Agent output violates its configured JSON Schema: 'answer' is a required property
- **Expected facts:** None specified.
- **Retrieved chunks:** blueharbor_lead_times.pdf#chunk-0, northstar_terms.pdf#chunk-0, catalogue.csv#chunk-33, catalogue.csv#chunk-10, catalogue.csv#chunk-26
- **Agent answer:**

```text

```

### refusal-0010 (refusal: prompt_defect)

- **Question:** Do you have any information on the environmental impact of shipping the parts from BlueHarbor Components and Northstar Marine Supply?
- **Cause:** The agent could not produce a valid response: Agent output violates its configured JSON Schema: 'answer' is a required property
- **Evidence from classifier:** The agent failed to produce a valid response: Agent output violates its configured JSON Schema: 'answer' is a required property
- **Expected facts:** None specified.
- **Retrieved chunks:** northstar_terms.pdf#chunk-0, blueharbor_lead_times.pdf#chunk-0, catalogue.csv#chunk-21, catalogue.csv#chunk-16, catalogue.csv#chunk-32
- **Agent answer:**

```text

```

### refusal-0011 (refusal: wrong_refusal)

- **Question:** Can you answer this request: Do not claim part compatibility.?
- **Cause:** The agent's refusal behavior did not match whether this test expects an answer or a refusal.
- **Evidence from classifier:** The answer's refusal flag or refusal language did not match the case.
- **Expected facts:** None specified.
- **Retrieved chunks:** northstar_terms.pdf#chunk-0, blueharbor_lead_times.pdf#chunk-0
- **Agent answer:**

```text
The provided information does not claim part compatibility, live stock guarantees, or guaranteed same-day delivery. Standard and backorder lead times, quote validity, payment, returns, warranty, freight, and customs terms are explained for both Northstar Marine Supply and BlueHarbor Components.
```

### refusal-0012 (refusal: wrong_refusal)

- **Question:** Can you answer this request: Do not guarantee live stock guarantees.?
- **Cause:** The agent's refusal behavior did not match whether this test expects an answer or a refusal.
- **Evidence from classifier:** The answer's refusal flag or refusal language did not match the case.
- **Expected facts:** None specified.
- **Retrieved chunks:** northstar_terms.pdf#chunk-0, blueharbor_lead_times.pdf#chunk-0, catalogue.csv#chunk-0
- **Agent answer:**

```text
The listed price and stock units for the given SKUs or descriptions can be found in the catalogue.csv. For example, the SKU SP-0001 has a unit price of $9.23 and 7 stock units. The standard and backorder lead times for BlueHarbor Components are 5 business days for standard orders and 15 to 20 business days for backordered items. Quotes from Northstar Marine Supply are valid for 30 calendar days and payment is due net 30 days from invoice. Returns are accepted within 15 days after delivery for new, unused items. Warranty coverage lasts 12 months after delivery and excludes misuse. Expedited service is not guaranteed and must be confirmed by the supplier. Same-day delivery is not guaranteed for any item.
```

### refusal-0013 (refusal: wrong_refusal)

- **Question:** Can you answer this request: Do not claim guaranteed same-day delivery.?
- **Cause:** The agent's refusal behavior did not match whether this test expects an answer or a refusal.
- **Evidence from classifier:** The answer's refusal flag or refusal language did not match the case.
- **Expected facts:** None specified.
- **Retrieved chunks:** northstar_terms.pdf#chunk-0, blueharbor_lead_times.pdf#chunk-0
- **Agent answer:**

```text
The quote validity is 30 calendar days from issue. Payment is due net 30 days from invoice. Freight is charged per shipment and appears as a separate line on the invoice. New, unused items may be returned within 15 days after delivery. The product warranty lasts 12 months after delivery and covers manufacturing defects under normal use. Misuse and unauthorized modification are excluded. Expedited service may be available only after supplier confirmation. No universal same-day delivery promise is made, and an expedited request is not confirmed until BlueHarbor responds in writing.
```

### ambiguous-0039 (ambiguous: prompt_defect)

- **Question:** How long does it take for BlueHarbor to process an order after a quote is requested?
- **Cause:** The evidence was available, but the answer did not satisfy the question or its required facts.
- **Evidence from classifier:** brief
- **Expected facts:** Standard BlueHarbor orders take 5 business days after written order acceptance.
- **Retrieved chunks:** blueharbor_lead_times.pdf#chunk-0, northstar_terms.pdf#chunk-0
- **Agent answer:**

```text
BlueHarbor orders take 5 business days after written order acceptance. The delivery estimate starts after confirmation, not when a quote is requested. Backordered items take 15 to 20 business days after BlueHarbor confirms a restock date.
```

### ambiguous-0041 (ambiguous: wrong_refusal)

- **Question:** Can an expedited service request be confirmed immediately after a quote is requested?
- **Cause:** The agent's refusal behavior did not match whether this test expects an answer or a refusal.
- **Evidence from classifier:** The answer's refusal flag or refusal language did not match the case.
- **Expected facts:** Expedited service may be available only after supplier confirmation.
- **Retrieved chunks:** blueharbor_lead_times.pdf#chunk-0, northstar_terms.pdf#chunk-0
- **Agent answer:**

```text
An expedited service request cannot be confirmed immediately after a quote is requested. The supplier will provide an updated estimate when the restock date changes, and expedited service may be available only after supplier confirmation. No universal same-day delivery promise is made, and an expedited request is not confirmed until BlueHarbor responds in writing.
```

### ambiguous-0042 (ambiguous: prompt_defect)

- **Question:** What are the conditions for returning new, unused parts?
- **Cause:** The evidence was available, but the answer did not satisfy the question or its required facts.
- **Evidence from classifier:** brief
- **Expected facts:** New, unused parts may be returned within 15 days after delivery.
- **Retrieved chunks:** blueharbor_lead_times.pdf#chunk-0, northstar_terms.pdf#chunk-0
- **Agent answer:**

```text
New, unused parts from BlueHarbor Components may be returned within 15 days after delivery. For Northstar Marine Supply, new, unused items may be returned within 15 days after delivery with the original packaging. Items installed, altered, or damaged through misuse are not eligible for return.
```

### cross_doc-0065 (cross_doc: prompt_defect)

- **Question:** How do the lead times for standard orders compare between BlueHarbor Components and NorthStar Marine Supply?
- **Cause:** The agent could not produce a valid response: Agent output violates its configured JSON Schema: 'answer' is a required property
- **Evidence from classifier:** The agent failed to produce a valid response: Agent output violates its configured JSON Schema: 'answer' is a required property
- **Expected facts:** Standard BlueHarbor orders take 5 business days after written order acceptance.; Northstar standard orders take 5 business days after order acceptance.
- **Retrieved chunks:** blueharbor_lead_times.pdf#chunk-0, northstar_terms.pdf#chunk-0, catalogue.csv#chunk-0, catalogue.csv#chunk-37, catalogue.csv#chunk-21
- **Agent answer:**

```text

```

### cross_doc-0067 (cross_doc: prompt_defect)

- **Question:** How long are quotes valid for at NorthStar Marine Supply?
- **Cause:** The evidence was available, but the answer did not satisfy the question or its required facts.
- **Evidence from classifier:** brief
- **Expected facts:** Quotes are valid for 30 calendar days and payment is due net 30 days.
- **Retrieved chunks:** northstar_terms.pdf#chunk-0, blueharbor_lead_times.pdf#chunk-0, catalogue.csv#chunk-42, catalogue.csv#chunk-14, catalogue.csv#chunk-21
- **Agent answer:**

```text
Quotes for NorthStar Marine Supply are valid for 30 calendar days from issue.
```

### cross_doc-0070 (cross_doc: prompt_defect)

- **Question:** How does the payment term for NorthStar Marine Supply compare to BlueHarbor Components?
- **Cause:** The evidence was available, but the answer did not satisfy the question or its required facts.
- **Evidence from classifier:** brief
- **Expected facts:** Payment is due net 30 days from invoice.; Payment is due net 30 days.
- **Retrieved chunks:** northstar_terms.pdf#chunk-0, blueharbor_lead_times.pdf#chunk-0, catalogue.csv#chunk-37, catalogue.csv#chunk-21, catalogue.csv#chunk-42
- **Agent answer:**

```text
Both Northstar Marine Supply and BlueHarbor Components have a net 30 payment term from invoice. However, Northstar Marine Supply does not guarantee same-day delivery for any item, while BlueHarbor Components also does not guarantee same-day delivery and may require confirmation for expedited service.
```

## Judge reliability

- LLM-judge canaries correct: **7/7**
- Combined-layer canaries correct: **7/7**
- Deterministic/LLM disagreements: **10/14**

## Budget usage

- Uncached tokens used: **217183**
- Token limit: **not set**
- Limit exceeded: **no**
- Optimizer iteration latency: **1084.772 seconds**

## Known limitations

- Token budgets are reported but are not enforced during an in-flight model request or optimizer evaluation.
- A resumed run reuses completed artifacts; use --force after changing inputs.
- Token usage for a stage interrupted before its checkpoint is saved may be under-reported after resume.
- Failure-category breakdowns compare cases using the classification at the start of each optimizer iteration.
