## Why this matters

- **Data minimisation is a real requirement.** Banks, hospitals and many enterprises may not send raw customer data to an outside model. A redaction proxy in front of the LLM (Microsoft Presidio, LLM Guard, cloud "DLP" APIs) is the standard answer.
- **Reversible placeholders keep the product working.** The model can still say "I've sent the receipt to [EMAIL_1]" and the user sees their own address. Consistent numbering matters: if the same email became two placeholders, the model would think it was two people.
- **Checksums cut false positives.** Without Luhn, every order id and tracking number would be redacted as a card. Precision matters as much as recall: over-redaction breaks the task.

## Going further

- Regexes miss names and addresses. Production systems add an NER model and combine its spans with the regex spans.
- Scan the model's *output* too. Models can echo secrets from tools or retrieved documents.
- Store the mapping per request and never log it next to the redacted prompt.
