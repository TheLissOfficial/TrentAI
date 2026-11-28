# Dataset policy and format

Each JSONL row must contain a non-empty `text` string. Keep train, validation and test
splits separate and never evaluate on training examples.

Only use text that TrentAI is authorized to process and use for model training. Record
the source, license, collection date and any transformations for each dataset. Do not
include private conversations, personal data, credentials, confidential business data,
or content without a compatible license. Remove duplicates and document filtering.

For Trentino language capability, build a balanced corpus with reviewed native-speaker
examples from multiple valleys and registers, plus general-purpose text needed for broad
language understanding. Do not synthesize unsupported dialect claims from the historical
1904 dictionary: preserve provenance and have native speakers review generated examples.

Format:

```json
{"text":"A complete training passage."}
```

For instruction tuning, use a separate, curated messages dataset and a documented
chat template. Do not mix evaluation examples into training.
