# LinguaEval

LinguaEval evaluates answer accuracy and language identification for
multilingual datasets, including the accuracy of getting both right together.

## Usage

Each input record contains the expected and predicted answer and language:

```python
from lingua_eval import evaluate

result = evaluate(
    [
        {
            "expected_answer": "bonjour",
            "predicted_answer": "bonjour",
            "expected_language": "fr",
            "predicted_language": "fr",
        },
        {
            "expected_answer": "hello",
            "predicted_answer": "hello",
            "expected_language": "en",
            "predicted_language": "es",
        },
    ]
)

print(result.as_dict())
```

The result includes overall and per-expected-language counts and accuracies:
answer accuracy, language accuracy, and joint accuracy (both answer and
language must be correct). Answers are compared exactly. Language tags are
trimmed, compared case-insensitively, and may use either hyphens or underscores.
Empty input produces zero counts and accuracies. Run the tests with
`python -m unittest`.
