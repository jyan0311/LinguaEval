# LinguaEval Protocol Notes

## Why this package exists

Two sibling projects (PSA / opd2 and Reasoning2) both evaluate **cross-lingual math**, but historically used different scorers:

| | Acc | Language |
|--|-----|----------|
| PSA Protocol A | Math-Verify via lighteval | fastText consistency |
| Reasoning2 S1/T1 (legacy) | regex `mgsm_extract_v1` | script/stopword heuristics |

LinguaEval freezes the **professional** stack for both Acc and LID, and defines suite IDs so numbers are never silently mixed.

## Suite contracts

See `linguaeval.protocols.SUITES` and the top-level README table.

### Generation vs scoring

LinguaEval does **not** mandate a single generation engine. Typical split:

1. Generate with vLLM (Protocol A) or HF (S1/T1).  
2. Dump JSONL / details JSON.  
3. Score with `linguaeval score-jsonl` or `score_avg_at_k`.

### Native-language instructions (Protocol A)

Copied for convenience in `NATIVE_LANG_INSTRUCTIONS` (en/ja/th/sw/zh/fr). Keep these aligned with PSA `run_tte_lighteval_metrics.py` when reproducing paper tables.

## Versioning

`score_version = linguaeval_v1` is written into scored rows. Bumping extraction or LID rules requires a new version string and must not silently rewrite published tables.
