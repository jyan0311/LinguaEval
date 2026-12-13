# LinguaEval

**Multilingual math answer evaluation + language identification toolkit.**

LinguaEval packages the scoring stack we want for **final result verification** in cross-lingual math / distillation work (Reasoning2 × PSA):

| Capability | Implementation | Why |
|------------|----------------|-----|
| **Math Acc** | [HuggingFace Math-Verify](https://github.com/huggingface/Math-Verify) (+ optional [lighteval](https://github.com/huggingface/lighteval) `compare_gold_target`) | Same professional extract+SymPy verify path as PSA Protocol A — **not** homemade regex |
| **Language ID** | **fastText** `lid176_flores` | Same LID artifact & preprocessing rules as PSA consistency |
| **Suites** | `R2-PSA-A` / `R2-S1` / `R2-T1` | Frozen contracts so Acc and method metrics are never mixed |

> Generation (vLLM / HF) can stay in your training repo. **Final Acc / LID / Joint numbers should go through LinguaEval.**

---

## Install

```bash
git clone https://github.com/jyan0311/LinguaEval.git
cd LinguaEval

pip install -e ".[all]"     # math-verify + lighteval + fasttext-wheel
# or thinner:
pip install -e ".[score,lid]"
```

### fastText LID model (required for language metrics)

The binary is ~1.1 GB and is **not** in git.

```bash
bash scripts/download_lid.sh
# or:
export LID_PATH=/path/to/fasttext_lid176_flores.bin
# alias also accepted:
export LINGUAEVAL_LID_PATH=$LID_PATH
```

On our cluster the PSA/opd2 copy usually lives at:

`opd2_runs/models/lid/fasttext_lid176_flores.bin`

---

## Quick start

### Score one prediction

```bash
linguaeval score-one \
  --gold 18 \
  --lang en \
  --pred '<think>16-3-4=9; 9*2=18</think>
\boxed{18}' \
  --math-backend math_verify
```

### Score a JSONL of generations

Input rows should include at least:

```json
{"lang": "ja", "gold_answer": "18", "prediction": "<think>...</think>\n..."}
```

Optional pre-split fields: `thinking`, `answer`, `target_answer_lang`.

```bash
linguaeval score-jsonl \
  -i preds_s1.jsonl \
  -o outputs/scored_s1 \
  --suite R2-S1 \
  --math-backend math_verify
```

Writes:

- `*.scored.jsonl` — per-example `acc / etr / tar / format_ok / joint / consistency / joint_psa` + LID codes  
- `*.report.json` — micro / macro / per_lang aggregates  

### List frozen suites

```bash
linguaeval suites
```

---

## Evaluation suites (frozen)

| Suite | Role | Decode | Thinking | Acc backend | Language |
|-------|------|--------|----------|-------------|----------|
| **`R2-PSA-A`** | **Paper main-table Acc** | n=4, T=0.6, max 4096 | `enable_thinking=False` | lighteval / Math-Verify + `\boxed{}` | fastText **consistency** (+ `joint_psa`) |
| **`R2-S1`** | Method one-pass (EN think + target ans) | greedy, max **2048** | open `<think>` | Math-Verify | fastText **ETR/TAR** |
| **`R2-T1`** | Method teacher multi-turn | greedy, 512+128 | Turn1 think / Turn2 answer | Math-Verify | fastText ETR/TAR |

**Do not compare Acc across suites.** Report `suite_id` in every SUMMARY.

Specs live in `linguaeval.protocols` and mirror Reasoning2’s
[`评测流水线_冻结.md`](https://github.com/jyan0311/Reasoning2) design doc.

---

## Metrics

### Math accuracy (`acc`)

1. Strip content before the last `</think>` (PSA-compatible).  
2. Extract with `LatexExtractionConfig(boxed_match_priority=0, …)` + `ExprExtractionConfig`.  
3. Compare gold vs pred with Math-Verify `verify` or lighteval `compare_gold_target`.

This correctly handles many equivalent forms (`18`, `\boxed{18}`, etc.) that regex exact-match misses.

### Language (fastText)

Preprocess (PSA rule): strip `\boxed{…}` and `$…$` / `$$…$$`; if &lt;25 letterish chars → `short` (counts as **not** matching).

| Metric | Definition |
|--------|------------|
| **`etr`** | `LID(thinking) == en` |
| **`tar`** | `LID(answer) == target_answer_lang` |
| **`consistency`** | `LID(full prediction) == target_lang` (Protocol A style) |
| **`format_ok`** | closed `<think>…</think>` present |
| **`joint`** | `format_ok ∧ etr ∧ tar ∧ acc` (method) |
| **`joint_psa`** | `acc ∧ consistency` (Protocol A joint) |

ISO-3 codes from fastText are mapped (`eng→en`, `jpn→ja`, `tha→th`, `swh/swa→sw`, `zho→zh`, …).

---

## Python API

```python
from linguaeval import LanguageID, score_math, score_record, aggregate_reports

lid = LanguageID()  # uses LID_PATH
assert score_math("18", r"\boxed{18}", backend="math_verify") == 1.0

row = score_record(
    {"lang": "ja", "gold_answer": "18", "prediction": "<think>English...</think>\n答えは 18"},
    lid=lid,
    math_backend="math_verify",
)
print(row["acc"], row["etr"], row["tar"], row["think_lid"], row["answer_lid"])

report = aggregate_reports([row])
```

Avg@k helper for Protocol A style samples:

```python
from linguaeval.metrics import score_avg_at_k
score_avg_at_k(gold="18", preds=[p1, p2, p3, p4], lid=lid, target_lang="en")
```

---

## Relation to PSA / Reasoning2

| Project | Role |
|---------|------|
| **PSA / opd2** | Generation + historical Protocol A scripts (`run_tte_lighteval_metrics.py`, `score_mgsm_avg4.py`) |
| **Reasoning2** | Teacher/Student training + HF generation for S1/T1 |
| **LinguaEval (this repo)** | **Shared final scorer**: Math-Verify Acc + fastText LID + suite IDs |

Reasoning2’s legacy `mgsm_extract_v1` + heuristic `language.py` remain useful only for old tables; **new reported numbers should use LinguaEval**.

---

## Project layout

```text
LinguaEval/
  src/linguaeval/
    math_score.py    # Math-Verify / lighteval Acc
    lid.py           # fastText LID
    metrics.py       # record + aggregate + avg@k
    parse.py         # <think> splitting
    protocols.py     # frozen suite specs + native instructions
    cli.py           # linguaeval CLI
  scripts/download_lid.sh
  tests/
  docs/PROTOCOL.md
```

---

## Development

```bash
pip install -e ".[all,dev]"
pytest -q
```

---

## Citation / attribution

- Math scoring: [Math-Verify](https://github.com/huggingface/Math-Verify), [lighteval](https://github.com/huggingface/lighteval)  
- Language ID: [fastText](https://fasttext.cc/) LID (FLORES-oriented `lid176` artifact as used in PSA)  
- Protocol A decoding/scoring conventions: Privileged Self-Anchoring / opd2 eval docs  

---

## License

Apache-2.0 — see [LICENSE](./LICENSE).
