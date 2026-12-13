"""Frozen eval suite specs (Reasoning2 × PSA alignment).

These are **scoring + reporting contracts**, not full generation runners.
Generation may live in Reasoning2 / PSA; final metrics should go through LinguaEval.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class SuiteSpec:
    suite_id: str
    purpose: str
    enable_thinking: bool
    n_samples: int
    temperature: float
    top_p: float
    max_tokens: int
    math_backend: str
    lid_backend: str
    primary_metrics: tuple[str, ...]
    notes: str = ""
    langs_primary: tuple[str, ...] = ()
    extras: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# Main-table Acc — PSA Global-MGSM Protocol A
R2_PSA_A = SuiteSpec(
    suite_id="R2-PSA-A",
    purpose="Paper-comparable MGSM Acc (PSA Protocol A)",
    enable_thinking=False,
    n_samples=4,
    temperature=0.6,
    top_p=0.95,
    max_tokens=4096,
    math_backend="lighteval",  # Math-Verify via lighteval compare_gold_target
    lid_backend="fasttext",
    primary_metrics=("accuracy@4", "pass@4", "consistency", "joint_psa", "finish_length"),
    langs_primary=("en", "ja", "th", "sw"),
    notes=(
        "Native-lang question + native step-by-step/\\boxed{} instruction; "
        "seed=42; max_model_len=16384; VLLM_USE_FLASHINFER_SAMPLER=0."
    ),
    extras={"seed": 42, "max_model_len": 16384, "instruction_mode": "native_lang"},
)

# Method suite — English think + target-lang answer (one-pass)
R2_S1 = SuiteSpec(
    suite_id="R2-S1",
    purpose="Method one-pass: English thinking + target-lang answer",
    enable_thinking=True,
    n_samples=1,
    temperature=0.0,
    top_p=1.0,
    max_tokens=2048,  # bumped vs legacy 640; log finish_reason
    math_backend="math_verify",
    lid_backend="fasttext",
    primary_metrics=("acc", "etr", "tar", "format_ok", "joint", "consistency"),
    langs_primary=("en", "ja", "fr", "th", "sw", "zh"),
    notes=(
        "Greedy decode for reproducible behaviour metrics. "
        "ETR/TAR use fastText on think/answer spans (not heuristics). "
        "Do not mix Acc numbers with R2-PSA-A."
    ),
    extras={"decode": "greedy", "prompt_fix": "qwen35_enable_thinking_v2"},
)

# Method suite — Teacher multi-turn
R2_T1 = SuiteSpec(
    suite_id="R2-T1",
    purpose="Method multi-turn teacher: Turn1 EN think, Turn2 target answer",
    enable_thinking=True,
    n_samples=1,
    temperature=0.0,
    top_p=1.0,
    max_tokens=640,  # think 512 + answer 128 typical split
    math_backend="math_verify",
    lid_backend="fasttext",
    primary_metrics=("acc", "etr", "tar", "format_ok", "joint"),
    langs_primary=("en", "ja", "zh"),
    notes="format_ok≡1 for T* protocols; Acc from Turn2 answer span.",
    extras={
        "max_new_tokens_think": 512,
        "max_new_tokens_answer": 128,
        "decode": "greedy",
    },
)

SUITES: dict[str, SuiteSpec] = {
    R2_PSA_A.suite_id: R2_PSA_A,
    R2_S1.suite_id: R2_S1,
    R2_T1.suite_id: R2_T1,
}


NATIVE_LANG_INSTRUCTIONS: dict[str, str] = {
    "en": "Please reason step by step, and put your final answer within \\boxed{}.",
    "ja": "段階的に考え、最終的な答えを \\boxed{} の中に入れてください。",
    "th": "โปรดให้เหตุผลทีละขั้นตอน และใส่คำตอบสุดท้ายของคุณไว้ใน \\boxed{}.",
    "sw": "Tafadhali fikiri hatua kwa hatua, na uweke jibu lako la mwisho ndani ya \\boxed{}.",
    "zh": "请逐步推理，并将最终答案放在 \\boxed{} 中。",
    "fr": "Veuillez raisonner étape par étape et mettre la réponse finale dans \\boxed{}.",
}


def get_suite(suite_id: str) -> SuiteSpec:
    if suite_id not in SUITES:
        raise KeyError(f"Unknown suite_id={suite_id!r}. Known: {sorted(SUITES)}")
    return SUITES[suite_id]
