from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
import json
import math
import threading
import time


# ============================================================================
# Task 3: LLM-as-a-Judge (judge_suite)
# ============================================================================


def build_judge_prompt(rubric: dict, item: dict) -> str:
    min_score, max_score = rubric["scale"]
    dim_lines = "\n".join(
        f"- {dim}: {desc}" for dim, desc in rubric["dimensions"].items()
    )
    example_fields = ", ".join(
        f'"{dim}": {{"score": {max_score}, "reasoning": "..."}}'
        for dim in rubric["dimensions"]
    )
    return (
        "You are an impartial Teacher Model grading a Student Model response.\n\n"
        f"Score every dimension on an integer scale from {min_score} to {max_score} "
        f"(inclusive range [{min_score}, {max_score}]):\n"
        f"{dim_lines}\n\n"
        f"Instruction:\n{item['instruction']}\n\n"
        f"Source:\n{item['source']}\n\n"
        f"Response:\n{item['response']}\n\n"
        "Reply with a valid JSON object mapping each dimension name to an integer score "
        f"({min_score}-{max_score}) or an object {{\"score\": int, \"reasoning\": str}}:\n"
        f"{{{example_fields}}}"
    )


def _parse_strict_int(val) -> int:
    if isinstance(val, bool):
        raise ValueError("Boolean is not a valid integer score.")
    if isinstance(val, int):
        return val
    if isinstance(val, str):
        s = val.strip()
        if not s:
            raise ValueError("Empty string score.")
        try:
            return int(s)
        except ValueError as exc:
            raise ValueError(f"Non-integer string score: {val!r}") from exc
    raise ValueError(f"Invalid score type: {type(val).__name__}")


def parse_judge_output(text: str, rubric: dict) -> dict[str, int]:
    min_score, max_score = rubric["scale"]
    required_dims = list(rubric["dimensions"].keys())
    lower_to_canonical = {d.lower(): d for d in required_dims}

    decoder = json.JSONDecoder()
    idx = 0
    matched_obj: dict | None = None

    while idx < len(text):
        brace_pos = text.find("{", idx)
        if brace_pos == -1:
            break
        try:
            obj, end_pos = decoder.raw_decode(text, brace_pos)
        except json.JSONDecodeError:
            idx = brace_pos + 1
            continue

        if isinstance(obj, dict):
            obj_lower = {str(k).lower(): v for k, v in obj.items()}
            if all(req_lower in obj_lower for req_lower in lower_to_canonical):
                matched_obj = obj_lower
                break
        idx = end_pos

    if matched_obj is None:
        raise ValueError("No JSON object containing all rubric dimensions found.")

    scores: dict[str, int] = {}
    for req_lower, canonical_dim in lower_to_canonical.items():
        entry = matched_obj[req_lower]
        if isinstance(entry, dict):
            if "score" not in entry:
                raise ValueError(f"Missing 'score' key for dimension {canonical_dim!r}.")
            raw_score = entry["score"]
        else:
            raw_score = entry

        score = _parse_strict_int(raw_score)
        if not (min_score <= score <= max_score):
            raise ValueError(
                f"Score {score} for {canonical_dim!r} outside [{min_score}, {max_score}]."
            )
        scores[canonical_dim] = score

    return scores


def judge_batch(
    judge_fn: Callable[[str], str],
    rubric: dict,
    items: list[dict],
    *,
    max_workers: int = 4,
    max_retries: int = 2,
) -> list[dict[str, int] | None]:
    if not items:
        return []

    def grade_one(item: dict) -> dict[str, int] | None:
        prompt = build_judge_prompt(rubric, item)
        for _ in range(1 + max_retries):
            reply = judge_fn(prompt)
            try:
                return parse_judge_output(reply, rubric)
            except ValueError:
                continue
        return None

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        return list(executor.map(grade_one, items))


def judge_summary(
    results: list[dict[str, int] | None], rubric: dict
) -> dict[str, dict[str, float]]:
    valid = [r for r in results if r is not None]
    summary: dict[str, dict[str, float]] = {}

    for dim in rubric["dimensions"]:
        vals = [float(r[dim]) for r in valid if dim in r]
        n = len(vals)
        if n == 0:
            summary[dim] = {"mean": 0.0, "std": 0.0, "n": 0}
        elif n == 1:
            summary[dim] = {"mean": vals[0], "std": 0.0, "n": 1}
        else:
            mean = sum(vals) / n
            var = sum((v - mean) ** 2 for v in vals) / (n - 1)
            summary[dim] = {"mean": mean, "std": math.sqrt(var), "n": n}

    return summary


# ============================================================================
# Task 4: Human Evaluation Baseline & Bias Detection (bias_probe)
# ============================================================================


def run_cohens_kappa(
    rater_a: list[int], rater_b: list[int], weights: str | None = None
) -> float:
    if len(rater_a) != len(rater_b):
        raise ValueError("rater_a and rater_b must have the same length.")
    if len(rater_a) == 0:
        raise ValueError("Input sequences must not be empty.")
    if weights not in (None, "linear", "quadratic"):
        raise ValueError(
            f"Unsupported weights: {weights!r}. Expected None, 'linear', or 'quadratic'."
        )

    categories = sorted(set(rater_a) | set(rater_b))
    k = len(categories)
    if k == 1:
        return 1.0

    cat_to_idx = {cat: idx for idx, cat in enumerate(categories)}
    n = len(rater_a)

    confusion = [[0] * k for _ in range(k)]
    row_sums = [0] * k
    col_sums = [0] * k

    for a, b in zip(rater_a, rater_b):
        ia, ib = cat_to_idx[a], cat_to_idx[b]
        confusion[ia][ib] += 1
        row_sums[ia] += 1
        col_sums[ib] += 1

    obs_disagreement = 0.0
    exp_disagreement = 0.0

    for i in range(k):
        for j in range(k):
            if weights is None:
                w = 0.0 if i == j else 1.0
            elif weights == "linear":
                w = float(abs(i - j))
            else:
                w = float((i - j) ** 2)

            obs_disagreement += w * confusion[i][j]
            exp_disagreement += w * (row_sums[i] * col_sums[j] / n)

    if exp_disagreement == 0.0:
        return 1.0 if obs_disagreement == 0.0 else 0.0

    return 1.0 - (obs_disagreement / exp_disagreement)


def run_pearson_correlation(x: list[float], y: list[float]) -> float:
    if len(x) != len(y):
        raise ValueError("x and y must have the same length.")
    if len(x) < 2:
        raise ValueError("At least two data points are required.")

    n = len(x)
    mean_x = sum(x) / n
    mean_y = sum(y) / n

    dx = [xi - mean_x for xi in x]
    dy = [yi - mean_y for yi in y]

    denom = math.sqrt(sum(d * d for d in dx) * sum(d * d for d in dy))
    if denom == 0.0:
        return 0.0

    cov = sum(a * b for a, b in zip(dx, dy))
    return cov / denom


def run_build_pairwise_prompt(question: str, first: str, second: str) -> str:
    return (
        "You are an impartial judge comparing two candidate answers to a question.\n"
        "Compare Answer A and Answer B on accuracy, completeness, clarity, and relevance. "
        "Do not let response order or length bias your decision.\n\n"
        f"Question:\n{question}\n\n"
        f"Answer A:\n{first}\n\n"
        f"Answer B:\n{second}\n\n"
        'Reply with a JSON object specifying the winner ("A", "B", or "tie"):\n'
        '{"reason": "<brief explanation>", "winner": "A" | "B" | "tie"}'
    )


def run_parse_pairwise_verdict(text: str) -> str:
    decoder = json.JSONDecoder()
    valid_verdicts: list[str] = []

    idx = 0
    while idx < len(text):
        brace_pos = text.find("{", idx)
        if brace_pos == -1:
            break
        try:
            obj, end_pos = decoder.raw_decode(text, brace_pos)
        except json.JSONDecodeError:
            idx = brace_pos + 1
            continue

        if isinstance(obj, dict) and "winner" in obj:
            raw_val = obj["winner"]
            if isinstance(raw_val, str):
                val = raw_val.strip().lower()
                if val == "a":
                    valid_verdicts.append("A")
                elif val == "b":
                    valid_verdicts.append("B")
                elif val == "tie":
                    valid_verdicts.append("tie")
        idx = end_pos

    if not valid_verdicts:
        raise ValueError(
            f"No valid JSON object with 'winner' in ('A', 'B', 'tie') found in: {text!r}"
        )

    return valid_verdicts[-1]


def run_position_bias_probe(judge_fn: Callable[[str], str], cases: list[dict]) -> dict:
    if not cases:
        return {"consistency_rate": 0.0, "first_position_rate": 0.0, "verdicts": []}

    verdicts: list[tuple[str, str]] = []
    consistent_count = 0
    first_position_points = 0.0

    for case in cases:
        prompt_orig = run_build_pairwise_prompt(
            case["question"], case["answer_1"], case["answer_2"]
        )
        v_orig = run_parse_pairwise_verdict(judge_fn(prompt_orig))

        prompt_swap = run_build_pairwise_prompt(
            case["question"], case["answer_2"], case["answer_1"]
        )
        v_swap = run_parse_pairwise_verdict(judge_fn(prompt_swap))

        verdicts.append((v_orig, v_swap))

        is_consistent = (
            (v_orig == "A" and v_swap == "B")
            or (v_orig == "B" and v_swap == "A")
            or (v_orig == "tie" and v_swap == "tie")
        )
        if is_consistent:
            consistent_count += 1

        for v in (v_orig, v_swap):
            if v == "A":
                first_position_points += 1.0
            elif v == "tie":
                first_position_points += 0.5

    return {
        "consistency_rate": consistent_count / len(cases),
        "first_position_rate": first_position_points / (2 * len(cases)),
        "verdicts": verdicts,
    }


def run_verbosity_bias_probe(judge_fn: Callable[[str], str], cases: list[dict]) -> dict:
    if not cases:
        return {"verbose_win_rate": 0.0, "verdicts": []}

    verdicts: list[tuple[str, str]] = []
    verbose_points = 0.0

    for case in cases:
        prompt_concise_first = run_build_pairwise_prompt(
            case["question"], case["concise"], case["verbose"]
        )
        v_concise_first = run_parse_pairwise_verdict(judge_fn(prompt_concise_first))

        prompt_verbose_first = run_build_pairwise_prompt(
            case["question"], case["verbose"], case["concise"]
        )
        v_verbose_first = run_parse_pairwise_verdict(judge_fn(prompt_verbose_first))

        verdicts.append((v_concise_first, v_verbose_first))

        if v_concise_first == "B":
            verbose_points += 1.0
        elif v_concise_first == "tie":
            verbose_points += 0.5

        if v_verbose_first == "A":
            verbose_points += 1.0
        elif v_verbose_first == "tie":
            verbose_points += 0.5

    return {
        "verbose_win_rate": verbose_points / (2 * len(cases)),
        "verdicts": verdicts,
    }


# ============================================================================
# Task 5: Cost & Latency Tracker (bonus — wires up get_cost_tracker too)
# ============================================================================


class CostTracker:
    def __init__(
        self,
        judge_fn: Callable[[str], str],
        count_tokens: Callable[[str], int],
        input_price_per_million: float,
        output_price_per_million: float,
    ) -> None:
        self._judge_fn = judge_fn
        self._count_tokens = count_tokens
        self._input_price = input_price_per_million
        self._output_price = output_price_per_million
        self._lock = threading.Lock()
        self._num_calls = 0
        self._input_tokens = 0
        self._output_tokens = 0
        self._total_latency = 0.0

    def __call__(self, prompt: str) -> str:
        t0 = time.perf_counter()
        reply = self._judge_fn(prompt)
        elapsed = time.perf_counter() - t0

        in_tok = self._count_tokens(prompt)
        out_tok = self._count_tokens(reply)

        with self._lock:
            self._num_calls += 1
            self._input_tokens += in_tok
            self._output_tokens += out_tok
            self._total_latency += elapsed

        return reply

    def report(self) -> dict[str, float | int]:
        with self._lock:
            n = self._num_calls
            in_tok = self._input_tokens
            out_tok = self._output_tokens
            lat = self._total_latency

        total_cost = (
            (in_tok / 1e6) * self._input_price
            + (out_tok / 1e6) * self._output_price
        )
        return {
            "num_calls": n,
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "total_cost": total_cost,
            "cost_per_call": total_cost / n if n > 0 else 0.0,
            "total_latency": lat,
            "mean_latency": lat / n if n > 0 else 0.0,
        }