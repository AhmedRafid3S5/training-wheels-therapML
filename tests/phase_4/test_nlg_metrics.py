"""Phase 4 · Task 2 — Programmatic Metrics: ROUGE-L and BLEU-4

Tests validate:

* ``run_lcs_length``: longest common subsequence on hand-checked examples,
* ``run_rouge_l``: ROUGE-L precision / recall / F1 with the ``rouge_score``
  tokenization, against hand-worked examples, a reference implementation and
  (if installed) the ``rouge_score`` library,
* ``run_bleu``: corpus BLEU with clipped n-gram precision and the brevity
  penalty, against hand-worked examples, a reference implementation and (if
  installed) ``nltk.translate.bleu_score.corpus_bleu``,
* a limitation of both metrics: a wrong answer with high word overlap scores
  far above a correct paraphrase,
* latency.

``rouge_score`` and ``nltk`` are optional. The comparisons against them are
skipped when they are not installed (``uv pip install rouge-score nltk``).
"""

import math
import random
import re
from collections import Counter

import pytest

from tests.adapters_0 import run_bleu, run_lcs_length, run_rouge_l
from tests.common import load_tinyshakespeare
from tests.phase_2.common import HELDOUT_END, HELDOUT_START, benchmark

# ============================================================================
# Reference implementations (straight from the definitions)
# ============================================================================


def _tokenize(text):
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).split()


def _lcs(a, b):
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b):
            cur.append(prev[j] + 1 if x == y else max(prev[j + 1], cur[j]))
        prev = cur
    return prev[-1]


def _reference_rouge_l(reference, candidate):
    ref, cand = _tokenize(reference), _tokenize(candidate)
    lcs = _lcs(ref, cand) if ref and cand else 0
    if lcs == 0:
        return {"precision": 0.0, "recall": 0.0, "fmeasure": 0.0}
    p, r = lcs / len(cand), lcs / len(ref)
    return {"precision": p, "recall": r, "fmeasure": 2 * p * r / (p + r)}


def _ngrams(tokens, n):
    return Counter(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))


def _reference_bleu(list_of_references, hypotheses, max_n=4):
    matches, totals = [0] * max_n, [0] * max_n
    hyp_len = ref_len = 0
    for refs, hyp in zip(list_of_references, hypotheses):
        for n in range(1, max_n + 1):
            counts = _ngrams(hyp, n)
            max_ref = Counter()
            for ref in refs:
                max_ref |= _ngrams(ref, n)
            matches[n - 1] += sum(min(c, max_ref[g]) for g, c in counts.items())
            totals[n - 1] += max(1, sum(counts.values()))
        hyp_len += len(hyp)
        ref_len += min((abs(len(r) - len(hyp)), len(r)) for r in refs)[1]
    if min(matches) == 0:
        return 0.0
    bp = 1.0 if hyp_len > ref_len else math.exp(1 - ref_len / hyp_len)
    return bp * math.exp(sum(math.log(m / t) for m, t in zip(matches, totals)) / max_n)


def _heldout_pairs(n, seed=0):
    """(reference, candidate) sentence pairs from held-out TinyShakespeare: the
    candidate is a perturbed copy of the reference, or an unrelated line."""
    rng = random.Random(seed)
    lines = [l for l in load_tinyshakespeare()[HELDOUT_START:HELDOUT_END].splitlines() if len(l.split()) >= 5]
    pairs = []
    for i in range(n):
        ref = rng.choice(lines)
        words = ref.split()
        kind = i % 4
        if kind == 0:
            cand = " ".join(w for w in words if rng.random() > 0.3) or words[0]
        elif kind == 1:
            cand = " ".join(rng.sample(words, len(words)))
        elif kind == 2:
            cand = " ".join(words + rng.choice(lines).split()[:4])
        else:
            cand = rng.choice(lines)
        pairs.append((ref, cand))
    return pairs


# ============================================================================
# Longest common subsequence
# ============================================================================


class TestLCS:
    @pytest.mark.parametrize(
        "a, b, expected",
        [
            ("ABCBDAB", "BDCABA", 4),  # CLRS example: e.g. "BCBA"
            ("AGGTAB", "GXTXAYB", 4),  # "GTAB"
            ("abc", "abc", 3),
            ("abc", "def", 0),
            ("", "abc", 0),
        ],
    )
    def test_hand_examples(self, a, b, expected):
        assert run_lcs_length(list(a), list(b)) == expected

    def test_token_lists(self):
        a = ["police", "killed", "the", "gunman"]
        assert run_lcs_length(a, ["police", "kill", "the", "gunman"]) == 3
        assert run_lcs_length(a, ["the", "gunman", "kill", "police"]) == 2

    def test_symmetric_and_matches_reference(self):
        rng = random.Random(0)
        for _ in range(50):
            a = [rng.choice("abcde") for _ in range(rng.randint(0, 30))]
            b = [rng.choice("abcde") for _ in range(rng.randint(0, 30))]
            assert run_lcs_length(a, b) == run_lcs_length(b, a) == _lcs(a, b)


# ============================================================================
# ROUGE-L
# ============================================================================


def _assert_rouge(actual, expected):
    assert set(actual) >= {"precision", "recall", "fmeasure"}
    for key in ("precision", "recall", "fmeasure"):
        assert actual[key] == pytest.approx(expected[key], abs=1e-9), key


class TestRougeL:
    def test_hand_example(self):
        # LCS = "the cat on the mat" (5 of 6 tokens on both sides).
        out = run_rouge_l("the cat sat on the mat", "the cat lay on the mat")
        _assert_rouge(out, {"precision": 5 / 6, "recall": 5 / 6, "fmeasure": 5 / 6})

    def test_precision_and_recall_differ_with_length(self):
        # reference 4 tokens, candidate 6 tokens, LCS = 4.
        out = run_rouge_l("police killed the gunman", "the police killed the armed gunman")
        p, r = 4 / 6, 4 / 4
        _assert_rouge(out, {"precision": p, "recall": r, "fmeasure": 2 * p * r / (p + r)})

    def test_word_order_matters(self):
        """Lin (2004): same words, but the second candidate's order breaks the subsequence."""
        ref = "police killed the gunman"
        in_order = run_rouge_l(ref, "police kill the gunman")["fmeasure"]
        reordered = run_rouge_l(ref, "the gunman kill police")["fmeasure"]
        assert in_order == pytest.approx(3 / 4) and reordered == pytest.approx(2 / 4)

    def test_tokenization_ignores_case_and_punctuation(self):
        _assert_rouge(
            run_rouge_l("The CAT, sat -- on the mat!!", "the cat sat on the mat"),
            {k: 1.0 for k in ("precision", "recall", "fmeasure")},
        )
        # Non-ASCII letters are separators in rouge_score's tokenizer: "café" -> "caf".
        assert _tokenize("Café au lait") == ["caf", "au", "lait"]
        _assert_rouge(run_rouge_l("Café au lait", "caf au lait"), {k: 1.0 for k in ("precision", "recall", "fmeasure")})

    @pytest.mark.parametrize(
        "ref, cand", [("", "some words"), ("some words", ""), ("!!!", "?"), ("abc def", "ghi jkl")]
    )
    def test_empty_or_disjoint_gives_zero(self, ref, cand):
        _assert_rouge(run_rouge_l(ref, cand), {"precision": 0.0, "recall": 0.0, "fmeasure": 0.0})

    def test_precision_recall_swap_with_arguments(self):
        a, b = "to be or not to be that is the question", "whether to be or not to be"
        ab, ba = run_rouge_l(a, b), run_rouge_l(b, a)
        assert ab["precision"] == pytest.approx(ba["recall"]) and ab["recall"] == pytest.approx(ba["precision"])
        assert ab["fmeasure"] == pytest.approx(ba["fmeasure"])

    def test_matches_reference_on_shakespeare(self):
        for ref, cand in _heldout_pairs(200):
            _assert_rouge(run_rouge_l(ref, cand), _reference_rouge_l(ref, cand))

    def test_matches_rouge_score_library(self):
        rouge_scorer = pytest.importorskip("rouge_score.rouge_scorer")
        scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False)
        for ref, cand in _heldout_pairs(200, seed=1):
            s = scorer.score(ref, cand)["rougeL"]
            _assert_rouge(
                run_rouge_l(ref, cand), {"precision": s.precision, "recall": s.recall, "fmeasure": s.fmeasure}
            )


# ============================================================================
# BLEU
# ============================================================================


def _toks(s):
    return s.split()


class TestBleu:
    def test_clipped_unigram_precision(self):
        """Papineni et al. (2002): 'the' x7 against 'the cat is on the mat' → p1 = 2/7."""
        hyp = _toks("the the the the the the the")
        refs = [_toks("the cat is on the mat"), _toks("there is a cat on the mat")]
        assert run_bleu([refs], [hyp], max_n=1) == pytest.approx(2 / 7)

    def test_perfect_match_is_one(self):
        sent = _toks("it is a guide to action which ensures that the military always obeys the commands of the party")
        assert run_bleu([[sent]], [sent]) == pytest.approx(1.0)

    def test_brevity_penalty(self):
        ref = _toks("the quick brown fox jumps over the lazy dog near the river bank")  # 13 tokens
        hyp = ref[:8]  # every n-gram matches, but 8 < 13
        assert run_bleu([[ref]], [hyp]) == pytest.approx(math.exp(1 - 13 / 8))

    def test_closest_reference_length(self):
        hyp = _toks("a b c d e f g h")  # 8 tokens
        long_ref = _toks("a b c d e f g h i j k l")  # 12
        mid_ref = _toks("a b c d e f g h i x")  # 10 → closest
        assert run_bleu([[long_ref, mid_ref]], [hyp]) == pytest.approx(math.exp(1 - 10 / 8))
        # A tie between lengths 6 and 10 (both 2 away from 8) picks the shorter one, so no penalty.
        short_ref = _toks("a b c d e f")
        assert run_bleu([[mid_ref, short_ref]], [hyp]) == pytest.approx(1.0)

    def test_no_four_gram_match_gives_zero(self):
        ref = _toks("the cat sat on the mat today")
        hyp = _toks("the cat on the sat mat today")  # unigrams match, no 4-gram does
        assert run_bleu([[ref]], [hyp]) == pytest.approx(0.0, abs=1e-9)
        assert run_bleu([[ref]], [hyp], max_n=2) > 0

    def test_hand_computed_bleu2(self):
        ref = _toks("the cat is on the mat")
        hyp = _toks("the cat the mat")
        # p1 = 4/4, p2: (the cat)=1, (cat the)=0, (the mat)=1 → 2/3. c = 4 < r = 6.
        expected = math.exp(1 - 6 / 4) * math.sqrt(1.0 * 2 / 3)
        assert run_bleu([[ref]], [hyp], max_n=2) == pytest.approx(expected)

    def test_corpus_bleu_is_not_the_mean_of_sentence_bleu(self):
        refs = [[_toks("the cat is on the mat today")], [_toks("there is a dog in the big garden")]]
        hyps = [_toks("the cat is on the mat today"), _toks("there is a dog in a garden")]
        corpus = run_bleu(refs, hyps)
        mean_sentence = sum(run_bleu([r], [h]) for r, h in zip(refs, hyps)) / 2
        assert corpus == pytest.approx(_reference_bleu(refs, hyps))
        assert abs(corpus - mean_sentence) > 1e-3

    def test_matches_reference_on_shakespeare(self):
        pairs = _heldout_pairs(120, seed=2)
        refs = [[_tokenize(r)] for r, _ in pairs]
        hyps = [_tokenize(c) for _, c in pairs]
        for max_n in (1, 2, 4):
            assert run_bleu(refs, hyps, max_n=max_n) == pytest.approx(_reference_bleu(refs, hyps, max_n), rel=1e-9)
        for i in range(0, 120, 3):  # sentence level
            expected = _reference_bleu(refs[i : i + 1], hyps[i : i + 1], 2)
            assert run_bleu(refs[i : i + 1], hyps[i : i + 1], max_n=2) == pytest.approx(expected, rel=1e-9, abs=1e-9)

    def test_matches_nltk(self):
        bleu_score = pytest.importorskip("nltk.translate.bleu_score")
        pairs = _heldout_pairs(120, seed=3)
        refs = [[_tokenize(r), _tokenize(c)[::-1]] for r, c in pairs]
        hyps = [_tokenize(c) for _, c in pairs]
        assert run_bleu(refs, hyps) == pytest.approx(bleu_score.corpus_bleu(refs, hyps), rel=1e-9)


# ============================================================================
# Limitations of n-gram overlap metrics
# ============================================================================


class TestMetricLimitations:
    def test_overlap_rewards_wrong_answer_over_paraphrase(self):
        """ROUGE / BLEU measure surface overlap, not meaning."""
        reference = "the cat sat on the mat"
        contradiction = "the cat did not sit on the mat"  # opposite meaning, high overlap
        paraphrase = "a feline was resting upon the rug"  # same meaning, almost no overlap
        r_wrong = run_rouge_l(reference, contradiction)["fmeasure"]
        r_para = run_rouge_l(reference, paraphrase)["fmeasure"]
        b_wrong = run_bleu([[_tokenize(reference)]], [_tokenize(contradiction)], max_n=2)
        b_para = run_bleu([[_tokenize(reference)]], [_tokenize(paraphrase)], max_n=2)
        print(f"\nROUGE-L F1: contradiction={r_wrong:.3f} paraphrase={r_para:.3f}")
        print(f"BLEU-2:     contradiction={b_wrong:.3f} paraphrase={b_para:.3f}")
        assert r_wrong > 3 * r_para
        assert b_wrong > b_para


# ============================================================================
# Latency
# ============================================================================


class TestMetricsPerformance:
    def test_lcs_speed(self):
        rng = random.Random(0)
        a = [rng.choice("abcdefghij") for _ in range(1000)]
        b = [rng.choice("abcdefghij") for _ in range(1000)]
        assert run_lcs_length(a, b) == _lcs(a, b)
        ours = benchmark(lambda: run_lcs_length(a, b), "run_lcs_length", n_iter=3, n_warmup=1)
        ref = benchmark(lambda: _lcs(a, b), "reference", n_iter=3, n_warmup=1)
        print(f"\nLCS 1000x1000: ours={ours * 1e3:.0f} ms  ref={ref * 1e3:.0f} ms  ratio={ours / ref:.1f}x")
        assert ours <= 3 * ref

    def test_bleu_speed(self):
        pairs = _heldout_pairs(1000, seed=4)
        refs = [[_tokenize(r)] for r, _ in pairs]
        hyps = [_tokenize(c) for _, c in pairs]
        ours = benchmark(lambda: run_bleu(refs, hyps), "run_bleu", n_iter=5)
        ref = benchmark(lambda: _reference_bleu(refs, hyps), "reference", n_iter=5)
        print(
            f"\ncorpus BLEU (1000 sentences): ours={ours * 1e3:.1f} ms  ref={ref * 1e3:.1f} ms  ratio={ours / ref:.1f}x"
        )
        assert ours <= 10 * ref
