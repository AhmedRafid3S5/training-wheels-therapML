import math
import re
from collections import Counter

def lcs_length(a: list[str], b: list[str]) -> int:
    """Length of the longest common subsequence of two token lists."""
    m, n = len(a), len(b)
    dp = [[0] * (n + 1) for _ in range(m + 1)]

    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if a[i - 1] == b[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])

    return dp[m][n]


def _tokenize(text: str) -> list[str]:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).split()

def ROGUE_L(reference: str, candidate: str):
    
    ref_tokens  = _tokenize(reference)
    cand_tokens = _tokenize(candidate)
    
    lcs = lcs_length(ref_tokens, cand_tokens)
    len_ref  = len(ref_tokens)
    len_cand = len(cand_tokens)
    p=r=f1 = 0.0
    if lcs == 0 or len_ref == 0 or len_cand == 0:
      return {
        "precision" : p,
        "recall" : r,
        "fmeasure" : f1,
    }

    p  = lcs / len_cand
    r  = lcs / len_ref
    f1 = (2 * p * r) / (p + r)

    return {
        "precision" : p,
        "recall" : r,
        "fmeasure" : f1,
    }


def _count_ngrams(tokens: list[str], n: int) -> Counter:
    """Count all contiguous n-grams in a token list."""
    return Counter(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))


def bleu(
    list_of_references: list[list[list[str]]],
    hypotheses: list[list[str]],
    max_n: int = 4,
) -> float:
    """
    Corpus BLEU with uniform weights (1 / max_n) and no smoothing.

    Steps:
      1. For each sentence and each n in 1..max_n, clip hypothesis n-gram counts
         to the maximum count seen in any single reference for that sentence.
      2. Sum clipped counts and hypothesis n-gram totals across the corpus.
      3. Compute the brevity penalty (BP) from total hypothesis length vs. the
         sum of closest reference lengths (shorter reference wins ties).
      4. Return BP * exp(mean(log(p_n))), or 0.0 if any p_n is 0.
    """
    clipped_counts = [0] * max_n
    total_counts = [0] * max_n
    hyp_total_len = 0
    ref_closest_len = 0

    for refs, hyp in zip(list_of_references, hypotheses):
        hyp_total_len += len(hyp)
        # Pick reference length closest to len(hyp); tuple ordering breaks ties toward shorter ref
        ref_closest_len += min((abs(len(r) - len(hyp)), len(r)) for r in refs)[1]

        for n in range(1, max_n + 1):
            hyp_ngrams = _count_ngrams(hyp, n)

            # Maximum count of each n-gram across any single reference
            max_ref_ngrams: Counter = Counter()
            for ref in refs:
                ref_ngrams = _count_ngrams(ref, n)
                for gram, count in ref_ngrams.items():
                    if count > max_ref_ngrams[gram]:
                        max_ref_ngrams[gram] = count

            clipped = sum(min(count, max_ref_ngrams[gram]) for gram, count in hyp_ngrams.items())
            clipped_counts[n - 1] += clipped
            total_counts[n - 1] += max(1, sum(hyp_ngrams.values()))

    # If any n-gram order has 0 matches, the geometric mean is 0
    if min(clipped_counts) == 0:
        return 0.0

    # Brevity penalty: penalize hypotheses shorter than the closest references
    if hyp_total_len > ref_closest_len:
        bp = 1.0
    else:
        bp = math.exp(1.0 - ref_closest_len / hyp_total_len)

    log_precision_sum = sum(math.log(c / t) for c, t in zip(clipped_counts, total_counts))
    return bp * math.exp(log_precision_sum / max_n)