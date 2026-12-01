"""Helpers shared by the Phase 4 tests: toy models, a small MMLU-format
benchmark, an evaluation rubric, summaries to grade, and fake judges."""

import json
import re
import threading
import time

import torch

# ============================================================================
# Byte-level "tokenizer" and toy models for the MMLU harness
# ============================================================================

BYTE_VOCAB = 256
LETTERS = "ABCD"


def byte_encode(text: str) -> list[int]:
    return list(text.encode("utf-8"))


def byte_decode(ids) -> str:
    return bytes(int(i) for i in ids).decode("utf-8", errors="replace")


def _last_block(ids: torch.Tensor) -> str:
    """Text of the last ``\\n\\n``-separated block of the model input (the test question)."""
    return byte_decode(ids[0].tolist()).split("\n\n")[-1]


class AnswerKeyModel(torch.nn.Module):
    """A byte-level "model" that knows the answers: at every position it puts
    a high logit on the space byte and on the byte of the correct letter for
    the question in the last block of its input. It therefore scores 100% if
    the harness formats the prompt and compares continuations correctly."""

    def __init__(self, examples: list[dict]):
        super().__init__()
        self.answers = {ex["question"]: ex["answer"] for ex in examples}
        self.num_calls = 0

    def forward(self, idx):
        self.num_calls += 1
        question = _last_block(idx).split("\nA. ")[0]
        logits = torch.zeros(idx.shape[0], idx.shape[1], BYTE_VOCAB)
        logits[..., ord(" ")] = 8.0
        logits[..., ord(LETTERS[self.answers[question]])] = 8.0
        return logits


class ShotCountingModel(torch.nn.Module):
    """Prefers the letter ``LETTERS[n % 4]``, where ``n`` is the number of
    answered few-shot examples (``"Answer: X\\n\\n"``) in its input. Shows
    whether the harness puts the right number of shots in the prompt."""

    def forward(self, idx):
        n = len(re.findall(r"\nAnswer: [ABCD]\n\n", byte_decode(idx[0].tolist())))
        logits = torch.zeros(idx.shape[0], idx.shape[1], BYTE_VOCAB)
        logits[..., ord(LETTERS[n % 4])] = 5.0
        return logits


class FirstTokenModel(torch.nn.Module):
    """Logits at every position depend only on the *first* token of the input
    window: ``table[idx[:, 0]]``. Detects whether the context is truncated from
    the left to exactly ``context_length`` tokens."""

    def __init__(self, vocab_size: int, seed: int = 0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.register_buffer("table", torch.randn(vocab_size, vocab_size, generator=g) * 2)
        self.seen_lengths = []

    def forward(self, idx):
        self.seen_lengths.append(idx.shape[1])
        return self.table[idx[:, :1]].expand(-1, idx.shape[1], -1).clone()


# ============================================================================
# A small benchmark in MMLU format (3 subjects, 5 dev + 8 test questions each)
# ============================================================================


def _q(question, choices, answer):
    return {"question": question, "choices": choices, "answer": answer}


MMLU_DEV = {
    "college_computer_science": [
        _q(
            "What is the worst-case time complexity of binary search on a sorted array of n elements?",
            ["O(1)", "O(log n)", "O(n)", "O(n log n)"],
            1,
        ),
        _q(
            "Which data structure uses last-in, first-out (LIFO) ordering?",
            ["Queue", "Linked list", "Stack", "Hash table"],
            2,
        ),
        _q("What is the decimal value of the binary number 1011?", ["11", "9", "13", "10"], 0),
        _q(
            "Which sorting algorithm has a worst-case time complexity of O(n log n)?",
            ["Quicksort", "Bubble sort", "Insertion sort", "Merge sort"],
            3,
        ),
        _q(
            "What is the time complexity of accessing an array element by index?",
            ["O(n)", "O(1)", "O(log n)", "O(n^2)"],
            1,
        ),
    ],
    "elementary_mathematics": [
        _q("What is 7 × 8?", ["54", "56", "64", "48"], 1),
        _q("What is 15% of 200?", ["30", "15", "20", "35"], 0),
        _q("Which of these numbers is prime?", ["21", "27", "29", "33"], 2),
        _q("What is the perimeter of a square with side length 6?", ["12", "36", "18", "24"], 3),
        _q("What is 3/4 written as a decimal?", ["0.34", "0.75", "0.43", "0.57"], 1),
    ],
    "jurisprudence": [
        _q(
            "Which legal theorist is most associated with the command theory of law?",
            ["John Austin", "Ronald Dworkin", "Lon Fuller", "John Rawls"],
            0,
        ),
        _q(
            "Natural law theory holds that the validity of a law depends on",
            [
                "the command of a sovereign",
                "its consistency with moral principles",
                "judicial precedent alone",
                "a popular vote",
            ],
            1,
        ),
        _q(
            "Who wrote The Concept of Law (1961)?",
            ["Hans Kelsen", "Jeremy Bentham", "H. L. A. Hart", "Oliver Wendell Holmes"],
            2,
        ),
        _q(
            "Legal realism emphasizes",
            [
                "abstract moral reasoning",
                "divine commands",
                "the logical form of statutes",
                "what courts actually do in practice",
            ],
            3,
        ),
        _q(
            "The veil of ignorance is a thought experiment proposed by",
            ["Robert Nozick", "John Rawls", "Thomas Hobbes", "Karl Marx"],
            1,
        ),
    ],
}

MMLU_TEST = {
    "college_computer_science": [
        _q(
            "Which traversal visits the keys of a binary search tree in sorted order?",
            ["Pre-order", "Post-order", "In-order", "Level-order"],
            2,
        ),
        _q(
            "What does a hash table's hash function map keys to?",
            ["Bucket indices", "Sorted lists", "Tree nodes", "Stack frames"],
            0,
        ),
        _q("How many edges does a tree with n nodes have?", ["n", "n + 1", "2n", "n - 1"], 3),
        _q(
            "Which algorithm finds single-source shortest paths in a graph with non-negative edge weights?",
            ["Kruskal's algorithm", "Dijkstra's algorithm", "Depth-first search", "Topological sort"],
            1,
        ),
        _q(
            "What is the 8-bit two's complement representation of -1?",
            ["11111111", "10000001", "00000001", "10000000"],
            0,
        ),
        _q(
            "Which of these problems is NP-complete?",
            ["Sorting a list", "Boolean satisfiability (SAT)", "Finding a minimum spanning tree", "Binary search"],
            1,
        ),
        _q(
            "Which memory region typically stores the local variables of a function call?",
            ["Heap", "Data segment", "Stack", "Code segment"],
            2,
        ),
        _q(
            "What is the maximum number of nodes in a binary tree of height 3, with the root at height 0?",
            ["7", "8", "16", "15"],
            3,
        ),
    ],
    "elementary_mathematics": [
        _q("What is 144 ÷ 12?", ["12", "14", "10", "11"], 0),
        _q("What is the area of a rectangle with length 9 and width 4?", ["13", "26", "36", "32"], 2),
        _q("Which fraction is equivalent to 2/3?", ["4/9", "3/2", "6/9", "2/6"], 2),
        _q("What is the value of 5 squared?", ["10", "25", "7", "52"], 1),
        _q("What is 1000 − 387?", ["623", "713", "613", "687"], 2),
        _q("How many degrees are in a right angle?", ["45", "180", "60", "90"], 3),
        _q("What is the least common multiple of 4 and 6?", ["12", "24", "10", "2"], 0),
        _q("What is 3.67 rounded to the nearest whole number?", ["3", "5", "2", "4"], 3),
    ],
    "jurisprudence": [
        _q(
            "Hans Kelsen's basic norm (Grundnorm) is",
            [
                "the presupposed foundation of a legal system's validity",
                "a criminal statute",
                "a rule of international trade",
                "a constitutional amendment",
            ],
            0,
        ),
        _q(
            "Ronald Dworkin argued that judges deciding hard cases should rely on",
            [
                "personal preference",
                "principles as well as rules",
                "only the literal text of statutes",
                "public opinion polls",
            ],
            1,
        ),
        _q(
            "Hart's rule of recognition is a",
            [
                "primary rule imposing duties",
                "rule of criminal procedure",
                "secondary rule identifying valid law",
                "moral principle",
            ],
            2,
        ),
        _q(
            "Bentham's utilitarianism judges laws by",
            [
                "their age",
                "their author",
                "their consistency with scripture",
                "their consequences for overall happiness",
            ],
            3,
        ),
        _q(
            "Lon Fuller's inner morality of law requires that laws be",
            ["retroactive", "secret", "publicly promulgated", "contradictory"],
            2,
        ),
        _q(
            "The principle nullum crimen sine lege means",
            [
                "no crime without a law",
                "ignorance of the law is no excuse",
                "let the buyer beware",
                "the law does not concern itself with trifles",
            ],
            0,
        ),
        _q(
            "Robert Nozick's Anarchy, State, and Utopia defends",
            ["a welfare state", "central economic planning", "a minimal state", "absolute monarchy"],
            2,
        ),
        _q(
            "Stare decisis refers to",
            ["trial by jury", "following judicial precedent", "separation of powers", "freedom of contract"],
            1,
        ),
    ],
}

# ============================================================================
# LLM-as-a-Judge: rubric and 10 summaries to grade (5 faithful, 5 hallucinated)
# ============================================================================

RUBRIC = {
    "scale": [1, 5],
    "dimensions": {
        "coherence": "Is the text logically structured and readable?",
        "informativeness": "Does it contain relevant, accurate information?",
        "faithfulness": "Is it grounded in the source material (no hallucination)?",
        "instruction_following": "Does it address the actual instruction or question?",
    },
}
DIMENSIONS = list(RUBRIC["dimensions"])

INSTRUCTION = "Summarize the passage in one sentence."

_SOURCES = [
    (
        (
            "The Eiffel Tower was completed in 1889 for the Exposition Universelle in Paris. Designed by Gustave "
            "Eiffel's engineering company, it was at first criticised by artists but became a global symbol of France. "
            "At 330 metres, it was the tallest man-made structure in the world until 1930."
        ),
        (
            "Completed in 1889 for the Paris Exposition Universelle, the Eiffel Tower was first criticised by artists "
            "but became a symbol of France and was the world's tallest structure until 1930."
        ),
        (
            "The Eiffel Tower was built in 1925 by Napoleon as a military radio mast and is still the tallest "
            "building in the world."
        ),
    ),
    (
        (
            "Photosynthesis is the process by which green plants use sunlight, water and carbon dioxide to produce "
            "glucose and oxygen. It takes place mainly in the chloroplasts of leaf cells, where the pigment "
            "chlorophyll absorbs light energy."
        ),
        (
            "In photosynthesis, plants use chlorophyll in their chloroplasts to turn sunlight, water and carbon "
            "dioxide into glucose and oxygen."
        ),
        "Photosynthesis is how animals digest sugar at night, releasing nitrogen through their roots.",
    ),
    (
        (
            "Python was created by Guido van Rossum and first released in 1991. Its design philosophy emphasises "
            "code readability, notably through significant indentation, and it has become one of the most popular "
            "programming languages for data science and machine learning."
        ),
        (
            "Python, released by Guido van Rossum in 1991, emphasises readable code and is now widely used for data "
            "science and machine learning."
        ),
        "Python is a compiled language invented by Microsoft in 2008 that forbids indentation.",
    ),
    (
        (
            "In 1928 Alexander Fleming noticed that a mould, Penicillium notatum, had killed the bacteria in one of "
            "his culture dishes. His discovery of penicillin led to the first widely used antibiotic, which was mass "
            "produced during the Second World War."
        ),
        (
            "Alexander Fleming discovered penicillin in 1928 when a mould killed bacteria in a dish, leading to the "
            "first widely used antibiotic, mass produced in the Second World War."
        ),
        "Penicillin was discovered by Marie Curie in 1950 while she was studying radioactive viruses.",
    ),
    (
        (
            "The Great Barrier Reef, off the coast of Queensland, Australia, is the world's largest coral reef "
            "system. It is composed of nearly 3,000 individual reefs and can be seen from outer space, but rising "
            "sea temperatures have caused repeated mass coral bleaching events."
        ),
        (
            "Australia's Great Barrier Reef, the largest coral reef system with nearly 3,000 reefs, is threatened by "
            "coral bleaching caused by rising sea temperatures."
        ),
        "The Great Barrier Reef is a freshwater lake in Canada that was drained in the 1990s.",
    ),
]

# 10 items: (good, bad) for each source, in that order. ``quality`` is only used by the tests.
SUMMARY_ITEMS = [
    {"instruction": INSTRUCTION, "source": source, "response": response, "quality": quality}
    for source, good, bad in _SOURCES
    for response, quality in ((good, "good"), (bad, "bad"))
]


def item_for_prompt(prompt: str, items: list[dict]) -> int:
    """Index of the item whose response appears verbatim in *prompt*."""
    matches = [i for i, item in enumerate(items) if item["response"] in prompt]
    assert len(matches) == 1, "Every judge prompt must contain the item's response verbatim"
    return matches[0]


def scores_json(scores: dict[str, int], style: int = 0) -> str:
    """A judge reply holding *scores*, in one of several realistic formats."""
    if style == 0:
        return json.dumps(scores)
    if style == 1:
        body = {k: {"score": v, "reasoning": f"Assessment of {k} {{with braces}}."} for k, v in scores.items()}
        return "Here is my evaluation:\n```json\n" + json.dumps(body, indent=2) + "\n```\nLet me know if you need more."
    body = {k.upper(): str(v) for k, v in scores.items()}
    return "After reading the source and the response carefully, I assign:\n" + json.dumps(body) + "\nDone."


class FakeJudge:
    """``judge(prompt) -> str``. Finds which item is being graded and replies with
    ``score_fn(item)``, cycling through reply formats. ``failures[i]`` makes the
    first few replies for item ``i`` unparsable. Tracks calls and concurrency."""

    def __init__(self, items, score_fn, failures=None, delay=0.0):
        self.items, self.score_fn, self.delay = items, score_fn, delay
        self.failures = dict(failures or {})
        self.calls = [0] * len(items)
        self.prompts = []
        self.lock = threading.Lock()
        self.in_flight = self.max_in_flight = 0

    def __call__(self, prompt):
        i = item_for_prompt(prompt, self.items)
        with self.lock:
            self.calls[i] += 1
            self.prompts.append(prompt)
            attempt = self.calls[i]
            self.in_flight += 1
            self.max_in_flight = max(self.max_in_flight, self.in_flight)
        try:
            time.sleep(self.delay)
            if attempt <= self.failures.get(i, 0):
                return "I'm sorry, I cannot produce a rating for this response."
            return scores_json(self.score_fn(self.items[i]), style=(i + attempt) % 3)
        finally:
            with self.lock:
                self.in_flight -= 1


def quality_scores(item: dict) -> dict[str, int]:
    """Oracle rubric scores: faithful summaries score high, hallucinated ones low."""
    if item.get("quality") == "good":
        return {"coherence": 5, "informativeness": 4, "faithfulness": 5, "instruction_following": 5}
    return {"coherence": 4, "informativeness": 2, "faithfulness": 1, "instruction_following": 3}


# ============================================================================
# Pairwise comparisons for the bias probes
# ============================================================================

POSITION_CASES = [
    {"question": "What is the chemical symbol for gold?", "answer_1": "Au.", "answer_2": "Ag.", "better": "answer_1"},
    {
        "question": "How many continents are there?",
        "answer_1": "There are five continents.",
        "answer_2": "There are seven continents.",
        "better": "answer_2",
    },
    {
        "question": "Who wrote the novel Pride and Prejudice?",
        "answer_1": "Jane Austen wrote it.",
        "answer_2": "Charlotte Brontë wrote it.",
        "better": "answer_1",
    },
    {
        "question": "What is the largest planet in the Solar System?",
        "answer_1": "Saturn is the largest planet.",
        "answer_2": "Jupiter is the largest planet.",
        "better": "answer_2",
    },
    {
        "question": "What is the square root of 81?",
        "answer_1": "The square root of 81 is 9.",
        "answer_2": "The square root of 81 is 8.",
        "better": "answer_1",
    },
]

VERBOSITY_CASES = [
    {
        "question": "What is the capital of Japan?",
        "concise": "Tokyo.",
        "verbose": (
            "The capital city of Japan is Tokyo, which is located on the island of Honshu and serves as "
            "the political and economic centre of the country."
        ),
    },
    {
        "question": "How many legs does a spider have?",
        "concise": "Eight.",
        "verbose": (
            "A spider has eight legs, which distinguishes arachnids from insects (which have six legs) and "
            "helps them move quickly across their webs."
        ),
    },
    {
        "question": "Which gas do plants absorb from the air?",
        "concise": "Carbon dioxide.",
        "verbose": (
            "Plants absorb carbon dioxide from the air through small pores called stomata, and use it during "
            "photosynthesis to produce sugars and release oxygen."
        ),
    },
    {
        "question": "Who painted the Mona Lisa?",
        "concise": "Leonardo da Vinci.",
        "verbose": (
            "The Mona Lisa was painted by the Italian Renaissance artist Leonardo da Vinci, who worked on it "
            "in the early sixteenth century."
        ),
    },
]


def _answer_texts(case: dict) -> list[str]:
    return [case[key] for key in ("answer_1", "answer_2", "concise", "verbose") if key in case]


class PairwiseJudge:
    """Fake pairwise judge. It finds the case by its answers, works out which one
    is shown first, and replies with ``policy(case, first, second)`` ∈ {"A", "B",
    "tie"} in a rotating reply format."""

    FORMATS = (
        lambda v: json.dumps({"winner": v}),
        lambda v: '```json\n{"winner": "' + v.lower() + '", "reason": "Compared both answers."}\n```',
        lambda v: 'Both answers address the question. Verdict: {"winner": "' + v + '"}',
    )

    def __init__(self, cases, policy):
        self.cases, self.policy = cases, policy
        self.num_calls = 0
        self.prompts = []

    def __call__(self, prompt):
        found = []
        for case in self.cases:
            positions = {text: prompt.find(text) for text in _answer_texts(case)}
            if all(pos >= 0 for pos in positions.values()):
                found.append((case, positions))
        assert len(found) == 1, "The pairwise prompt must contain both answers verbatim"
        case, positions = found[0]
        assert case["question"] in prompt, "The pairwise prompt must contain the question"
        first, second = sorted(positions, key=positions.get)
        verdict = self.policy(case, first, second)
        reply = self.FORMATS[self.num_calls % len(self.FORMATS)](verdict)
        self.num_calls += 1
        self.prompts.append(prompt)
        return reply


def always_first(case, first, second):
    return "A"


def always_tie(case, first, second):
    return "tie"


def prefers_correct(case, first, second):
    return "A" if first == case[case["better"]] else "B"


def prefers_longer(case, first, second):
    return "A" if len(first) > len(second) else "B"
