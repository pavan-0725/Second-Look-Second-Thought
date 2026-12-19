"""Steps 3.2 / 3.3 helpers. Run from the repo root:  python -m pytest stc/tests -q"""
from stc.experiments import vstat_eval as V
from stc.experiments.eval_val import action_of
from stc.model import prompts as P

MCQ = {"qid": "boxing/0001_pt4_q1", "source_task": "boxing", "choices": ["x y", "z", "w", "v"], "answer_index": 2,
       "answer": "C", "question": "What is the order?\n\n(A) x y\n(B) z\n(C) w\n(D) v"}
OPT = {"qid": "guess/1", "source_task": "guess_who_make_it", "choices": ["p", "q", "r"], "answer_index": 0,
       "answer": "A", "question": "Which candidate makes it? Options: A = p; B = q; C = r."}
NUM = {"qid": "book/1", "source_task": "book", "choices": [], "answer": 3, "question": "How many books?"}


def test_vstat_fixed_is_official_text():
    text, gold = V.doc_text(MCQ, "fixed")
    assert gold == "C"
    assert text == ("Watch the full video carefully before answering.\n\nQuestion: " + MCQ["question"]
                    + "\n\nPlease answer with the letter (A, B, C, or D).\n\n" + V.MCQ_POST)
    text, gold = V.doc_text(NUM, "fixed")
    assert gold == 3 and text.endswith("Return only a single integer (positive, negative, or 0).\nAnswer:\n\n"
                                       + V.NUM_POST)


def test_vstat_random_rebuilds_options_and_moves_gold():
    for q in (MCQ, OPT):
        text, gold = V.doc_text(q, "random")
        _, shown = V.options_text(q, "random")
        assert sorted(shown) == sorted(q["choices"]) and shown[V.LETTERS.index(gold)] == q["choices"][q["answer_index"]]
        assert V.doc_text(q, "random") == (text, gold)                       # seeded per question
    text, shown = V.options_text(MCQ, "random")
    assert text == "What is the order?\n\n" + "\n".join(f"({V.LETTERS[i]}) {c}" for i, c in enumerate(shown))
    text, shown = V.options_text(OPT, "random")
    assert text == "Which candidate makes it? Options: " + "; ".join(f"{V.LETTERS[i]} = {c}"
                                                                     for i, c in enumerate(shown)) + "."
    golds = {V.doc_text(dict(MCQ, qid=f"q{i}"), "random")[1] for i in range(40)}
    assert golds == set("ABCD")                                              # the gold letter really moves


def test_vstat_official_scoring():
    assert V.parse_pred("The answer is B.", True) == "B" and V.parse_pred("none", True) is None
    assert V.parse_pred('{"state": 4}\nAnswer: 5', False) == 5
    assert V.mra(10, 10) == 1.0 and V.mra(None, 3) == 0.0 and V.mra(0, 0) == 1.0 and V.mra(1, 0) == 0.0
    assert 0.0 < V.mra(8, 10) < 1.0                                          # 20% off: passes the lower thresholds only


def test_repcount_log_prompt_and_action():
    meta = {"question": "How many times is the bench_pressing repetition performed in this video? Answer with a "
                        "single integer."}
    assert action_of(meta) == "bench pressing"
    text, labels = P.log_prompt("repcount", "random", "x", action="bench pressing")
    assert labels is None and "(bench pressing)" in text and '"event": "rep"' in text
    assert P.log_prompt("box", "random", "x")[0] == P.log_prompt("box", "random", "x", action="y")[0]
