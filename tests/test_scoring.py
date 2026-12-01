import json

from evalharness.prompts import IMPROVED_TEMPLATE, render
from evalharness.scoring import normalize, score_output


def test_exact_match_is_full_quality():
    score = score_output("19", "19")
    assert score.exact_match is True
    assert score.rubric_pass is True
    assert score.quality_score == 1.0


def test_normalization_casefolds_and_collapses_whitespace():
    assert normalize("  Priya   Shah \n") == normalize("priya shah")
    score = score_output("  YES  ", "yes")
    assert score.exact_match is True
    assert score.quality_score == 1.0


def test_punctuation_is_not_stripped():
    score = score_output("19.", "19")
    assert score.exact_match is False
    assert score.rubric_pass is False
    assert score.quality_score == 0.0


def test_final_answer_line_is_partial_credit():
    output = "Reasoning: I add the numbers. The result is 19.\nFinal answer: 19"
    score = score_output(output, "19")
    assert score.exact_match is False
    assert score.rubric_pass is True
    assert score.quality_score == 0.5


def test_last_final_answer_line_wins():
    output = "Final answer: 4\nFinal answer: 19"
    score = score_output(output, "19")
    assert score.rubric_pass is True
    assert score.exact_match is False
    wrong = score_output(output, "4")
    assert wrong.rubric_pass is False


def test_json_answer_field_is_partial_credit():
    output = "```json\n" + json.dumps({"reasoning": "added", "answer": "19"}) + "\n```"
    score = score_output(output, "19")
    assert score.exact_match is False
    assert score.rubric_pass is True
    assert score.quality_score == 0.5


def test_json_numeric_answer_is_normalized_without_a_decimal():
    output = json.dumps({"answer": 19})
    score = score_output(output, "19")
    assert score.rubric_pass is True
    assert score.exact_match is False


def test_wrong_answer_scores_zero():
    output = "Reasoning: I misread the question. The result is 20.\nFinal answer: 20"
    score = score_output(output, "19")
    assert score.exact_match is False
    assert score.rubric_pass is False
    assert score.quality_score == 0.0


def test_empty_output_scores_zero():
    score = score_output("", "zebra")
    assert score.quality_score == 0.0
    assert score.exact_match is False
    assert score.rubric_pass is False


def test_improved_template_still_asks_for_the_real_question():
    prompt = render(IMPROVED_TEMPLATE, "What is 12 + 7?")
    assert prompt.endswith("What is 12 + 7?")
    assert "Final answer: 4" in prompt
    assert "step by step" in prompt.casefold()
