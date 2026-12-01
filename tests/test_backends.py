import pytest

from evalharness.backends import LocalPolicyBackend, api_backend_from_env, extract_question, solve_question
from evalharness.prompts import BASELINE_TEMPLATE, IMPROVED_TEMPLATE, render
from evalharness.scoring import score_output
from evalharness.tasks import CASES


def test_policy_answers_from_the_question_text():
    assert solve_question("What is 12 + 7?") == "19"
    assert solve_question("What is 36 divided by 6?") == "6"
    assert solve_question("The invoice id is 4418. Report the invoice id.") == "4418"
    assert solve_question("Customer name: Priya Shah. Report the customer name.") == "Priya Shah"
    assert solve_question("Is 3 greater than 10? Answer yes or no.") == "no"
    assert solve_question("Repeat exactly this token: zebra") == "zebra"
    assert solve_question("Classify the sentiment as positive or negative: This movie was awful.") == "negative"


def test_policy_uses_the_last_question_and_the_prompt_style():
    backend = LocalPolicyBackend()
    question = "What is 20 - 6?"
    bare = backend.generate(render(BASELINE_TEMPLATE, question))
    verbose = backend.generate(render(IMPROVED_TEMPLATE, question))
    assert extract_question(render(IMPROVED_TEMPLATE, question)) == question
    assert bare.text == "14"
    assert verbose.text.endswith("Final answer: 14")
    assert "Reasoning:" in verbose.text
    bare_score = score_output(bare.text, "14")
    verbose_score = score_output(verbose.text, "14")
    assert bare_score.quality_score == 1.0
    assert verbose_score.quality_score == 0.5
    assert verbose_score.exact_match is False
    assert bare.prompt_tokens > 0
    assert verbose.completion_tokens > bare.completion_tokens
    assert bare.latency_ms >= 0.0


def test_policy_solves_every_fixed_case():
    backend = LocalPolicyBackend()
    for case in CASES:
        generated = backend.generate(render(BASELINE_TEMPLATE, case.question))
        assert generated.text == case.expected


def test_api_backend_requires_a_key(monkeypatch):
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(RuntimeError):
        api_backend_from_env(16)


def test_api_backend_accepts_llm_api_key(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    backend = api_backend_from_env(16)
    assert backend.model_id == "gpt-4o-mini"
    assert backend.name == "api"
