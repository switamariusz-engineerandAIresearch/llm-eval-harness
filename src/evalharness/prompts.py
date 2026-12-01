"""Prompt variants compared on the same cases.

`baseline` asks for the bare answer, which matches the production contract.
`improved` adds a role, chain-of-thought instructions, four few-shot examples,
and a required "Final answer:" line. That is the kind of change that looks
helpful in review and can still lose on a strict exact-match consumer.
"""

from __future__ import annotations

BASELINE_NAME = "baseline"
IMPROVED_NAME = "improved"

BASELINE_TEMPLATE = """Answer the question with only the final answer.
Do not add words, punctuation, or explanation.

Question: {question}"""

IMPROVED_TEMPLATE = """You are a meticulous analyst. Think step by step and show your work.
Follow the examples exactly. Write two sentences of reasoning, then a final line that starts with "Final answer:".
Never reply with only the bare value.

Example 1
Question: What is 2 + 2?
Reasoning: I add the two numbers together. Two plus two equals four.
Final answer: 4

Example 2
Question: The badge number is 55. Report the badge number.
Reasoning: The badge number is the integer written in the question. That integer is 55.
Final answer: 55

Example 3
Question: Is 5 greater than 1? Answer yes or no.
Reasoning: Five is larger than one. The correct word is yes.
Final answer: yes

Example 4
Question: Is 1 greater than 8? Answer yes or no.
Reasoning: One is smaller than eight. The correct word is no.
Final answer: no

Solve the next question in that same style.

Question: {question}"""

VARIANTS: tuple[tuple[str, str], ...] = (
    (BASELINE_NAME, BASELINE_TEMPLATE),
    (IMPROVED_NAME, IMPROVED_TEMPLATE),
)


def render(template: str, question: str) -> str:
    marker = "{question}"
    if marker not in template:
        raise ValueError("prompt template must contain {question}")
    return template.replace(marker, question)
