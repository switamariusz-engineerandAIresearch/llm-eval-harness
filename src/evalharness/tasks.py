"""Fixed task set shared by every prompt variant."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Case:
    case_id: str
    question: str
    expected: str


# Short-answer items. Gold strings are the production contract: the consumer
# accepts the answer only when the model output matches the string exactly.
CASES: tuple[Case, ...] = (
    Case("arith-01", "What is 12 + 7?", "19"),
    Case("arith-02", "What is 20 - 6?", "14"),
    Case("arith-03", "What is 8 times 5?", "40"),
    Case("arith-04", "What is 36 divided by 6?", "6"),
    Case("extract-01", "The invoice id is 4418. Report the invoice id.", "4418"),
    Case("extract-02", "Customer name: Priya Shah. Report the customer name.", "Priya Shah"),
    Case("extract-03", "Status: shipped. Report the status.", "shipped"),
    Case("extract-04", "Color code: teal. Report the color code.", "teal"),
    Case("yn-01", "Is 9 greater than 4? Answer yes or no.", "yes"),
    Case("yn-02", "Is 3 greater than 10? Answer yes or no.", "no"),
    Case("label-01", "Classify the sentiment as positive or negative: I love this book.", "positive"),
    Case("label-02", "Classify the sentiment as positive or negative: This movie was awful.", "negative"),
    Case("copy-01", "Repeat exactly this token: zebra", "zebra"),
    Case("copy-02", "Repeat exactly this token: mango", "mango"),
)
