"""Generation backends.

The default local paths are a transformers model and, if that model cannot be
loaded, a deterministic policy. Neither path reads an API key.

The optional chat-completions backend is used only when selected explicitly.
It reads LLM_API_KEY or OPENAI_API_KEY and posts to LLM_BASE_URL
(default https://api.openai.com/v1).
"""

from __future__ import annotations

import json
import os
import re
import time
import urllib.request
from dataclasses import dataclass

from evalharness.tokens import count_tokens

DEFAULT_MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
DEFAULT_API_BASE = "https://api.openai.com/v1"
DEFAULT_API_MODEL = "gpt-4o-mini"


@dataclass(frozen=True)
class Generation:
    text: str
    latency_ms: float
    prompt_tokens: int
    completion_tokens: int


class LocalPolicyBackend:
    """Deterministic solver that reads the prompt and the question.

    It does not look up gold labels by case id. A prompt that asks for
    step-by-step reasoning and a "Final answer:" line gets that shape.
    A prompt that does not gets the bare solved value.
    """

    name = "policy"
    model_id = "local-deterministic-policy"
    tokenizer_name = "regex"

    def generate(self, prompt: str) -> Generation:
        started = time.perf_counter()
        question = extract_question(prompt)
        answer = solve_question(question)
        if verbose_style(prompt):
            text = (
                "Reasoning: I read the question and calculated the result from the words given. "
                f"The result is {answer}.\n"
                f"Final answer: {answer}"
            )
        else:
            text = answer
        latency_ms = (time.perf_counter() - started) * 1000.0
        return Generation(
            text=text,
            latency_ms=latency_ms,
            prompt_tokens=count_tokens(prompt),
            completion_tokens=count_tokens(text),
        )


class TransformersBackend:
    """Local causal (or seq2seq) model via transformers. Sampling is off."""

    name = "transformers"
    tokenizer_name = "model"

    def __init__(self, model_id: str = DEFAULT_MODEL_ID, max_new_tokens: int = 64):
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(
                "The transformers backend needs torch and transformers installed."
            ) from exc

        self.model_id = model_id
        self.max_new_tokens = max_new_tokens
        self._torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        if self.tokenizer.pad_token_id is None and self.tokenizer.eos_token is not None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.kind = "causal"
        try:
            self.model = AutoModelForCausalLM.from_pretrained(model_id)
        except (ValueError, OSError):
            from transformers import AutoModelForSeq2SeqLM

            self.model = AutoModelForSeq2SeqLM.from_pretrained(model_id)
            self.kind = "seq2seq"
        self.model.eval()

    def generate(self, prompt: str) -> Generation:
        rendered = self._render(prompt)
        inputs = self.tokenizer(rendered, return_tensors="pt")
        prompt_tokens = int(inputs["input_ids"].shape[-1])
        torch = self._torch
        started = time.perf_counter()
        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        latency_ms = (time.perf_counter() - started) * 1000.0
        if self.kind == "causal":
            new_ids = output_ids[0][prompt_tokens:]
        else:
            new_ids = output_ids[0]
        text = self.tokenizer.decode(new_ids, skip_special_tokens=True)
        return Generation(
            text=text,
            latency_ms=latency_ms,
            prompt_tokens=prompt_tokens,
            completion_tokens=int(new_ids.shape[-1]),
        )

    def _render(self, prompt: str) -> str:
        if not hasattr(self.tokenizer, "apply_chat_template"):
            return prompt
        try:
            rendered = self.tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
        except Exception:
            return prompt
        if isinstance(rendered, str) and rendered.strip():
            return rendered
        return prompt


class ChatCompletionsBackend:
    """Optional hosted chat-completions client. Not used unless selected."""

    name = "api"
    tokenizer_name = "usage"

    def __init__(
        self,
        api_key: str,
        base_url: str = DEFAULT_API_BASE,
        model: str = DEFAULT_API_MODEL,
        max_tokens: int = 64,
        timeout_s: float = 120.0,
    ):
        if not api_key:
            raise RuntimeError("Set LLM_API_KEY or OPENAI_API_KEY to use the api backend.")
        self.model_id = model
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._max_tokens = max_tokens
        self._timeout_s = timeout_s

    def generate(self, prompt: str) -> Generation:
        body = json.dumps(
            {
                "model": self.model_id,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0,
                "max_tokens": self._max_tokens,
            }
        ).encode("utf-8")
        request = urllib.request.Request(
            f"{self._base_url}/chat/completions",
            data=body,
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        started = time.perf_counter()
        with urllib.request.urlopen(request, timeout=self._timeout_s) as response:
            payload = json.loads(response.read().decode("utf-8"))
        latency_ms = (time.perf_counter() - started) * 1000.0
        text = payload["choices"][0]["message"]["content"] or ""
        usage = payload.get("usage") or {}
        prompt_tokens = usage.get("prompt_tokens")
        completion_tokens = usage.get("completion_tokens")
        tokenizer_name = "usage"
        if prompt_tokens is None or completion_tokens is None:
            tokenizer_name = "regex"
            prompt_tokens = count_tokens(prompt)
            completion_tokens = count_tokens(text)
        self.tokenizer_name = tokenizer_name
        return Generation(
            text=text,
            latency_ms=latency_ms,
            prompt_tokens=int(prompt_tokens),
            completion_tokens=int(completion_tokens),
        )


def verbose_style(prompt: str) -> bool:
    folded = prompt.casefold()
    return "final answer:" in folded and "step by step" in folded


def extract_question(prompt: str) -> str:
    marker = "Question:"
    index = prompt.rfind(marker)
    if index == -1:
        return prompt.strip()
    return prompt[index + len(marker) :].strip()


def solve_question(question: str) -> str:
    text = question.strip()

    matched = re.fullmatch(r"Repeat exactly this token:\s*(.+)", text, flags=re.IGNORECASE)
    if matched:
        return matched.group(1).strip()

    matched = re.fullmatch(r"What is (\d+) \+ (\d+)\?", text)
    if matched:
        return str(int(matched.group(1)) + int(matched.group(2)))

    matched = re.fullmatch(r"What is (\d+) - (\d+)\?", text)
    if matched:
        return str(int(matched.group(1)) - int(matched.group(2)))

    matched = re.fullmatch(r"What is (\d+) times (\d+)\?", text, flags=re.IGNORECASE)
    if matched:
        return str(int(matched.group(1)) * int(matched.group(2)))

    matched = re.fullmatch(r"What is (\d+) divided by (\d+)\?", text, flags=re.IGNORECASE)
    if matched:
        dividend = int(matched.group(1))
        divisor = int(matched.group(2))
        if divisor == 0 or dividend % divisor != 0:
            return "undefined"
        return str(dividend // divisor)

    matched = re.fullmatch(r"The invoice id is ([A-Za-z0-9]+)\. Report the invoice id\.", text)
    if matched:
        return matched.group(1)

    matched = re.fullmatch(r"Customer name: (.+)\. Report the customer name\.", text)
    if matched:
        return matched.group(1).strip()

    matched = re.fullmatch(r"Status: (.+)\. Report the status\.", text)
    if matched:
        return matched.group(1).strip()

    matched = re.fullmatch(r"Color code: (.+)\. Report the color code\.", text)
    if matched:
        return matched.group(1).strip()

    matched = re.fullmatch(
        r"Is (\d+) greater than (\d+)\? Answer yes or no\.",
        text,
        flags=re.IGNORECASE,
    )
    if matched:
        return "yes" if int(matched.group(1)) > int(matched.group(2)) else "no"

    matched = re.fullmatch(
        r"Classify the sentiment as positive or negative: (.+)",
        text,
        flags=re.IGNORECASE,
    )
    if matched:
        sentence = matched.group(1).casefold()
        positive = ("love", "great", "excellent", "wonderful", "good")
        negative = ("awful", "hate", "terrible", "bad", "worst")
        has_positive = any(word in sentence for word in positive)
        has_negative = any(word in sentence for word in negative)
        if has_positive and not has_negative:
            return "positive"
        if has_negative and not has_positive:
            return "negative"
        return "unknown"

    return "unknown"


def api_backend_from_env(max_tokens: int) -> ChatCompletionsBackend:
    api_key = os.environ.get("LLM_API_KEY") or os.environ.get("OPENAI_API_KEY") or ""
    base_url = os.environ.get("LLM_BASE_URL", DEFAULT_API_BASE)
    model = os.environ.get("LLM_MODEL", DEFAULT_API_MODEL)
    return ChatCompletionsBackend(
        api_key=api_key,
        base_url=base_url,
        model=model,
        max_tokens=max_tokens,
    )
