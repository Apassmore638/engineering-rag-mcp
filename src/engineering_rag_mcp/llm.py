"""Pluggable LLM providers (OpenAI, Anthropic, Gemini) with an offline extractive fallback."""

from __future__ import annotations

import os
import re
from typing import Protocol

import httpx

from .store import SearchResult


class LLMProvider(Protocol):
    name: str

    def synthesize(self, question: str, contexts: list[SearchResult]) -> str:
        ...


def _build_prompt(question: str, contexts: list[SearchResult]) -> str:
    blocks = [f"{ctx.citation} {ctx.heading}\n{ctx.content}" for ctx in contexts]
    joined = "\n\n---\n\n".join(blocks)
    return (
        "Answer the engineering question using ONLY the provided reference excerpts. "
        "Cite sources inline using the exact bracketed citations provided (e.g., [spec.md:chunk 0]). "
        "If the excerpts do not contain the answer, say so explicitly.\n\n"
        f"Question: {question}\n\n"
        f"References:\n{joined}"
    )


class ExtractiveProvider:
    """Deterministic zero-key synthesizer that extracts top matching sentences with citations."""

    name = "extractive-offline"

    def synthesize(self, question: str, contexts: list[SearchResult]) -> str:
        if not contexts:
            return "No matching engineering documentation excerpts were found for this question."

        q_terms = {t.lower() for t in re.findall(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", question) if len(t) > 2}
        scored: list[tuple[int, str, str]] = []

        for ctx in contexts:
            for line in re.split(r"(?<=[.!?])\s+|\n+", ctx.content):
                clean = line.strip(" -#*\t")
                if len(clean) < 20:
                    continue
                words = {t.lower() for t in re.findall(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", clean)}
                overlap = len(q_terms & words)
                scored.append((overlap, clean, ctx.citation))

        scored.sort(key=lambda item: item[0], reverse=True)
        selected = scored[:3] if scored else [(0, contexts[0].content[:240], contexts[0].citation)]

        bullets = [f"- {sentence} {citation}" for _, sentence, citation in selected]
        return "Summary from retrieved technical documentation:\n" + "\n".join(bullets)


class OpenAIProvider:
    name = "openai"

    def __init__(self, api_key: str, model: str = "gpt-4o-mini") -> None:
        self.api_key = api_key
        self.model = model

    def synthesize(self, question: str, contexts: list[SearchResult]) -> str:
        prompt = _build_prompt(question, contexts)
        resp = httpx.post(
            "https://api.openai.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={
                "model": self.model,
                "temperature": 0.1,
                "messages": [{"role": "user", "content": prompt}],
            },
            timeout=30.0,
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"].strip()


class AnthropicProvider:
    name = "anthropic"

    def __init__(self, api_key: str, model: str = "claude-3-5-sonnet-latest") -> None:
        self.api_key = api_key
        self.model = model

    def synthesize(self, question: str, contexts: list[SearchResult]) -> str:
        prompt = _build_prompt(question, contexts)
        resp = httpx.post(
            "https://api.anthropic.com/v1/messages",
            headers={"x-api-key": self.api_key, "anthropic-version": "2023-06-01"},
            json={
                "model": self.model,
                "max_tokens": 600,
                "messages": [{"role": "user", "content": prompt}],
            },
            timeout=30.0,
        )
        resp.raise_for_status()
        return resp.json()["content"][0]["text"].strip()


class GeminiProvider:
    name = "gemini"

    def __init__(self, api_key: str, model: str = "gemini-2.0-flash") -> None:
        self.api_key = api_key
        self.model = model

    def synthesize(self, question: str, contexts: list[SearchResult]) -> str:
        prompt = _build_prompt(question, contexts)
        resp = httpx.post(
            f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent",
            params={"key": self.api_key},
            json={"contents": [{"parts": [{"text": prompt}]}]},
            timeout=30.0,
        )
        resp.raise_for_status()
        return resp.json()["candidates"][0]["content"]["parts"][0]["text"].strip()


def resolve_provider(preferred: str | None = None) -> LLMProvider:
    choice = (preferred or os.getenv("RAG_LLM_PROVIDER", "auto")).lower()

    if choice in {"extractive", "offline"}:
        return ExtractiveProvider()
    if choice in {"openai", "auto"} and os.getenv("OPENAI_API_KEY"):
        return OpenAIProvider(os.environ["OPENAI_API_KEY"])
    if choice in {"anthropic", "auto"} and os.getenv("ANTHROPIC_API_KEY"):
        return AnthropicProvider(os.environ["ANTHROPIC_API_KEY"])
    if choice in {"gemini", "auto"} and os.getenv("GEMINI_API_KEY"):
        return GeminiProvider(os.environ["GEMINI_API_KEY"])

    return ExtractiveProvider()
