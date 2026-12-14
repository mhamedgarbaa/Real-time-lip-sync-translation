"""Phrase-by-phrase translation with a local LLM (OpenAI-compatible server, e.g. vLLM).

Each phrase is translated with the previous few phrases as context, which is
how the streaming version will work too.
"""
from __future__ import annotations

import re

from openai import OpenAI

SYSTEM = (
    "You are a simultaneous interpreter in a live business meeting. "
    "Translate the speaker's latest phrase from {src} (any dialect or accent, possibly mixed with "
    "other languages) into natural spoken {tgt}. Keep it about as short as the original so it "
    "can be spoken in the same time. Output only the translation, no notes, no quotes."
)

LANG_NAMES = {"ar": "Arabic", "en": "English", "fr": "French", "es": "Spanish", "de": "German",
              "it": "Italian", "pt": "Portuguese", "ru": "Russian", "zh": "Chinese", "ja": "Japanese",
              "ko": "Korean", "tr": "Turkish", "hi": "Hindi", "nl": "Dutch", "pl": "Polish"}


class Translator:
    """LLM translator. Talks to Ollama through its native API (where thinking can really be
    switched off), or to any OpenAI-compatible server such as vLLM."""

    def __init__(self, cfg: dict):
        t = cfg["translation"]
        self.base_url = t["base_url"].rstrip("/")
        # Ollama: native /api/chat with think=false. Newer Ollama versions ignore the "/no_think"
        # prompt tag on the OpenAI endpoint, and Qwen3 then spends all its tokens thinking.
        self.ollama = t.get("api") == "ollama" or ":11434" in self.base_url
        if not self.ollama:
            self.client = OpenAI(base_url=self.base_url, api_key=t["api_key"])
        self.model = t["model"]
        self.temperature = t["temperature"]
        self.n_ctx = t["context_sentences"]
        src = cfg["source_language"]
        self.system = SYSTEM.format(src=LANG_NAMES.get(src, src), tgt=cfg["target_language"])
        if t.get("no_think_tag") and not self.ollama:  # vLLM/llama.cpp: prompt-tag fallback
            self.system += " /no_think"
        self.history: list[tuple[str, str]] = []

    def _ollama_chat(self, msgs: list[dict]) -> str:
        import json
        import urllib.request

        url = self.base_url.removesuffix("/v1") + "/api/chat"
        body = {"model": self.model, "messages": msgs, "stream": False, "think": False,
                "options": {"temperature": self.temperature, "num_predict": 512}}
        req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=300) as r:
            return json.loads(r.read())["message"].get("content") or ""

    def __call__(self, text: str) -> str:
        if not text.strip():
            return ""
        msgs = [{"role": "system", "content": self.system}]
        for src, tgt in self.history[-self.n_ctx:]:
            msgs += [{"role": "user", "content": src}, {"role": "assistant", "content": tgt}]
        msgs.append({"role": "user", "content": text})
        if self.ollama:
            out = self._ollama_chat(msgs)
        else:
            resp = self.client.chat.completions.create(
                model=self.model, messages=msgs, temperature=self.temperature, max_tokens=512,
                # Qwen3 on vLLM: turn off "thinking" (ignored by other models)
                extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            )
            out = resp.choices[0].message.content or ""
        out = re.sub(r"<think>.*?</think>", "", out, flags=re.S).strip()
        if not out:
            raise RuntimeError(f"The translation model ({self.model}) returned an empty answer for: {text[:80]!r}")
        self.history.append((text, out))
        return out


TTS_TO_CODE = {v: k for k, v in LANG_NAMES.items()}


class MarianTranslator:
    """Small offline translator (Helsinki-NLP opus-mt, ~300 MB per language pair).

    For testing without an LLM server. Lower quality than Qwen3, no phrase context.
    Not every pair exists (e.g. en-fr, en-es, en-de, fr-en, ar-en do).
    """

    def __init__(self, cfg: dict):
        from transformers import MarianMTModel, MarianTokenizer

        src = cfg["source_language"]
        tgt = TTS_TO_CODE.get(cfg["target_language"], cfg["target_language"])
        name = cfg["translation"].get("marian_model") or f"Helsinki-NLP/opus-mt-{src}-{tgt}"
        dev = cfg.get("device", "cpu")
        self.device = dev if dev.startswith("cuda") else "cpu"
        # Loaded directly (not via pipeline()) so the real error is shown if loading fails.
        self.tok = MarianTokenizer.from_pretrained(name)
        try:
            # safetensors files load on any torch version (the torch.load check only affects .bin files)
            model = MarianMTModel.from_pretrained(name, use_safetensors=True)
        except Exception as e:
            raise RuntimeError(
                f"{name} has no safetensors weights and torch<2.6 can't load its .bin file. "
                "Fix: upgrade torch to 2.6+ (cu124 build), or set translation.backend: llm "
                f"and use Ollama. Original error: {type(e).__name__}: {str(e)[:200]}") from e
        self.model = model.to(self.device).eval()

    def __call__(self, text: str) -> str:
        import torch

        if not text.strip():
            return ""
        batch = self.tok([text], return_tensors="pt", truncation=True, max_length=512).to(self.device)
        with torch.no_grad():
            out = self.model.generate(**batch, max_new_tokens=256, num_beams=4)
        return self.tok.decode(out[0], skip_special_tokens=True).strip()


def build_translator(cfg: dict):
    backend = cfg["translation"].get("backend", "llm")
    if backend == "marian":
        return MarianTranslator(cfg)
    return Translator(cfg)
