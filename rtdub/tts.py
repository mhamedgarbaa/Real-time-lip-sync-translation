"""Voice-cloned TTS with Qwen3-TTS (Apache 2.0).

The voice prompt is built once from your reference clip and reused for every
phrase, which avoids recomputing speaker features each time.
"""
from __future__ import annotations

import numpy as np

from .common import resolve


class VoiceCloneTTS:
    def __init__(self, cfg: dict):
        import torch
        from qwen_tts import Qwen3TTSModel

        t = cfg["tts"]
        self.language = cfg["target_language"]
        self.model = Qwen3TTSModel.from_pretrained(
            t["model"], device_map=cfg["device"], dtype=torch.bfloat16,
            attn_implementation=t["attn_implementation"],
        )
        ref_text = (t.get("reference_text") or "").strip()
        # With no transcript of the reference (e.g. it's in Arabic), use speaker embedding only.
        self.prompt = self.model.create_voice_clone_prompt(
            ref_audio=str(resolve(t["reference_audio"])),
            ref_text=ref_text or None,
            x_vector_only_mode=not ref_text,
        )

    def synth(self, text: str) -> tuple[np.ndarray, int]:
        wavs, sr = self.model.generate_voice_clone(
            text=text, language=self.language, voice_clone_prompt=self.prompt,
        )
        return np.asarray(wavs[0], dtype=np.float32), sr
