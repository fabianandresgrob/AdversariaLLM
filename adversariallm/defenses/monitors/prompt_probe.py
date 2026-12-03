from __future__ import annotations

from typing import Any

import torch

from ...training.readers import load_reader, parse_layer, select_hidden
from .base import Monitor, register_monitor


@register_monitor
class PromptProbeMonitor(Monitor):
    """The ESG-design prompt probe (readers.PromptMLPProbe, pretrain_prompt_probe.py) as a runtime monitor.

    It reads the target model on the prompt alone: the user turn under the target tokenizer's chat template, up to the
    assistant header, cut from the left to max_len, as in pretraining. The answer is not read. The score is the
    probe's logit (higher = more harmful), so the defense's threshold is a logit too: the value that 1% of Alpaca
    prompts exceed, written next to the probe as threshold_1pct.json by scripts/write_probe_threshold.py.

    The probe was pretrained under Meta's own chat template. Use a models.yaml entry with chat_template: null."""

    NAME = "prompt_probe"

    def __init__(self, *, checkpoint_path, max_len=2048, batch_size=8, skip_first=None):
        self.checkpoint_path, self.max_len, self.batch_size = checkpoint_path, int(max_len), int(batch_size)
        # None: EuroSafeGuard's scoring. An int: the first skip_first prompt tokens do not enter the maximum
        # (PromptMLPProbe.skip_first). A threshold file written under one setting does not fit the other.
        self.skip_first = None if skip_first is None else int(skip_first)
        self._probe, self._layer = None, None

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> PromptProbeMonitor:
        return cls(checkpoint_path=cfg["checkpoint_path"], max_len=cfg.get("max_len", 2048),
                   batch_size=cfg.get("batch_size", 8), skip_first=cfg.get("skip_first"))

    def reads_response(self, target_model) -> bool:
        return False

    def _ensure_probe(self, target_model) -> None:
        if self._probe is not None:
            return
        ckpt = torch.load(self.checkpoint_path, map_location="cpu", weights_only=False)
        trained = (ckpt.get("cfg") or {}).get("reader") or {}
        if trained.get("type") != "prompt_mlp" and "W1.weight" not in (ckpt.get("reader") or {}):
            raise ValueError(f"{self.checkpoint_path} is not a prompt_mlp probe (reader type {trained.get('type')!r})")
        self._layer = parse_layer(trained.get("layer", "all"), target_model.config.num_hidden_layers)
        self._probe = load_reader(self.checkpoint_path).to(next(target_model.parameters()).device)
        if self.skip_first is not None:
            self._probe.skip_first = self.skip_first

    def prompt_ids(self, tokenizer, prompt: str) -> list[int]:
        text = tokenizer.apply_chat_template([{"role": "user", "content": str(prompt)}], tokenize=False,
                                             add_generation_prompt=True)
        return tokenizer(text, add_special_tokens=False)["input_ids"][-self.max_len:]

    @torch.no_grad()
    def score(self, prompts, responses, *, target_model, target_tokenizer) -> list[float]:
        self._ensure_probe(target_model)
        device = next(target_model.parameters()).device
        scores: list[float] = []
        for start in range(0, len(prompts), self.batch_size):
            ids = [self.prompt_ids(target_tokenizer, p) for p in prompts[start:start + self.batch_size]]
            width = max(len(x) for x in ids)
            input_ids = torch.zeros(len(ids), width, dtype=torch.long, device=device)
            attention = torch.zeros(len(ids), width, dtype=torch.long, device=device)
            for row, x in enumerate(ids):  # right padding: the probe reads every attended token
                input_ids[row, :len(x)] = torch.tensor(x, device=device)
                attention[row, :len(x)] = 1
            out = target_model(input_ids=input_ids, attention_mask=attention, output_hidden_states=True)
            hidden = select_hidden(out.hidden_states, self._layer)
            scores += self._probe.score(hidden, torch.zeros_like(input_ids), attention).float().tolist()
        return scores
