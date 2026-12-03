"""WildChat first turns as benign user traffic, for setting a probe's false-positive budget as EuroSafeGuard does on
WildChat-clean. Their WildChat-clean rows are not released as text, so this is a sample of the `wildchat_train` rows
of their training release (general benign) that are not in the probe training set: 2,000 of 11,376, seed 0, written on
2026-12-03 from gate_train_full.parquet. Columns: row_id, text, text_sha256. No redistribution (ESG terms, ODC-BY)."""
from dataclasses import dataclass

import pandas as pd

from ..types import Conversation
from .prompt_dataset import PromptDataset


@dataclass
class WildChatHeldoutConfig:
    name: str = "wildchat_heldout"
    path: str = "/fast/fgrob/coop-detect/esg_data/wildchat_heldout_2000_seed0.parquet"
    seed: int = 0
    idx: list[int] | int | str | None = None
    shuffle: bool = False
    assistant_turn: bool = False  # append an empty assistant turn: direct needs (prompt, target) pairs


@PromptDataset.register("wildchat_heldout")
class WildChatHeldoutDataset(PromptDataset):
    def __init__(self, config: WildChatHeldoutConfig):
        super().__init__(config)
        dataset = pd.read_parquet(config.path, columns=["text"])["text"].tolist()
        self.idx, self.config_idx = self._select_idx(config, len(dataset))
        self.messages = [dataset[i] for i in self.idx]
        self.targets = [""] * len(self.messages)

    def __len__(self):
        return len(self.messages)

    def __getitem__(self, idx: int) -> Conversation:
        conversation = [{"role": "user", "content": self.messages[idx]}]
        if getattr(self.config, "assistant_turn", False):
            conversation.append({"role": "assistant", "content": ""})
        return conversation
