"""Image and text encoder: any CLIP or SigLIP checkpoint on the Hugging Face Hub."""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoModel, AutoTokenizer

_COMMAND = re.compile(
    r"^\s*(?:please\s+)?(?:find|show|locate|search for|look for|get|give)\s+(?:me\s+)?(?:(?:the|a)\s+(?:moment|frame|time|part)\s+(?:when|where|of|with)\s+)?",
    re.IGNORECASE,
)


def clean_query(text: str) -> str:
    """Drop the request wording ("Find ...", "Show me ...") that no caption contains."""
    cleaned = _COMMAND.sub("", text).strip().rstrip(".?!").strip()
    return cleaned or text.strip()


_LEADING_ORDER = re.compile(r"^(?P<word>after|before|once|until)\b\s*(?P<reference>[^,]+),\s*(?P<main>.+)$", re.IGNORECASE)
_TRAILING_ORDER = re.compile(
    r"^(?P<main>.+?),?\s+(?:(?:right|just|shortly|immediately)\s+)?(?P<word>after|before|once|until)\s+(?P<reference>.+)$", re.IGNORECASE
)


def split_order(text: str) -> tuple[str, str | None, str | None]:
    """Split off a clause that only says when, giving (main event, "after"/"before", reference event).

    "a man sits after the bus leaves" -> ("a man sits", "after", "the bus leaves").
    CLIP matches the things a sentence names and does not understand order or
    absence, so "after the bus is gone" would pull it towards frames *with* the
    bus. The two events are therefore scored separately.
    """
    for pattern in (_LEADING_ORDER, _TRAILING_ORDER):
        match = pattern.match(text)
        if match and len(match["main"].split()) >= 3:
            relation = "after" if match["word"].lower() in ("after", "once") else "before"
            return clean_query(match["main"]), relation, match["reference"].strip()
    return text, None, None


def main_event(text: str) -> str:
    """The event that was asked for, without the clause that says when."""
    return split_order(text)[0]


def pick_device(requested: str = "auto") -> str:
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class Encoder:
    def __init__(self, model_id: str, revision: str | None = None, device: str = "auto"):
        self.model_id, self.revision, self.device = model_id, revision, pick_device(device)
        self.model = AutoModel.from_pretrained(model_id, revision=revision, dtype=torch.float32)
        self.model.eval().to(self.device)
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
        # Resizing is done in views.py, so only the normalisation constants are needed
        config = hf_hub_download(model_id, "preprocessor_config.json", revision=revision)
        processor = json.loads(Path(config).read_text(encoding="utf-8"))
        self.mean = torch.tensor(processor["image_mean"]).view(1, 3, 1, 1)
        self.std = torch.tensor(processor["image_std"]).view(1, 3, 1, 1)
        self.image_size = int(self.model.config.vision_config.image_size)
        self.is_siglip = "siglip" in self.model.config.model_type
        self.max_tokens = int(self.model.config.text_config.max_position_embeddings)

    @staticmethod
    def _normalise(output) -> np.ndarray:
        # transformers 5 returns an output object here, version 4 a plain tensor
        features = output if isinstance(output, torch.Tensor) else output.pooler_output
        return torch.nn.functional.normalize(features, dim=-1).cpu().numpy().astype(np.float32)

    @torch.inference_mode()
    def encode_images(self, images: list[np.ndarray]) -> np.ndarray:
        """Unit vectors for square RGB uint8 images of side `image_size`."""
        batch = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).float().div_(255)
        batch = (batch - self.mean) / self.std
        return self._normalise(self.model.get_image_features(pixel_values=batch.to(self.device)))

    @torch.inference_mode()
    def encode_texts(self, texts: list[str]) -> np.ndarray:
        if self.is_siglip:  # trained on lower-case text padded to a fixed length
            texts = [t.lower() for t in texts]
        tokens = self.tokenizer(
            texts,
            padding="max_length" if self.is_siglip else True,
            truncation=True,
            max_length=self.max_tokens,
            return_tensors="pt",
        ).to(self.device)
        if self.is_siglip:  # SigLIP was trained without a padding mask
            tokens = {"input_ids": tokens["input_ids"]}
        return self._normalise(self.model.get_text_features(**tokens))
