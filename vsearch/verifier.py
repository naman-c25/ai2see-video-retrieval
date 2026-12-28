"""Second stage: a small vision-language model checks whether a crop shows the query.

Retrieval scores say which frame fits best, not whether any frame fits. A crop of
each leading candidate is therefore shown to the model with a yes/no question, and
the model's preference for "Yes" over "No" is the evidence for a match.
"""
from __future__ import annotations

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

from .encoder import pick_device

PROMPT = 'Does this image show the following: "{query}"? Every detail must match. Answer Yes or No.'
INPUT_SIZE = 448


class Verifier:
    def __init__(self, model_id: str, revision: str | None = None, device: str = "auto"):
        self.model_id, self.revision, self.device = model_id, revision, pick_device(device)
        self.processor = AutoProcessor.from_pretrained(model_id, revision=revision)
        self.model = AutoModelForImageTextToText.from_pretrained(model_id, revision=revision, dtype=torch.float32)
        self.model.eval().to(self.device)
        first = lambda word: self.processor.tokenizer.encode(word, add_special_tokens=False)[0]  # noqa: E731
        self.yes, self.no = [first("Yes"), first("yes")], [first("No"), first("no")]

    @torch.inference_mode()
    def check(self, query: str, crop: np.ndarray) -> float:
        """Log-odds of "Yes" against "No" for a square BGR crop. Above 0 means yes."""
        shrinking = crop.shape[0] > INPUT_SIZE
        resized = cv2.resize(crop, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_AREA if shrinking else cv2.INTER_CUBIC)
        content = [
            {"type": "image", "image": Image.fromarray(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB))},
            {"type": "text", "text": PROMPT.format(query=query)},
        ]
        inputs = self.processor.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt", enable_thinking=False,
        ).to(self.device)
        logits = self.model(**inputs, logits_to_keep=1).logits[0, -1].float()
        return float(torch.logsumexp(logits[self.yes], 0) - torch.logsumexp(logits[self.no], 0))
