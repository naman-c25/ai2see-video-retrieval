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
FULL_SIZE = 448
PREVIEW_SIZE = 256


class Verifier:
    def __init__(self, model_id: str, revision: str | None = None, device: str = "auto"):
        self.model_id, self.revision, self.device = model_id, revision, pick_device(device)
        self.processor = AutoProcessor.from_pretrained(model_id, revision=revision)
        self.model = AutoModelForImageTextToText.from_pretrained(model_id, revision=revision, dtype=torch.float32)
        self.model.eval().to(self.device)
        first = lambda word: self.processor.tokenizer.encode(word, add_special_tokens=False)[0]  # noqa: E731
        self.yes, self.no = [first("Yes"), first("yes")], [first("No"), first("no")]

    @torch.inference_mode()
    def check(self, query: str, crops: list[np.ndarray], size: int = FULL_SIZE) -> list[float]:
        """Log-odds of "Yes" against "No" for square BGR crops shown at size x size pixels.

        Above 0 means yes. A smaller size is faster but less reliable.
        """
        conversations = []
        for crop in crops:
            shrinking = crop.shape[0] > size
            resized = cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA if shrinking else cv2.INTER_CUBIC)
            content = [
                {"type": "image", "image": Image.fromarray(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB))},
                {"type": "text", "text": PROMPT.format(query=query)},
            ]
            conversations.append([{"role": "user", "content": content}])
        # Same question and image size, so every row has the same length and none is padded
        inputs = self.processor.apply_chat_template(
            conversations, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt", enable_thinking=False,
        ).to(self.device)
        logits = self.model(**inputs, logits_to_keep=1).logits[:, -1].float()
        return (torch.logsumexp(logits[:, self.yes], 1) - torch.logsumexp(logits[:, self.no], 1)).tolist()
