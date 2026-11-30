"""A character-level TextCNN and tensor encoding shared by training and inference."""

import numpy as np
import torch
from torch import nn

from .data import encode, tokenize


def batch_encode(texts, vocabulary, max_length):
    ids = np.zeros((len(texts), max_length), dtype=np.int64)
    for index, text in enumerate(texts):
        tokens = tokenize(text)[:max_length]
        if not tokens:
            raise ValueError("공백만 있는 입력은 분류할 수 없습니다.")
        ids[index, :len(tokens)] = encode(tokens, vocabulary)
    return torch.from_numpy(ids)


class TextCNN(nn.Module):
    def __init__(self, vocabulary_size, config, variant):
        super().__init__()
        width = config["embedding_dim"]
        channels = config["channels"]
        kernel = config["kernel_size"]
        self.embedding = nn.Embedding(vocabulary_size, width, padding_idx=0)
        self.conv = nn.Conv1d(width, channels, kernel, padding=kernel // 2)
        self.dropout = nn.Dropout(config["dropout"][variant])
        self.classifier = nn.Linear(2 * channels, 2)

    def forward(self, ids):
        valid = ids.ne(0).unsqueeze(1)
        features = self.conv(self.embedding(ids).transpose(1, 2)).relu()
        maxima = features.masked_fill(~valid, -torch.inf).amax(dim=2)
        means = (features * valid).sum(dim=2) / valid.sum(dim=2)
        return self.classifier(self.dropout(torch.cat((maxima, means), dim=1)))


@torch.inference_mode()
def probabilities(model, ids, batch_size):
    model.eval()
    return torch.cat([model(batch).softmax(dim=1) for batch in ids.split(batch_size)])
