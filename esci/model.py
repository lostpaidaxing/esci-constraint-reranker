import torch
from torch import nn
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from .common import ASPECTS, path

class Ranker(nn.Module):
    def __init__(self, model_path):
        super().__init__()
        self.encoder = AutoModelForSequenceClassification.from_pretrained(str(model_path))
        if self.encoder.config.num_labels != 1:
            raise ValueError('This experiment requires a single-logit cross encoder')
        self.attribute_head = nn.Linear(self.encoder.config.hidden_size, len(ASPECTS) * 3)
        checkpoint = path(model_path) / 'attributes.pt'
        if checkpoint.exists():
            self.attribute_head.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))

    def forward(self, tokens, attributes=False):
        out = self.encoder(**tokens, output_hidden_states=attributes, return_dict=True)
        attr = None
        if attributes:
            attr = self.attribute_head(out.hidden_states[-1][:, 0]).reshape(-1, len(ASPECTS), 3)
        return out.logits.squeeze(-1), attr

    def save(self, target, tokenizer):
        target = path(target)
        target.mkdir(parents=True, exist_ok=True)
        self.encoder.save_pretrained(target, safe_serialization=True)
        tokenizer.save_pretrained(target)
        torch.save(self.attribute_head.state_dict(), target / 'attributes.pt')

def tokenize(tokenizer, queries, products, max_length, device):
    # Keep query bounded so truncation='only_second' is well-defined.
    queries = [tokenizer.decode(tokenizer.encode(str(q), add_special_tokens=False)[:48],
                                skip_special_tokens=True) for q in queries]
    result = tokenizer(queries, list(products), max_length=max_length, padding=True,
                       truncation='only_second', return_tensors='pt')
    # Keep the fast tokenizer's offsets and sequence IDs for evidence checks.
    return result.to(device)

def load_tokenizer(model):
    return AutoTokenizer.from_pretrained(str(model), use_fast=True)
