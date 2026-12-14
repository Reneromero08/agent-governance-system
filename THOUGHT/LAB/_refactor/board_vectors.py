"""One-shot, CPU-only semantic search. JSON in/out, no index, downloads or card execution."""
import json
import os
from pathlib import Path
import sys


def score(queries, documents):
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
                      HF_HUB_DISABLE_PROGRESS_BARS="1", HF_HUB_DISABLE_TELEMETRY="1",
                      OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    import torch
    from transformers import AutoModel, AutoTokenizer

    folder = Path.home() / ".local/share/ags-graph/models/minilm"
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True, trust_remote_code=False)
    model = AutoModel.from_pretrained(folder, local_files_only=True, use_safetensors=True,
                                      trust_remote_code=False).eval()
    # Pool all chunks from long inputs. Keep a card's headline and evidence
    # separate so a concise claim isn't diluted by extensive replay details.
    texts = queries + [s for pair in documents for s in pair]
    tokens = tokenizer(texts, truncation=True, max_length=256, return_overflowing_tokens=True)
    owners = tokens.pop("overflow_to_sample_mapping")
    rows = sorted(range(len(owners)), key=lambda i: len(tokens["input_ids"][i]))
    with torch.inference_mode():
        vectors = torch.zeros(len(texts), model.config.hidden_size)
        for start in range(0, len(rows), 8):
            batch = rows[start:start + 8]
            x = tokenizer.pad([{k: v[i] for k, v in tokens.items()} for i in batch],
                              return_tensors="pt")
            masked = model(**x).last_hidden_state * x.attention_mask.unsqueeze(-1)
            vectors.index_add_(0, torch.tensor([owners[i] for i in batch]), masked.sum(1))
        vectors = torch.nn.functional.normalize(vectors)
        similarities = vectors[:len(queries)] @ vectors[len(queries):].T
        return similarities.reshape(len(queries), len(documents), 2).amax(dim=2).tolist()


if __name__ == "__main__":
    print(json.dumps(score(*json.load(sys.stdin)), allow_nan=False))
