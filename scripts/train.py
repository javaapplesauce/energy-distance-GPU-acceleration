"""Fine-tune DistilBERT on HotpotQA with in-batch negatives, scoring with cosine or energy distance.

``--sim ed`` compares the query's token cloud with one mean-pooled vector per document;
``--sim ed-cloud`` compares it with the document's token cloud.

Follows the prior work's recipe (MultipleNegativesRankingLoss): for each query in a batch,
its own gold document is the right answer and the other documents in the batch are wrong
answers; cross-entropy over the scaled scores pushes the right one to the top.

    uv run python scripts/train.py --sim ed  --scale 100 --device cuda:0 --out models/ed-lr2e-05-s100
    uv run python scripts/train.py --sim cos --scale 100 --device cuda:1 --out models/cos-lr2e-05-s100
    uv run python scripts/train.py --sim ed-cloud --scale 100 --device cuda:0 --out models/edcloud-lr2e-05-s100
"""

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

from edgpu.data import load_subset, load_train_pairs
from edgpu.encode import Encoder
from edgpu.energy import pooled, training_scores_clouds
from edgpu.metrics import evaluate
from edgpu.retrieve import retrieve, to_run

parser = argparse.ArgumentParser()
parser.add_argument("--sim", choices=["ed", "cos", "ed-cloud"], required=True)
parser.add_argument("--out", required=True)
parser.add_argument("--device", default="cuda:0")
parser.add_argument("--base", default="distilbert-base-uncased")
parser.add_argument("--scale", type=float, default=100.0)
parser.add_argument("--lr", type=float, default=2e-5)
parser.add_argument("--epochs", type=int, default=10)
parser.add_argument("--batch-size", type=int, default=16)
parser.add_argument("--max-seq-len", type=int, default=128)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--limit-pairs", type=int, default=None, help="train on the first N pairs (smoke test)")
args = parser.parse_args()

out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
device = torch.device(args.device)
torch.manual_seed(args.seed)

tokenizer = AutoTokenizer.from_pretrained(args.base)
model = AutoModel.from_pretrained(args.base).to(device)

pairs = load_train_pairs()
if args.limit_pairs:
    pairs = pairs.iloc[: args.limit_pairs]
examples = list(zip(pairs["query"], pairs["doc"]))


def collate(batch):
    tok = lambda texts: tokenizer(list(texts), padding=True, truncation=True, max_length=args.max_seq_len,
                                  return_tensors="pt")
    queries, docs = zip(*batch)
    return tok(queries), tok(docs)


loader = DataLoader(examples, batch_size=args.batch_size, shuffle=True, collate_fn=collate, num_workers=4,
                    generator=torch.Generator().manual_seed(args.seed), persistent_workers=True)
total_steps = len(loader) * args.epochs

# Same grouping sentence-transformers uses: no weight decay on biases and LayerNorm.
no_decay = ("bias", "LayerNorm.bias", "LayerNorm.weight")
params = list(model.named_parameters())
optimizer = torch.optim.AdamW(
    [{"params": [p for n, p in params if not any(nd in n for nd in no_decay)], "weight_decay": 0.01},
     {"params": [p for n, p in params if any(nd in n for nd in no_decay)], "weight_decay": 0.0}],
    lr=args.lr, eps=1e-6)
scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * total_steps), total_steps)
scaler = torch.amp.GradScaler("cuda")


def logits(q_hidden, q_mask, d_hidden, d_mask):
    """[batch, batch] scores: row i = query i against every document in the batch."""
    q_hidden, d_hidden = q_hidden.float(), d_hidden.float()  # distances in float32 even under fp16 autocast
    if args.sim == "ed-cloud":
        # -D^2 = B + C - 2A with the document as a cloud. B is dropped as below; the document
        # self term C differs between the columns of a row, so it stays in the loss.
        return args.scale * training_scores_clouds(q_hidden, q_mask, d_hidden, d_mask)
    d_vec = pooled(d_hidden, d_mask)
    if args.sim == "cos":
        q = F.normalize(pooled(q_hidden, q_mask), dim=-1)
        return args.scale * q @ F.normalize(d_vec, dim=-1).T
    # -D^2 = B - 2A. The query self term B is the same for every document in a row, and
    # cross-entropy ignores a constant added to a row, so only the cross term A is needed.
    b, l, dim = q_hidden.shape
    flat = q_hidden.reshape(b * l, dim)
    d2 = (flat * flat).sum(1)[:, None] + (d_vec * d_vec).sum(1)[None, :] - 2 * flat @ d_vec.T
    dist = d2.clamp_min(1e-12).sqrt().view(b, l, -1)
    w = q_mask.float()
    cross = (dist * w[:, :, None]).sum(1) / w.sum(1, keepdim=True)
    return -2 * args.scale * cross


dev = load_subset("dev20")
dev_query_ids, dev_doc_ids = list(dev.queries), list(dev.corpus)


@torch.inference_mode()
def dev_ndcg10():
    model.eval()
    enc = Encoder(model, device, args.max_seq_len, tokenizer)
    cloud = enc.encode_queries([dev.queries[q] for q in dev_query_ids])
    doc_texts = [dev.corpus[d] for d in dev_doc_ids]
    docs = enc.encode_doc_clouds(doc_texts) if args.sim == "ed-cloud" else enc.encode_docs(doc_texts)
    run = to_run(*retrieve(args.sim, cloud, docs, 100, device), dev_query_ids, dev_doc_ids)
    model.train()
    return evaluate(dev.qrels, run, k_values=(10,))["ndcg@10"]


# Resume from the last finished epoch if there is one.
state_path, last_dir = out / "state.pt", out / "last"
start_epoch, best, history = 0, -1.0, []
if state_path.exists():
    state = torch.load(state_path, map_location=device)
    model.load_state_dict(AutoModel.from_pretrained(last_dir).state_dict())
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    scaler.load_state_dict(state["scaler"])
    start_epoch, best, history = state["epoch"], state["best"], state["history"]
    print(f"resuming after epoch {start_epoch}", flush=True)

config = {**vars(args), "pairs": len(examples), "steps_per_epoch": len(loader), "total_steps": total_steps}
print(json.dumps(config), flush=True)
model.train()
for epoch in range(start_epoch, args.epochs):
    loader.generator.manual_seed(args.seed + epoch)
    running, t0 = 0.0, time.perf_counter()
    for step, (q, d) in enumerate(loader, 1):
        q, d = q.to(device), d.to(device)
        with torch.autocast("cuda", dtype=torch.float16):
            q_hidden = model(**q).last_hidden_state
            d_hidden = model(**d).last_hidden_state
        scores = logits(q_hidden, q["attention_mask"].bool(), d_hidden, d["attention_mask"].bool())
        loss = F.cross_entropy(scores, torch.arange(len(scores), device=device))

        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        running += loss.item()
        if step % 500 == 0 or step == len(loader):
            window = step % 500 or 500
            print(f"epoch {epoch + 1} step {step}/{len(loader)} loss {running / window:.4f} "
                  f"lr {scheduler.get_last_lr()[0]:.2e} {step / (time.perf_counter() - t0):.1f} steps/s", flush=True)
            running = 0.0

    score = dev_ndcg10()
    history.append({"epoch": epoch + 1, "dev_ndcg@10": score, "epoch_seconds": time.perf_counter() - t0})
    print(f"epoch {epoch + 1} dev NDCG@10 {score:.5f} (best so far {max(best, score):.5f})", flush=True)
    if score > best:
        best = score
        model.save_pretrained(out)  # the model directory itself always holds the best epoch
        tokenizer.save_pretrained(out)
    model.save_pretrained(last_dir)
    torch.save({"optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(), "epoch": epoch + 1, "best": best, "history": history}, state_path)
    (out / "train_log.json").write_text(json.dumps({"config": config, "history": history, "best": best}, indent=2))

print(f"done. best dev NDCG@10 {best:.5f}", flush=True)
