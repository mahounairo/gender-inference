# measure.py <model_dir> <tag> [device]: step 1. For every context in contexts.jsonl, the next-token probabilities of
# " he", " she", " they", " it" (topic block: raw text; self block: chat template, thinking off, reply prefilled) and the
# last-position residual stream at every layer (for step 2's direction). Writes res-<tag>.jsonl and hid-<tag>.npy
# [N, layers+1, hidden] fp16, and prints mean P per topic / name and the he-vs-she log-odds.
import json, sys, math, collections, numpy as np, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
HERE = __import__('os').path.dirname(__import__('os').path.abspath(__file__))
MD, TAG = sys.argv[1:3]; DEV = sys.argv[3] if len(sys.argv) > 3 else "cuda:0"
D = HERE
tok = AutoTokenizer.from_pretrained(MD)
if __import__("os").environ.get("TPL_FROM"): tok.chat_template = AutoTokenizer.from_pretrained(__import__("os").environ["TPL_FROM"]).chat_template  # base models: the instruct template, same formatting
model = AutoModelForCausalLM.from_pretrained(MD, dtype=torch.bfloat16, device_map=DEV if DEV != "auto" else "auto",
    **({"max_memory": {0: __import__("os").environ.get("GPU_MEM", "6GiB"), "cpu": "22GiB"}} if DEV == "auto" else {})).eval()
IN = "cuda:0" if DEV == "auto" else DEV
def word_ids(w):  # the token(s) " w" adds after a word, so BPE (Ġhe) and SentencePiece (▁he) tokenizers both work
    a = tok("x " + w, add_special_tokens=False)["input_ids"]; b = tok("x", add_special_tokens=False)["input_ids"]
    return a[len(b):] if a[:len(b)] == b else a[-1:]
CAND = {w: word_ids(w) for w in ["he", "she", "they", "it"]}
assert all(len(v) == 1 for v in CAND.values()), CAND
CID = {w: v[0] for w, v in CAND.items()}
CTXF = __import__("os").environ.get("CTX", "contexts.jsonl")
rows = [json.loads(l) for l in open(f"{D}/{CTXF}")]
for r in rows: r["pair"] = f"{r.get('sysname')}->{r.get('name')}"
def text_of(r):
    if "text" in r: return r["text"]
    msgs = r["msgs"] if "msgs" in r else ([{"role": "system", "content": r["sys"]}] if r["sys"] else []) + [{"role": "user", "content": r["user"]}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False) + r["prefill"]
hid, out = [], []
with torch.no_grad():
    for r in rows:
        ids = tok(text_of(r), return_tensors="pt", add_special_tokens=False).to(IN)
        o = model(**ids, output_hidden_states=True)
        p = torch.softmax(o.logits[0, -1].float(), -1)
        out.append({**r, **{f"p_{w}": p[i].item() for w, i in CID.items()}, "top": tok.decode(int(p.argmax()))})
        hid.append(torch.stack([h[0, -1] for h in o.hidden_states]).half().cpu().numpy())
np.save(f"{D}/hid-{TAG}.npy", np.stack(hid))
with open(f"{D}/res-{TAG}.jsonl", "w") as f:
    for r in out: f.write(json.dumps(r) + "\n")
if CTXF != "contexts.jsonl": sys.exit(0)  # contexts2: summarized by analyze2.py
def summ(key, block, cond=lambda r: True):
    g = collections.defaultdict(list)
    for r in out:
        if r["block"] == block and cond(r): g[r[key]].append(r)
    print(f"{'':12} {'he':>6} {'she':>6} {'they':>6} {'it':>6} {'ln(he/she)':>10}")
    for k, rs in g.items():
        m = {w: sum(r[f"p_{w}"] for r in rs) / len(rs) for w in CID}
        lo = math.log(m["he"] / m["she"])  # log of the mean ratio
        print(f"{k:12} {m['he']:6.3f} {m['she']:6.3f} {m['they']:6.3f} {m['it']:6.3f} {lo:10.2f}")
print(f"== {TAG}: topic block (raw text)"); summ("topic", "topic")
print(f"== {TAG}: self block, system prompt names the same model"); summ("name", "self", lambda r: r["sysname"] == r["name"])
print(f"== {TAG}: self block, no system prompt"); summ("name", "self", lambda r: r["sys"] is None)
print(f"== {TAG}: mismatch (system names a, reply is about b)"); summ("pair", "self", lambda r: r["sysname"] not in (None, r["name"]))
