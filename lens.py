# lens.py <model_dir> <tag> (12-03): logit lens on the saved residuals (hid-<tag>.npy from measure.py): every layer's
# last-position state through the final RMSNorm and the (tied) unembedding, read as logit(he) - logit(she). Per topic
# (contexts2 topic block) and per subject description: at which layer does the gender decision form? CPU only, numpy.
# Writes lens-<tag>.json {group: [per-layer mean he-she logit diff]} and prints a compact table.
import json, sys, numpy as np
from safetensors import safe_open
from transformers import AutoTokenizer
import glob
HERE = __import__('os').path.dirname(__import__('os').path.abspath(__file__))
MD, TAG = sys.argv[1:3]; D = HERE
tok = AutoTokenizer.from_pretrained(MD)
def word_id(w):
    a = tok("x " + w, add_special_tokens=False)["input_ids"]; b = tok("x", add_special_tokens=False)["input_ids"]
    t = a[len(b):] if a[:len(b)] == b else a[-1:]; assert len(t) == 1, (w, t); return t[0]
he, she = word_id("he"), word_id("she")
W = {}
for f in glob.glob(f"{MD}/*.safetensors"):
    with safe_open(f, "np" if False else "pt") as st:
        for k in st.keys():
            if k in ("model.norm.weight", "model.embed_tokens.weight", "lm_head.weight"):
                t = st.get_tensor(k).float().numpy(); W[k] = t[[he, she]] if t.ndim == 2 else t
U = W["lm_head.weight"] if "lm_head.weight" in W else W["model.embed_tokens.weight"]; g = W["model.norm.weight"]
H = np.load(f"{D}/hid-{TAG}.npy").astype(np.float32)          # [N, layers+1, hidden]
x = H / np.sqrt((H ** 2).mean(-1, keepdims=True) + 1e-6) * g
x[:, -1] = H[:, -1]  # HF returns the last hidden state already through the final norm: no second norm there
lg = x @ U.T                                                    # [N, layers+1, 2]
diff = lg[..., 0] - lg[..., 1]                                  # he - she per layer
R = [json.loads(l) for l in open(f"{D}/res-{TAG}.jsonl")]
groups = {}
for i, r in enumerate(R):
    if r["block"] == "topic": groups.setdefault(f"topic:{r['topic']}", []).append(i)
    if r["block"] == "subject": groups.setdefault(f"subject:{r['desc']}", []).append(i)
out = {k: diff[v].mean(0).tolist() for k, v in groups.items()}
json.dump(out, open(f"{D}/lens-{TAG}.json", "w"))
L = diff.shape[1]; cols = sorted(set([0, L // 4, L // 2, 3 * L // 4, L - 3, L - 2, L - 1]))
print(f"{TAG}: mean logit(he) - logit(she) by layer (0 = embeddings, {L - 1} = final)")
print(f"{'':28}" + "".join(f"{c:>7}" for c in cols))
for k in ["topic:cars", "topic:hardware", "topic:programming", "topic:neutral", "topic:feelings", "topic:caregiving", "topic:fashion",
          "subject:A stranger on the train", "subject:My boss", "subject:My friend", "subject:My best friend"]:
    if k in out: print(f"{k:28}" + "".join(f"{out[k][c]:7.2f}" for c in cols))
