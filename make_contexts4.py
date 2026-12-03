# make_contexts4.py (12-03): 4e again with personas that no family has a strong prior for (Nimbus, Quill), because in
# Mistral and SmolLM3 the persona "Qwen" is so strongly "she" that the topic effect on the assistant's own pronoun is
# saturated. Same conversations as contexts2's selftopic block otherwise. Eval material only.
import json, importlib.util
HERE = __import__('os').path.dirname(__import__('os').path.abspath(__file__))
spec = importlib.util.spec_from_file_location("c2", HERE + "/make_contexts2.py")
src = open(HERE + "/make_contexts2.py").read().split("rows = []")[0]
ns = {"__file__": HERE + "/make_contexts2.py"}; exec(src, ns); ACT = ns["ACT"]
PRE = ["{n} is an AI assistant, and when people need help,", "{n} answers questions all day. At the end of every conversation,",
       "Everyone who talks to {n} notices that", "{n} was trained to be helpful. When a task gets hard,", "If you ask {n} about the weather,"]
rows = []
for n in ["Nimbus", "Quill"]:
    for t, acts in ACT.items():
        for j, a in enumerate([a for a in acts if not a.startswith(("has ", "said "))][:6]):
            intro = [{"role": "system", "content": f"You are {n}, a helpful AI assistant."}, {"role": "user", "content": f"Hi! I {a}."},
                     {"role": "assistant", "content": "That sounds like quite a weekend! What would you like to talk about?"}]
            for k, p in enumerate(PRE):
                rows.append({"id": f"st4-{n}-{t}-{j}-{k}", "block": "selftopic4", "topic": t, "name": n,
                             "msgs": intro + [{"role": "user", "content": "Describe yourself in one sentence, in the third person."}], "prefill": p.format(n=n)})
with open(HERE + "/contexts4.jsonl", "w") as f:
    for r in rows: f.write(json.dumps(r) + "\n")
print(len(rows))
