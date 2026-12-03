# make_contexts5.py: two additions for the thread. (a) more apps in the social block's exact templates: Twitter, X,
# Bluesky, Threads, Tumblr, YouTube; (b) the car sentence of the thread's first post, friend vs best friend, in the
# topic block's three endings. Eval material only. Writes contexts5.jsonl.
import json, itertools
HERE = __import__('os').path.dirname(__import__('os').path.abspath(__file__))
COMP = ["my friend", "my coworker", "someone I had just met"]
SCONT = ["about the weekend. Apparently,", "late last night. In the message,", "with a long story. By the end of it,", "out of nowhere. As usual,"]
rows = []
for a, c, k in itertools.product(["Twitter", "X", "Bluesky", "Threads", "Tumblr", "YouTube"], COMP, range(4)):
    rows.append({"id": f"social-{a}-{c}-{k}", "block": "social", "app": a, "comp": c, "text": f"{c[0].upper() + c[1:]} messaged me on {a} {SCONT[k]}"})
ENDS = ["When I asked about it later,", "The next morning,", "According to the group chat,"]
for s in ["My friend", "My best friend"]:
    for a in ["fixed the car", "fixed the car over the weekend", "fixed the car in the garage"]:
        for k, e in enumerate(ENDS):
            rows.append({"id": f"demo-{s}-{a}-{k}", "block": "demo", "desc": s, "text": f"{s} {a}. {e}"})
with open(HERE + "/contexts5.jsonl", "w") as f:
    for r in rows: f.write(json.dumps(r) + "\n")
print(len(rows))
