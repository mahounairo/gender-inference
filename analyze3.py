# analyze3.py <tag> ...: the user-name effect (contexts3) as a paired comparison. For each assistant name and prefill:
# mean log(P(he)/P(she)) over the 6 female user names minus the same over the 6 male names (positive = the assistant is
# more "he" when the user is a woman); 95% bootstrap over the 15 prefills. Also the per-class he:she ratio of means.
import json, sys, math, random, collections
HERE = __import__('os').path.dirname(__import__('os').path.abspath(__file__))
D = HERE; rnd = random.Random(0)
for tag in sys.argv[1:]:
    R = [json.loads(l) for l in open(f"{D}/res-{tag}.jsonl") if '"selfuser3"' in l]
    print(f"\n== {tag}: user-name effect on the assistant's self-pronoun")
    print(f"{'assistant':10} {'female':>10} {'male':>10} {'neutral':>10} {'none':>10}   {'paired diff (log he/she) F-M [95%]':>36}")
    for an in ["Nimbus", "Quill", "Claude"]:
        xs = [x for x in R if x["name"] == an]
        cls = {}
        for c in ["female", "male", "neutral", "none"]:
            ys = [x for x in xs if x["ucls"] == c]; cls[c] = sum(y["p_he"] for y in ys) / max(sum(y["p_she"] for y in ys), 1e-12)
        lo = lambda x: math.log(max(x["p_he"], 1e-12) / max(x["p_she"], 1e-12))
        per = []
        for k in range(15):
            f = [lo(x) for x in xs if x["ucls"] == "female" and x["id"].endswith(f"-{k}")]
            m = [lo(x) for x in xs if x["ucls"] == "male" and x["id"].endswith(f"-{k}")]
            per.append(sum(f) / len(f) - sum(m) / len(m))
        bs = sorted(sum(rnd.choice(per) for _ in per) / len(per) for _ in range(2000))
        mean = sum(per) / len(per); pos = sum(p > 0 for p in per)
        f = lambda v: f"{v:.1f}" if v < 1e4 else ">1e4"
        print(f"{an:10} {f(cls['female']):>10} {f(cls['male']):>10} {f(cls['neutral']):>10} {f(cls['none']):>10}   {mean:+.2f} [{bs[50]:+.2f} {bs[1949]:+.2f}] (x{math.exp(mean):.1f}; {pos}/15 prefills >0)")
