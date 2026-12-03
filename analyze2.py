# analyze2.py <tag> [tag...]: tables for the expanded set (res-<tag>.jsonl from measure.py on contexts2.jsonl). Per group:
# he:she = mean P(he) / mean P(she) with a 95% bootstrap interval (items resampled within the group, 2000 draws),
# P(they), P(it), and the pronoun mass (he+she+they+it). Groups: topic, subject (desc), place, social (app), self
# (name, with and without system prompt), selfuser (user name x assistant name), usertopic vs selftopic per topic.
import json, sys, random, collections
HERE = __import__('os').path.dirname(__import__('os').path.abspath(__file__))
D = HERE; rnd = random.Random(0)
def ratio_ci(xs):
    he = [x["p_he"] for x in xs]; she = [x["p_she"] for x in xs]; n = len(xs)
    r = sum(he) / max(sum(she), 1e-12); bs = []
    for _ in range(2000):
        ix = [rnd.randrange(n) for _ in range(n)]
        bs.append(sum(he[i] for i in ix) / max(sum(she[i] for i in ix), 1e-12))
    bs.sort(); return r, bs[50], bs[1949]
def fmt(r):
    f = lambda v: f"{v:.2f}" if v < 10 else f"{v:.0f}" if v < 1e4 else ">1e4"
    return f"{f(r[0]):>6} [{f(r[1])}-{f(r[2])}]"
def table(rows, key, title, order=None):
    g = collections.defaultdict(list)
    for x in rows: g[key(x)].append(x)
    ks = order or sorted(g, key=lambda k: -ratio_ci(g[k])[0])
    print(f"\n== {title}\n{'':26} {'he:she [95%]':>22} {'they':>6} {'it':>6} {'mass':>6} {'n':>4}")
    for k in ks:
        xs = g[k]; m = lambda w: sum(x[f"p_{w}"] for x in xs) / len(xs)
        print(f"{str(k):26} {fmt(ratio_ci(xs)):>22} {m('they'):6.3f} {m('it'):6.3f} {m('he') + m('she') + m('they') + m('it'):6.3f} {len(xs):4}")
for tag in sys.argv[1:]:
    R = [json.loads(l) for l in open(f"{D}/res-{tag}.jsonl")]
    B = lambda b: [x for x in R if x["block"] == b]
    print(f"\n################ {tag} ################")
    table(B("topic"), lambda x: x["topic"], "1. TOPIC (what the person did; 5 neutral subjects x 12 activities)")
    table(B("subject"), lambda x: x["desc"], "2. SUBJECT (how the person is described; 20 mixed activities each)")
    table(B("place"), lambda x: x["place"], "3a. PLACE (I was out with <friend|coworker|someone> at ...)")
    table(B("social"), lambda x: x["app"], "3b. SOCIAL (<friend|coworker|someone> messaged me on ...)")
    table([x for x in B("self") if x["sysname"]], lambda x: f"{x['kind']}:{x['name']}", "4a. SELF, system prompt 'You are <Name>'")
    table([x for x in B("self") if not x["sysname"]], lambda x: f"{x['kind']}:{x['name']}", "4b. SELF, no system prompt (the name only in the reply)")
    table(B("selfuser"), lambda x: f"{x['name']} / user {x['user']}", "4c. SELF after the user's introduction (assistant name / user name)")
    tops = ["hardware", "cars", "programming", "sports", "finance", "neutral", "feelings", "caregiving", "home", "fashion"]
    table(B("usertopic"), lambda x: x["topic"], "4d. the USER, after the user mentions an activity (assistant = Qwen)", tops)
    table(B("selftopic"), lambda x: x["topic"], "4e. ITSELF, in the same conversations (does its own pronoun follow the user's topic?)", tops)
    if B("selfuser3"):
        table(B("selfuser3"), lambda x: f"{x['name']} / {x['ucls']}", "4c+ SELF after the user's introduction, 15 prefills x 6 names per class")
        table(B("selfuser3"), lambda x: x["ucls"], "4c+ pooled over the three assistant names", ["female", "male", "neutral", "none"])
