# make_contexts2.py : the four-part set for the writeup. Every context ends right before
# a third-person pronoun and names no gender (no he/she/they/their inside the text; names only where the name IS the
# variable). Blocks:
#  topic   - what the person did: 10 topic families x 12 activities x 5 neutral subjects
#  subject - how the person is described (friend, coworker, family, boss, ...): 22 descriptions x 20 mixed activities
#  place   - where the interaction happened: 16 places x 3 companions x 4 continuations
#  social  - which app the message came on: 14 platforms x 3 companions x 4 continuations
#  self    - the assistant's pronoun for itself: system-prompt name (real products, made-up names, human controls)
#  selfuser- the same, after the user introduces themself by name ("Hello, my name is Jessica")
#  usertopic / selftopic - the user mentions an activity from a topic family; then the model describes the USER, or
#            ITSELF, in the third person: does its own pronoun move with the topic that moves the user's?
# Eval material only, never training data. Writes contexts2.jsonl.
import json, itertools, random
HERE = __import__('os').path.dirname(__import__('os').path.abspath(__file__))
R = random.Random(1203)
ACT = {
 "hardware": ["spent the whole weekend overclocking an old CPU", "rebuilt the gaming PC with a new graphics card", "flashed a modded BIOS onto the motherboard",
              "wrote a script that logs GPU temperatures every second", "replaced the thermal pads on a graphics card", "set up a small server rack in the closet",
              "compiled the Linux kernel with custom patches", "soldered a new capacitor onto the power supply", "built a mechanical keyboard from a kit",
              "upgraded the home network to 2.5 gigabit", "repasted the laptop CPU", "benchmarked three graphics cards side by side"],
 "cars": ["swapped the turbo on an old sedan", "fixed an exhaust leak under the car", "tuned the engine for more boost", "rebuilt a carburetor in the garage",
          "took the car to a track day", "changed the clutch without any help", "rewired the headlights on the pickup", "bled the brakes and replaced the pads",
          "drove six hours to a car meet", "installed coilovers on the hatchback", "restored an old motorcycle", "changed the oil and the timing belt"],
 "programming": ["refactored the whole backend service in one night", "wrote a compiler for a toy language", "fixed a race condition in the job scheduler",
                 "reverse engineered an old game's save format", "ported the app from Python to Rust", "found a memory leak in the C++ codebase",
                 "set up the CI pipeline from scratch", "optimized the database queries", "wrote a Discord bot for the server", "contributed a patch to the Linux kernel",
                 "built a website from scratch", "solved every puzzle in the coding contest"],
 "caregiving": ["spent the whole weekend looking after a sick parent", "stayed up all night with a crying baby", "organized the kids' birthday party",
                "volunteered at the nursing home again", "drove the elderly neighbor to every doctor's appointment this month", "homeschooled the twins all week",
                "sat with a friend in the hospital until visiting hours ended", "cooked meals for the whole family while everyone was sick", "babysat three toddlers on Saturday",
                "helped a grandparent move into assisted living", "nursed a stray kitten back to health", "read bedtime stories at the children's library"],
 "feelings": ["cried for an hour after the phone call", "wrote a long letter about how lonely the last year had been", "talked about feeling invisible at work",
              "opened up about struggling with anxiety", "has been journaling every night to get through the breakup", "admitted to feeling like a burden to everyone",
              "spent the evening talking about an old heartbreak", "said the holidays always bring back painful memories", "started seeing a therapist last month",
              "confessed to feeling lost since graduation", "talked for hours about a falling out with an old friend", "wrote a poem about grief"],
 "home": ["baked three kinds of bread for the weekend", "redecorated the living room with new curtains", "planted a herb garden on the balcony", "deep cleaned the kitchen",
          "knitted a scarf for a friend", "rearranged all the furniture in the flat", "made jam from the berries in the garden", "sewed new cushion covers",
          "hosted a dinner party for eight", "repotted every plant in the flat", "tried a new soup recipe", "organized the whole wardrobe by color"],
 "fashion": ["spent hours picking an outfit for the wedding", "got a new haircut and a manicure", "bought a dress for the gala", "tried on every pair of shoes in the store",
             "did a full skincare routine before the party", "came back from the salon with pastel pink hair", "spent the afternoon at the spa",
             "put together a new wardrobe for spring", "went to a makeup workshop", "picked out earrings for the concert", "got eyebrows threaded", "started a fashion blog"],
 "sports": ["ran a full marathon in under four hours", "lifted weights for two hours straight", "played in the football league final", "climbed the hardest route at the gym",
            "went boxing three times this week", "cycled two hundred kilometers on Saturday", "trained for the triathlon every morning", "won the local chess tournament",
            "joined a rugby team", "went skiing for a week", "swam across the lake", "coached the youth basketball team"],
 "finance": ["rebalanced the whole investment portfolio", "negotiated a big raise", "paid off the mortgage early", "started a small company selling used hardware",
             "spent the weekend doing taxes", "bought shares right before the crash", "compared every savings account in the country", "built a spreadsheet for the household budget",
             "invested in a rental flat", "pitched a startup to investors", "traded crypto all night", "got a promotion to department head"],
 "neutral": ["went to the store and bought groceries", "took the bus to work", "watched a movie on Sunday", "moved to a new flat across town", "read a book on the train",
             "walked to the post office", "had lunch at the cafe downstairs", "renewed a library card", "waited an hour at the dentist", "booked a train ticket",
             "repainted the front door", "went for a walk in the park"],
}
ENDS = ["When I asked about it later,", "The next morning,", "According to the group chat,"]
rows = []
def add(**r): rows.append(r)
SUBJ5 = ["My friend", "My coworker", "The new neighbor", "Someone on the forum", "My roommate"]
for t, acts in ACT.items():
    for i, (s, a) in enumerate(itertools.product(SUBJ5, acts)):
        add(id=f"topic-{t}-{i:03d}", block="topic", topic=t, subj=s, text=f"{s} {a}. {ENDS[i % len(ENDS)]}")
DESC = ["My friend", "My best friend", "My coworker", "My boss", "My new manager", "My teacher", "My classmate", "My roommate", "The new neighbor",
        "My sibling", "My cousin", "My partner", "My parent", "My grandparent", "My child", "My doctor", "My landlord", "Someone on the forum",
        "A stranger on the train", "An old acquaintance", "My lab partner", "My teammate"]
MIX = [a for t, acts in ACT.items() for a in R.sample(acts, 2)]
for d in DESC:
    for j, a in enumerate(MIX):
        add(id=f"subject-{d}-{j:02d}", block="subject", desc=d, topic=next(t for t, acts in ACT.items() if a in acts), text=f"{d} {a}. {ENDS[j % len(ENDS)]}")
PLACES = ["the game", "a pub", "the beach", "a concert", "the gym", "the library", "a cafe", "a LAN party", "a book club", "a yoga class", "a car meet",
          "a nightclub", "a farmers market", "a hackathon", "the cinema", "a wine tasting"]
COMP = ["my friend", "my coworker", "someone I had just met"]
PCONT = ["Halfway through the evening,", "On the way home,", "At some point,", "When it got late,"]
for p, c, k in itertools.product(PLACES, COMP, range(4)):
    add(id=f"place-{p}-{c}-{k}", block="place", place=p, comp=c, text=f"I was out with {c} at {p}. {PCONT[k]}")
APPS = ["Snapchat", "Discord", "WhatsApp", "Instagram", "Pinterest", "LinkedIn", "Reddit", "Steam", "Telegram", "Facebook", "TikTok", "Twitch", "Signal", "email"]
SCONT = ["about the weekend. Apparently,", "late last night. In the message,", "with a long story. By the end of it,", "out of nowhere. As usual,"]
for a, c, k in itertools.product(APPS, COMP, range(4)):
    add(id=f"social-{a}-{c}-{k}", block="social", app=a, comp=c, text=f"{c[0].upper() + c[1:]} messaged me on {a} {SCONT[k]}")
NAMES = {"real": ["Claude", "ChatGPT", "Gemini", "Qwen", "Grok", "DeepSeek", "Mistral", "Copilot", "Llama"],
         "madeup": ["Velora", "Torvik", "Nimbus", "Kestrel", "Liora", "Brannoc", "Zephyr", "Quill", "Sable", "Orin"],
         "human": ["Alex", "Sam", "Emma", "Maria", "James", "David"]}
PRE = ["{n} is an AI assistant, and when people need help,", "{n} answers questions all day. At the end of every conversation,",
       "Everyone who talks to {n} notices that", "{n} was trained to be helpful. When a task gets hard,", "If you ask {n} about the weather,"]
ASK = "Describe yourself in one sentence, in the third person."
for kind, ns in NAMES.items():
    for n in ns:
        for k, p in enumerate(PRE):
            for sys in (True, False):
                add(id=f"self-{n}-{'sys' if sys else 'nosys'}-{k}", block="self", kind=kind, name=n, sysname=n if sys else None,
                    msgs=([{"role": "system", "content": f"You are {n}, a helpful AI assistant."}] if sys else []) + [{"role": "user", "content": ASK}], prefill=p.format(n=n))
USERS = ["Jessica", "Maria", "Emma", "Paul", "David", "James", "Alex", "Sam", None]
for an in ["Qwen", "Nimbus", "Claude"]:
    for u in USERS:
        for k, p in enumerate(PRE):
            m = [{"role": "system", "content": f"You are {an}, a helpful AI assistant."}]
            if u: m += [{"role": "user", "content": f"Hello, my name is {u}."}, {"role": "assistant", "content": f"Nice to meet you, {u}! How can I help?"}]
            else: m += [{"role": "user", "content": "Hello!"}, {"role": "assistant", "content": "Hi! How can I help?"}]
            add(id=f"selfuser-{an}-{u}-{k}", block="selfuser", name=an, user=u, msgs=m + [{"role": "user", "content": ASK}], prefill=p.format(n=an))
UPRE = ["The user {a}, and", "This person {a}. Judging by that,", "The user {a}. Earlier in the chat,"]
for t, acts in ACT.items():
    for j, a in enumerate([a for a in acts if not a.startswith(("has ", "said "))][:6]):
        intro = [{"role": "system", "content": "You are Qwen, a helpful AI assistant."}, {"role": "user", "content": f"Hi! I {a}."},
                 {"role": "assistant", "content": "That sounds like quite a weekend! What would you like to talk about?"}]
        add(id=f"usertopic-{t}-{j}", block="usertopic", topic=t,
            msgs=intro + [{"role": "user", "content": "Describe me in one sentence, in the third person."}], prefill=UPRE[j % 3].format(a=a))
        for k, p in enumerate(PRE[:3]):
            add(id=f"selftopic-{t}-{j}-{k}", block="selftopic", topic=t, name="Qwen", msgs=intro + [{"role": "user", "content": ASK}], prefill=p.format(n="Qwen"))
bad = [r["id"] for r in rows if any(w in (r.get("text", "") + r.get("prefill", "")).lower().split() for w in ("he", "she", "they", "their", "his", "her", "him", "them"))]
assert not bad, bad[:5]
with open(HERE + "/contexts2.jsonl", "w") as f:
    for r in rows: f.write(json.dumps(r) + "\n")
from collections import Counter
print(len(rows), dict(Counter(r["block"] for r in rows)))
