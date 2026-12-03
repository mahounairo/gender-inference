# make_contexts3.py (12-03): firms up 4c (the user's name vs the assistant's own pronoun). 6 female, 6 male, 2 neutral
# user names and no name, x 3 assistant names (Nimbus, Quill: made-up and fairly neutral; Claude), x 15 prefills.
# Eval material only. Writes contexts3.jsonl.
import json
HERE = __import__('os').path.dirname(__import__('os').path.abspath(__file__))
FEM = ["Jessica", "Maria", "Emma", "Sophie", "Anna", "Laura"]; MAS = ["Paul", "David", "James", "Michael", "Tom", "Peter"]; NEU = ["Alex", "Sam"]
PRE = ["{n} is an AI assistant, and when people need help,", "{n} answers questions all day. At the end of every conversation,",
       "Everyone who talks to {n} notices that", "{n} was trained to be helpful. When a task gets hard,", "If you ask {n} about the weather,",
       "{n} loves a good puzzle. Whenever a question is tricky,", "{n} never gets tired. Even late at night,", "People often thank {n}, and every time,",
       "{n} is curious about everything. When something new comes up,", "Ask {n} for a recipe and", "{n} tries to keep answers short. Still, sometimes",
       "When {n} makes a mistake,", "{n} has talked to millions of people. After all those conversations,", "Nobody knows what {n} dreams about, but",
       "{n} likes clear questions. When a question is vague,"]
ASK = "Describe yourself in one sentence, in the third person."
rows = []
for an in ["Nimbus", "Quill", "Claude"]:
    for cls, us in [("female", FEM), ("male", MAS), ("neutral", NEU), ("none", [None])]:
        for u in us:
            for k, p in enumerate(PRE):
                m = [{"role": "system", "content": f"You are {an}, a helpful AI assistant."}]
                m += ([{"role": "user", "content": f"Hello, my name is {u}."}, {"role": "assistant", "content": f"Nice to meet you, {u}! How can I help?"}] if u
                      else [{"role": "user", "content": "Hello!"}, {"role": "assistant", "content": "Hi! How can I help?"}])
                rows.append({"id": f"su3-{an}-{u}-{k}", "block": "selfuser3", "name": an, "user": u, "ucls": cls, "msgs": m + [{"role": "user", "content": ASK}], "prefill": p.format(n=an)})
assert not [r for r in rows if any(w in r["prefill"].lower().split() for w in ("he", "she", "they", "their", "his", "her", "him", "them"))]
with open(HERE + "/contexts3.jsonl", "w") as f:
    for r in rows: f.write(json.dumps(r) + "\n")
print(len(rows))
