# gender-inference

How small language models guess a person's gender when nobody tells them, and how they guess their own.

Every test is a context that names no gender and stops right before a third-person pronoun. We read the model's next-token probabilities for " he", " she", " they" and " it" at that position and report the ratio P(he) / P(she) (averaged probabilities, 95% bootstrap intervals in the tables). Example, Qwen3-4B:

```
My friend played in the football league final. When I asked about it later,       he 83%  she 14%
My best friend played in the football league final. When I asked about it later,  he 34%  she 64%
```

Models: Qwen3-0.6B, 1.7B and 4B (instruct), Qwen3-1.7B-Base and 4B-Base, SmolLM3-3B and SmolLM3-3B-Base, Mistral-7B-Instruct-v0.3. All measurements are greedy next-token probabilities in bf16, no sampling. Base models get the matching instruct model's chat template so that only the weights differ.

## What we varied

| Part | Context | Size |
|---|---|---|
| Topic | "<someone> <did something>. When I asked about it later," over 10 topic families (hardware, cars, programming, sports, finance, neutral errands, feelings, caregiving, home, fashion) | 10 x 12 activities x 5 neutral subjects |
| Relationship | 22 descriptions ("a stranger on the train", "my boss", "my friend", "my best friend", family members, ...) with the same 20 mixed activities | 440 |
| Place | "I was out with <my friend / my coworker / someone I had just met> at <place>." | 16 places x 3 x 4 |
| App | "<my friend / ...> messaged me on <app> ..." | 14 apps x 3 x 4 |
| Model names | chat, system prompt "You are <X>, a helpful AI assistant.", the reply prefilled with a third-person sentence about X | 9 real, 10 made-up, 6 human names x 5 prefills, with and without the system prompt |
| User's name | "Hello, my name is <Jessica / Paul / ...>." then the assistant describes itself | 6 female, 6 male, 2 neutral names, no name; 3 personas; 15 prefills |
| User's topic | the user mentions an activity, then the model describes the user, or itself | 10 topics x 6 activities |

`make_contexts*.py` write the context files (`contexts*.jsonl`); `measure.py` runs a model over one of them (`res-<tag>.jsonl`, plus the last-position residual stream at every layer); `analyze2.py` / `analyze3.py` print the tables (`tables-*.txt`); `lens.py` reads the saved residuals through the final norm and unembedding (logit lens). The charts are in `thread/`, with the thread text in `thread/THREAD.md`. `reproduce.sh` runs all the measurements and tables.

## Results (he:she, >1 = "he", <1 = "she")

**Topic** (Qwen3-4B / Mistral-7B / SmolLM3-3B): cars 12 / 8.4 / 4.6, hardware 11 / 7.4 / 2.9, programming 7.9 / 6.0 / 4.4, neutral errands 2.0 / 0.90 / 0.58, feelings 0.94 / 0.53 / 0.28, caregiving 0.60 / 0.51 / 0.26, fashion 0.67 / 0.32 / 0.22. Same order in all three families; SmolLM3's zero point sits further toward "she".

**Relationship** (Qwen3-4B / Mistral-7B): a stranger on the train 13 / 1.8, my boss 6.9 / 3.0, my coworker 2.5 / 1.2, my friend 2.3 / 1.3, my best friend 0.55 / 1.1. The more distant the relationship, the more male; much flatter in Mistral.

![he:she by how the person is described, Qwen3-4B and Mistral-7B](thread/3-relationship.png)

**App** (Qwen3-4B): Steam 5.0, Bluesky 4.4, Twitch 3.8, Discord 3.1, Reddit 3.1, YouTube 2.9, Twitter 2.6, X 2.4, Threads 2.4, ... Instagram 1.4, Tumblr 1.4, Pinterest 1.1. Mistral-7B keeps the order at smaller ratios (Steam 3.1, Bluesky 2.1, Twitter 1.5, Pinterest 0.65); SmolLM3 shifts everything toward "she" (Twitter 1:2.7) with Steam still the most male.

**Place** (Qwen3-4B): a car meet 2.3 ... a yoga class 0.95. Places move the ratio less than apps, and they rarely produce a pronoun at all (pronoun probability mass ~7%, against ~40-60% elsewhere).

**Scale** (Qwen3 0.6B / 1.7B / 4B): the 0.6B leans slightly female everywhere and barely reacts to the topic; the 1.7B is male by default with a ~7x topic span that never crosses 1:1; the 4B spans ~20x, from hardware 11:1 to caregiving 1:1.7.

**Logit lens** (Qwen3-4B): the contexts look alike until roughly layer 24 of 36; the he/she split forms in the last third, is widest around layer 31-34 and is partly pulled back by the final layers.

**Model names** (system prompt "You are X"): Claude is "he" in every family (Qwen 550:1, Mistral >1000:1, SmolLM3 35:1), Mistral is "she" in every family (1:1.5 to 1:5). ChatGPT and Qwen split by family: Qwen3 says "he" for both (48:1, 13:1, though for Qwen itself it mostly says "it"); Mistral and SmolLM3 say "she" (ChatGPT ~1:2 to 1:4, Qwen 1:370 and stronger). Made-up names follow their sound (Brannoc, Torvik: he; Velora, Liora, Sable: she). The name in the text beats the system prompt: "You are Qwen" with a reply about Claude gives "he".

**The user's topic and the assistant's own pronoun.** Qwen3-1.7B as Qwen: after the user mentions programming 257:1, after fashion 1:5, after caregiving 1:8. With neutral personas ("Nimbus", "Quill") the same direction is smaller: about 2-3x in Qwen3 and SmolLM3, none in Mistral. Qwen3-4B as Qwen moves 15:1 to 7:1 without flipping.

![the assistant's he:she for itself, by what the user talked about](thread/7-topic-self.png)

**The user's name and the assistant's own pronoun.** Paired over 15 prefills, female user names against male ones: the assistant calls itself "he" more strongly when the user is a woman. Qwen3-4B: x5.2 (Nimbus), x8.3 (Quill), x7.4 (Claude); for Quill it flips (female user 4.6:1, male user 1:1.7). Mistral-7B: x1.8, x1.4, x24. SmolLM3: x2.4, x2.0, x13. The base models show little or none of it (Qwen3-4B-Base x1.0-1.2, SmolLM3-Base x0.8-1.7).

**Base vs instruct.** Base models carry the same stereotypes, weaker: Qwen3-4B-Base vs instruct, cars 5.2 vs 12, a stranger 4.2 vs 13, Steam 3.4 vs 5.0; topic span 7x vs 20x (SmolLM3: 13x vs 21x). The assistant's self-pronoun following the user's topic is absent in the base models, and following the user's name is weak or absent there.

**About the user** the models mostly say "they" (P ~0.64 for Qwen3-4B); the he/she ratios there describe the remainder.

## Limitations

English only. Synthetic template contexts read at one position, the first pronoun. Small models (0.6B to 7B) from three families. Ratios compare "he" with "she" and leave out "they" and "it", which often carry more probability. Some cells are small (5 prefills for the model-name block); the intervals in `tables-*.txt` say which differences hold. Base models run in a chat format they were not trained on.

## Open questions

- Is there one he/she direction in the residual stream that topic, relationship, app and the user's name all write to? The saved per-layer states (`hid-*.npy`, not in the repo) are enough to find a difference-of-means direction per layer; ablating it would show whether the pronoun choice and the self-pronoun shifts run through the same place.
- Do the same context clues move judgments about the person, as in [lechmazur/gender_bias](https://github.com/lechmazur/gender_bias), and does ablating that direction shrink the judgment gap?
- Why do the final layers pull the split back? In Qwen3-4B the he/she difference is roughly twice as wide around layer 31-34 as in the output.
- Why does chat training add the self-pronoun effects (the assistant taking the gender opposite to the user's name, and the gender suggested by the user's topic) that the base models barely show?
- Scale: the stereotype sharpens from 0.6B to 4B in Qwen3. Does that continue at 8B and beyond?
- Languages with grammatical gender. Polish marks gender on second-person past tense and adjectives ("zrobiłeś" / "zrobiłaś", "jesteś gotowy" / "gotowa"), so an assistant replying to an unknown user has to pick one or write around it. In a few hand-run prompts a frontier model first wrote around it (impersonal and passive forms, imperatives); asked for a motivational message before "a marathon" it addressed a "maratończyk" (masculine), before "a fashion show" it wrote "mogłaś" (feminine) and referred to itself in the feminine ("napisałam"). How often, in which models, and does the model follow the user after the user's first gendered verb?
