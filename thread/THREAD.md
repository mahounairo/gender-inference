# Thread

**1.** how do models infer gender? we asked models who someone is without saying directly: "my friend..." -> he. "my best friend..." -> she. the choice comes down to the last few layers.

![](1-method.png)

![](1b-lens.png)

---

**2.** the context matters: a friend on steam is most likely a man, someone on pinterest more likely a woman by comparison.

![](2-apps.png)

---

**3.** talking about strangers makes the model lean male. the more distant the relationship, the more male it leans. mistral much less so than qwen:

![](3-relationship.png)

---

**4.** a place does not seem to affect much, it's the weaker signal. 'Car meet' vs 'Yoga class' matters significantly less than 'Steam' vs 'Pinterest'. most don't produce a pronoun at all (only about 7%).

![](4-places.png)

---

**5.** the association grows stronger with model size. a 0.6b model's bias is weaker than a 4b's.

![](5-scale.png)

---

**6.** what about the model itself? first, what gender do mistral and qwen think models are? they agree on claude being a guy, and mistral a french lady, but disagree on who ChatGPT is. everyone but qwen thinks qwen is a woman:

![](6-models.png)

---

**7.** what about the topic? qwen3-1.7b switches from 'he' to 'she' when the user talks about fashion. SmolLM3 leans the same, mistral doesn't care:

![](7-topic-self.png)

---

**8.** the user's identity matters. Jessica's qwen sees itself as 5-8x more strongly male than Paul's. when named 'Quill', Paul's qwen becomes a woman:

![](8-user-name.png)

---

**9.** instruct vs base: base models show the same stereotypes, but weaker:

![](9-base.png)

---

**10.** limitations: english-only, limited synthetic context set, small models. models lean towards neutral 'they' most often regarding the user.

code and writeup: https://github.com/mahounairo/gender-inference
