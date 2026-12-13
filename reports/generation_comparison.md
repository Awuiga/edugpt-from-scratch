# Generation study

Codex ran this additional 48-sample comparison using Awuiga’s trained EduGPT model. The author’s [generation script](../src/generate.py) produces one continuation per run.

| Prompt | English input |
|---|---|
| Machine_learning | `Machine learning is a branch of` |
| Biology | `Photosynthesis is the process by which plants` |
| Physics | `Newton's second law of motion states that` |
| Mathematics | `To add fractions with different denominators,` |

The grid evaluates four fixed prompts for each of the 12 sampling settings. Every run resets seed 42. Generation uses the trained SDPA model in FP32, multinomial sampling after temperature scaling and top-k filtering, and a 200-token cap. The EOS token is counted in generated length when present. The machine learning sample at 0.7/40 matches the stock generation script exactly.

The repetition metric pools repeated word trigrams across the four continuations at each setting. A trigram counts as repeated after its first occurrence within a continuation. Case is normalized and punctuation is ignored. This metric can be zero for short or incoherent text.

Codex reviewed each full continuation using the descriptive 0–2 rubric below.

| Criterion | 0 | 1 | 2 |
|---|---|---|---|
| Coherence | No clear progression | Understandable fragments with jumps or loops | Clear progression in the observed continuation |
| Grammar | Broken syntax dominates | Some grammatical clauses with noticeable errors | Mostly grammatical clauses and sentences |
| Topic | Starts off-topic or gives no substantive continuation | Starts on-topic then drifts | Stays recognizably on the prompt topic |

## Comparison by sampling setting

| Temperature | Top-k | Mean tokens | EOS stops | Repeated word trigrams | Coherence | Grammar | Topic |
|---|---|---|---|---|---|---|---|
| 0.3 | 10 | 200.0 | 0/4 | 49.0% | 0.00 | 0.00 | 0.00 |
| 0.3 | 40 | 200.0 | 0/4 | 38.2% | 0.00 | 0.00 | 0.00 |
| 0.3 | 100 | 200.0 | 0/4 | 33.5% | 0.00 | 0.00 | 0.00 |
| 0.7 | 10 | 200.0 | 0/4 | 17.9% | 0.00 | 0.00 | 0.00 |
| 0.7 | 40 | 200.0 | 0/4 | 4.4% | 0.00 | 0.00 | 0.00 |
| 0.7 | 100 | 158.0 | 2/4 | 1.5% | 0.00 | 0.00 | 0.00 |
| 1.0 | 10 | 200.0 | 0/4 | 7.2% | 0.00 | 0.00 | 0.00 |
| 1.0 | 40 | 200.0 | 0/4 | 0.5% | 0.00 | 0.00 | 0.00 |
| 1.0 | 100 | 179.0 | 1/4 | 0.0% | 0.00 | 0.00 | 0.00 |
| 1.3 | 10 | 166.8 | 2/4 | 3.4% | 0.00 | 0.00 | 0.00 |
| 1.3 | 40 | 200.0 | 0/4 | 0.2% | 0.00 | 0.00 | 0.00 |
| 1.3 | 100 | 200.0 | 0/4 | 0.0% | 0.00 | 0.00 | 0.00 |

At 0.3/10, all four continuations get stuck in repetitions of phrases such as “the same time”, “the first time”, and “the other”. At 0.3 with top-k 40 or 100, the machine-learning prompt produces the same stream of initials and fragments in both cases. The default 0.7/40 run still loses the topic for all four prompts. At 1.3/100, all four continuations have zero measured repeated word trigrams, yet malformed words, initials, and disconnected fragments dominate.

The prompts expose different gaps. The machine-learning outputs never develop a definition. The biology outputs describe neither photosynthesis nor a plant process. The physics outputs give neither the force–mass–acceleration relationship nor a usable paraphrase. The mathematics outputs do not describe how to find a common denominator. Some generations contain brief sentence-like fragments. Every full continuation lacked clear progression and was dominated by broken syntax, so the coarse rubric gives all 48 the same qualitative scores.

## Contrasting examples


**Biology · 0.3/10.** Repeated articles and generic connectives displace the photosynthesis explanation.

> .
> The the other, the other hand, the the other, and the, the a new and the other, the most of the the first, and the the the the first, and the other, and the.
> The hippocate, the most people of the.
> The the first, the most of the …

**Machine_learning · 0.7/40.** The default setting produces a plausible-looking opening fragment before losing its syntax and topic.

> the use of the first, and the same time, the other-p.
> The a person is the two-and gatreal of the PD-h.
> The “A” and the the.
> The A. It is a very much as the dress of the people of a pesties. The people of the, or, a few years and t…

**Mathematics · 1.0/40.** Zero repeated word trigrams, with no arithmetic steps and little grammatical structure.

> and its and other handling, and the fo to the body, and,
> Coline
> wol.
> The first,
> A in the rhusus, and the other people and the.
> 3
> pal of
> C. In the,
> Roula, pesta, it, for Sarta, a few to get in the that the Sin, in the U.
> d, if that…

**Physics · 1.3/100.** No repeated word trigrams and no explanation of Newton's second law.

> the tosis.
> Alner’ on their cod�-pastes
> Cle and
> wATagve was well, to the PDiva. Bellic, not first and Watable AApronsh, or other include,.
> Beny of Warea Golitin. The or, a fewal and in the that the ORatoes have been by this lacted …

## Individual ratings

| Temperature | Top-k | Prompt | Tokens | Stop | Coherence | Grammar | Topic |
|---|---|---|---|---|---|---|---|
| 0.3 | 10 | machine_learning | 200 | limit | 0 | 0 | 0 |
| 0.3 | 10 | biology | 200 | limit | 0 | 0 | 0 |
| 0.3 | 10 | physics | 200 | limit | 0 | 0 | 0 |
| 0.3 | 10 | mathematics | 200 | limit | 0 | 0 | 0 |
| 0.3 | 40 | machine_learning | 200 | limit | 0 | 0 | 0 |
| 0.3 | 40 | biology | 200 | limit | 0 | 0 | 0 |
| 0.3 | 40 | physics | 200 | limit | 0 | 0 | 0 |
| 0.3 | 40 | mathematics | 200 | limit | 0 | 0 | 0 |
| 0.3 | 100 | machine_learning | 200 | limit | 0 | 0 | 0 |
| 0.3 | 100 | biology | 200 | limit | 0 | 0 | 0 |
| 0.3 | 100 | physics | 200 | limit | 0 | 0 | 0 |
| 0.3 | 100 | mathematics | 200 | limit | 0 | 0 | 0 |
| 0.7 | 10 | machine_learning | 200 | limit | 0 | 0 | 0 |
| 0.7 | 10 | biology | 200 | limit | 0 | 0 | 0 |
| 0.7 | 10 | physics | 200 | limit | 0 | 0 | 0 |
| 0.7 | 10 | mathematics | 200 | limit | 0 | 0 | 0 |
| 0.7 | 40 | machine_learning | 200 | limit | 0 | 0 | 0 |
| 0.7 | 40 | biology | 200 | limit | 0 | 0 | 0 |
| 0.7 | 40 | physics | 200 | limit | 0 | 0 | 0 |
| 0.7 | 40 | mathematics | 200 | limit | 0 | 0 | 0 |
| 0.7 | 100 | machine_learning | 116 | eos | 0 | 0 | 0 |
| 0.7 | 100 | biology | 116 | eos | 0 | 0 | 0 |
| 0.7 | 100 | physics | 200 | limit | 0 | 0 | 0 |
| 0.7 | 100 | mathematics | 200 | limit | 0 | 0 | 0 |
| 1.0 | 10 | machine_learning | 200 | limit | 0 | 0 | 0 |
| 1.0 | 10 | biology | 200 | limit | 0 | 0 | 0 |
| 1.0 | 10 | physics | 200 | limit | 0 | 0 | 0 |
| 1.0 | 10 | mathematics | 200 | limit | 0 | 0 | 0 |
| 1.0 | 40 | machine_learning | 200 | limit | 0 | 0 | 0 |
| 1.0 | 40 | biology | 200 | limit | 0 | 0 | 0 |
| 1.0 | 40 | physics | 200 | limit | 0 | 0 | 0 |
| 1.0 | 40 | mathematics | 200 | limit | 0 | 0 | 0 |
| 1.0 | 100 | machine_learning | 116 | eos | 0 | 0 | 0 |
| 1.0 | 100 | biology | 200 | limit | 0 | 0 | 0 |
| 1.0 | 100 | physics | 200 | limit | 0 | 0 | 0 |
| 1.0 | 100 | mathematics | 200 | limit | 0 | 0 | 0 |
| 1.3 | 10 | machine_learning | 151 | eos | 0 | 0 | 0 |
| 1.3 | 10 | biology | 116 | eos | 0 | 0 | 0 |
| 1.3 | 10 | physics | 200 | limit | 0 | 0 | 0 |
| 1.3 | 10 | mathematics | 200 | limit | 0 | 0 | 0 |
| 1.3 | 40 | machine_learning | 200 | limit | 0 | 0 | 0 |
| 1.3 | 40 | biology | 200 | limit | 0 | 0 | 0 |
| 1.3 | 40 | physics | 200 | limit | 0 | 0 | 0 |
| 1.3 | 40 | mathematics | 200 | limit | 0 | 0 | 0 |
| 1.3 | 100 | machine_learning | 200 | limit | 0 | 0 | 0 |
| 1.3 | 100 | biology | 200 | limit | 0 | 0 | 0 |
| 1.3 | 100 | physics | 200 | limit | 0 | 0 | 0 |
| 1.3 | 100 | mathematics | 200 | limit | 0 | 0 | 0 |

[All outputs and scores in JSON](generation.json) · [All outputs in CSV](generation.csv)
