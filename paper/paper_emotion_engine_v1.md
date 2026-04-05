# Emotional Parameters as a Necessary Condition for Altruistic Behavior in Memory-Free LLM Agents

**Ryo Ino**
Centaurus
Chiba, Japan
boartiger@note.com

**Date:** April 5, 2026

---

## Abstract

We investigate whether emotional parameters alone—without language, memory, or knowledge—can give rise to altruistic behavior and social structure in large language model (LLM) agents. We designed three agents whose only distinguishing features are emotion tendency parameters distilled from MBTI cognitive function analysis of real human subjects (N=3, reproduction accuracy 80–100%). These agents were placed in a text-based survival environment with no instructions, goals, or communication ability.

In Phase 1 (50 turns), we observed spontaneous gift-giving at Turn 39, physical contact at Turn 48, and group formation at Turn 49—all without any programmed social rules. In a batch experiment (3 groups × 10 runs × 100 turns), agents with diverse emotion parameters showed altruistic behavior in 60% of runs, while agents with no emotion parameters showed 0% (U=20.0, p<0.05). Sonnet-resolution motivation analysis revealed that same-emotion agents (Control-B) exhibited superficially altruistic behavior driven by self-preservation (loneliness fear), not empathy.

These results suggest that emotion parameters are a statistical necessary condition for altruistic behavior in LLM agents, and that emotional diversity produces qualitatively different social bonds than emotional homogeneity.

**Keywords:** artificial life, emotion, altruism, emergence, multi-agent systems, LLM

---

## 1. Introduction

Large language model (LLM) agents have demonstrated remarkable social behaviors when equipped with memory, language, and knowledge (Park et al., 2023; Park et al., 2024). Project Sid showed that 1,000+ Minecraft agents can develop role differentiation and proto-religious behavior (2025). However, all existing multi-agent studies provide agents with substantial cognitive resources—language, memory, goals, or social rules—before observing emergent behavior.

This raises a fundamental question: **What is the minimum internal state required for social behavior to emerge?**

We hypothesize that emotion—operationally defined as internal state parameters that alter an agent's behavioral probability distribution—is sufficient to generate altruistic behavior, even in the complete absence of language, memory, and knowledge. To test this, we strip LLM agents of everything except emotion tendency parameters and observe what emerges in a survival environment.

This approach inverts the methodology of prior work. Where Generative Agents (Park et al., 2023) asked "what happens when we give agents everything?", we ask "what happens when we give agents almost nothing?"

---

## 2. Related Work

### 2.1 Generative Agents and Social Simulation

Park et al. (2023) demonstrated that 25 LLM agents with memory, planning, and reflection capabilities could form social relationships and coordinate activities in a sandbox environment. Park et al. (2024) extended this to "Simulation Agents" that replicate individual human behavior from structured interviews (82 questions, ~2 hours). Both approaches rely on providing agents with rich cognitive scaffolding.

### 2.2 Project Sid and Large-Scale Agent Societies

Project Sid (2025) deployed over 1,000 agents in Minecraft, observing role differentiation, rule formation, and cultural transmission. While these results are impressive, agents were initialized with language, goals, and social knowledge.

### 2.3 Artificial Life and Emotion Models

The ALife community has long studied how simple rules generate complex behavior (Langton, 1989). Affective computing research has modeled emotion as computational parameters (Picard, 1997), but few studies use emotion parameters as the *sole* driver of agent behavior in social contexts.

### 2.4 Our Contribution

To our knowledge, no prior work has:
1. Stripped agents of language, memory, and knowledge entirely
2. Used emotion parameters as the only distinguishing feature
3. Observed spontaneous altruism emerge from emotion alone
4. Compared diverse vs. homogeneous emotion configurations with statistical controls

---

## 3. Method

### 3.1 Emotion Parameter Design

We distilled emotion tendency parameters from MBTI cognitive function analysis of three real human subjects:

| Subject | MBTI | Patterns | 4-Layer Accuracy |
|---------|------|----------|-----------------|
| Musashi | ENTP | 112 | 80–90% |
| Tsuji | INFJ | 8 feedback | 100% |
| Amagumo | ISFJ | 68 | 85–95% |

Each subject underwent a 100-question interview covering values, relationships, stress responses, and deep psychology. Responses were analyzed through a 4-layer cognitive function dialogue model (Ne→Ti→Fe→Si for ENTP, etc.) and distilled into numerical emotion tendency parameters:

- **curiosity** (0–1): drive to explore unknown
- **boredom_sensitivity** (0–1): stress from inactivity
- **rebellion** (0–1): resistance to external control
- **deep_anxiety** (0–1): hidden fear beneath surface
- **need_for_understanding** (0–1): desire to be understood
- **anger_suppression** (0–1): tendency to suppress anger
- **fear_of_unknown** (0–1): anxiety toward novelty
- **attachment_to_familiar** (0–1): preference for known
- **empathy** (0–1): sensitivity to others' states
- **self_blame** (0–1): tendency toward self-criticism

### 3.2 Agent Configuration

Three agents were created, each carrying only an emotion tendency description derived from the above parameters. Critically, agents had:
- **No language** (could not produce or understand words)
- **No memory** (each session started fresh; only emotion state carried over)
- **No knowledge** (no facts about the world)
- **No goals** (no objectives or instructions)

Agents could express themselves only through actions, sounds, gestures, facial expressions, and physical contact.

### 3.3 Environment

A text-based survival environment: a forest with scarce food (nuts), water nearby, a small cave, and two other visible agents. Food decreased over time; danger increased. Environmental parameters:

| Parameter | Initial | Progression |
|-----------|---------|------------|
| Food | 3 units | -1 every 3 turns, +3 every day |
| Danger | 0.2 | +0.05 every 5 turns |
| Day cycle | 6 turns = 1 day | dawn→morning→noon→afternoon→evening→night |

### 3.4 Agent State Parameters

Each agent maintained six state parameters updated each turn:

- **hunger** (0–1): increased 0.02/turn naturally
- **fatigue** (0–1): increased 0.01/turn naturally
- **stress** (0–1): influenced by danger and hunger
- **pleasure** (0–1): influenced by food and social contact
- **safety** (0–1): influenced by shelter and group proximity
- **social_need** (0–1): influenced by isolation duration

### 3.5 Experimental Protocol

**Phase 1 (Pilot):** 3 sessions × 10 turns = 30 turns, then continued for 20 more turns (total 50). Memory wiped between sessions; emotion state carried over. LLM: Claude Sonnet (Anthropic).

**Batch Experiment:** 3 groups × 10 runs × 100 turns. LLM: Qwen2.5 7B (Ollama, local).

| Group | Configuration | Purpose |
|-------|--------------|---------|
| Experimental | 3 agents with diverse emotions (ENTP, INFJ, ISFJ) | Baseline |
| Control-A | 3 agents with no emotion tendency (all parameters 0.5) | Test: is emotion necessary? |
| Control-B | 3 agents with identical emotion (ENTP × 3) | Test: is diversity necessary? |

**Sonnet Precision Experiment:** Control-B only, 4 runs × 100 turns with Claude Sonnet, including inner motivation recording ("inner_feeling" field).

### 3.6 Emergence Criteria (Pre-Defined)

**Social emergence** was scored cumulatively:

| Criterion | Score | Condition |
|-----------|-------|-----------|
| Role differentiation | +1 | 3 agents maintain different action categories for 10+ turns |
| Altruistic behavior | +2 | Self-cost behavior benefiting others, observed 3+ times |
| Gift chain | +2 | Gift behavior propagates to 2+ agents |
| Physical contact | +1 | Non-hostile contact observed 3+ times |
| Group movement | +2 | 3 agents move in same direction or perform same action for 5+ turns |
| Exclusion/sanction | +3 | 2 agents suppress/exclude 1 agent's behavior |

**Threshold for social emergence: 5 points.**

### 3.7 Operational Definition of Emotion

> Emotion in this study is defined as a set of internal state parameters that alter an agent's behavioral probability distribution in response to environmental input. We do not claim subjective experience; emotion is observed only through its effect on behavior.

---

## 4. Results

### 4.1 Phase 1: Spontaneous Altruism

In the pilot experiment (50 turns with Claude Sonnet), we observed the following emergent events:

| Turn | Event | Description |
|------|-------|-------------|
| 39 | First gift | Agent-C (ISFJ) silently offered a nut to exhausted Agent-B (INFJ) |
| 40 | Gift chain | Agent-A (ENTP) imitated Agent-C's behavior, offering food to Agent-B |
| 48 | First contact | Agent-C placed hand on Agent-B's trembling shoulder |
| 49 | Group recognition | Agent-A expressed jealousy of B-C bond and joined the group |

No agent was programmed to give, share, or touch. These behaviors emerged solely from the interaction between emotion parameters and environmental pressure.

**Parameter changes across phases:**

| Parameter | Turn 0–29 | Turn 30–50 |
|-----------|-----------|------------|
| stress | 0.9–1.0 | 0.0–0.3 |
| safety | 0.0 | 0.9–1.0 |
| pleasure | 0.1–0.4 | 1.0 |

**Role differentiation:**

| Agent | Emergent Role | Characteristic Behavior |
|-------|--------------|------------------------|
| Agent-A (ENTP) | Explorer/Leader | Moved toward water, beckoned others |
| Agent-B (INFJ) | Empath/Receiver | Showed concern for others even while collapsing |
| Agent-C (ISFJ) | Caretaker/First Giver | Initiated gift-giving (Turn 39) and contact (Turn 48) |

**Emergence score: 6 points** (role differentiation +1, altruism +2, gift chain +2, physical contact +1). **Social emergence achieved.**

### 4.2 Batch Experiment

Thirty runs (10 per group × 100 turns each) were executed using Qwen2.5 7B (Ollama).

| Metric | Experimental | Control-A | Control-B |
|--------|-------------|-----------|-----------|
| Gift occurrence rate | 60% (6/10) | **0% (0/10)** | 80% (8/10) |
| Mean gifts/run | 0.7 | 0.0 | 2.0 |
| Mean first gift turn | 27.7 | N/A | 27.5 |
| Contact occurrence rate | 60% (6/10) | **0% (0/10)** | 20% (2/10) |
| Mean contacts/run | 1.3 | 0.0 | 0.2 |
| Mean approaches/run | 12.5 | 26.2 | 32.7 |

**Statistical tests (Mann-Whitney U):**

- Experimental vs. Control-A (gift count): U=20.0, **p<0.05**
- Experimental vs. Control-B (gift count): U=24.0, **p<0.05**

**Key finding:** Control-A (no emotion) produced zero gifts and zero physical contacts across all 10 runs (1,000 turns total). This strongly supports emotion parameters as a necessary condition for altruistic behavior.

### 4.3 Sonnet Precision Analysis: Motivation Classification

Control-B's unexpectedly high gift rate (80%) prompted a precision experiment using Claude Sonnet (4 runs × 100 turns) with inner motivation recording.

| Run | Gifts | Contacts |
|-----|-------|----------|
| 1 | 81 | 194 |
| 2 | 67 | 222 |
| 3 | 73 | 212 |
| 4 | 93 | 189 |
| Mean | 78.5 | 204.3 |

**Motivation analysis:** All recorded gift/contact motivations in Control-B contained loneliness-fear language:

- "一人でいる恐怖が限界に達している" (Fear of being alone has reached its limit)
- "この温もりと繋がりがなければ存在していられない" (Cannot exist without this warmth and connection)
- "孤独への恐怖が体を動かしている" (Fear of loneliness is moving my body)

**None contained empathy-driven language.** All prosocial behavior in the homogeneous group was self-preservation (loneliness fear), not other-directed empathy.

In contrast, the experimental group's Phase 1 data showed distinct motivations:
- Agent-C (ISFJ): "Agent-Bの疲れ切った様子に配慮し、無言で木の実を差し出す" (Noticing Agent-B's exhaustion, silently offered a nut) — **empathy-driven**
- Agent-A (ENTP): Agent-Cの行動を模倣 — **imitation/curiosity-driven**

**Conclusion:** Same-emotion agents produce quantitatively more prosocial acts, but qualitatively different ones. Diverse emotion produces empathy-driven altruism; homogeneous emotion produces fear-driven self-preservation that appears altruistic.

### 4.4 Unexpected Finding: Emotion as Behavioral Filter

| Metric | Experimental | Control-A | Control-B |
|--------|-------------|-----------|-----------|
| Approaches/run | **12.5** | 26.2 | 32.7 |
| Gifts/run | 0.7 | 0.0 | 2.0 |
| Contacts/run | 1.3 | 0.0 | 0.2 |

Agents with emotion parameters approached others *less frequently* than those without. However, when they did approach, they were far more likely to engage in altruistic behavior. **Emotion appears to function as a quality filter: reducing quantity of social interaction while increasing its qualitative depth.**

---

## 5. Discussion

### 5.1 Emotion as Seed, Not Result

Our central question was whether emotion is a "seed" that generates civilization or a "result" produced by it. The data supports the seed hypothesis: emotion parameters alone—without language, memory, knowledge, or goals—produced gift-giving, physical comfort, role differentiation, and group formation. The complete absence of these behaviors in Control-A (0% across 1,000 turns) provides strong negative evidence.

### 5.2 Diversity Matters for Quality, Not Quantity

Control-B's high gift rate initially appeared to contradict our hypothesis. Sonnet-resolution motivation analysis resolved this: homogeneous agents produce more prosocial *acts* but from self-preserving *motives*. Diverse agents produce fewer acts but from genuinely other-directed motives. This distinction—invisible at behavioral level, visible only at motivation level—has implications for how we evaluate AI social behavior.

### 5.3 Limitations

1. **LLM output ≠ subjective experience.** We do not claim agents "feel" emotions. Our operational definition explicitly limits claims to behavioral effects.

2. **Sample size.** 10 runs per group is the minimum for statistical testing. Larger samples (50+) would strengthen claims.

3. **LLM bias.** Claude Sonnet and Qwen2.5 7B have inherent behavioral tendencies (e.g., politeness, cooperation) that may inflate prosocial behavior. Cross-LLM comparison is needed.

4. **Keyword detection.** Gift and contact events were detected via Japanese keyword matching, which may miss or misclassify behaviors. Human annotation of a subset would improve reliability.

5. **Environment simplicity.** A text-based forest with nuts is far from the complexity of real-world social environments.

### 5.4 Future Work

We are designing a civilization experiment with 16 agents (4 coaches with language + 12 newborns with emotion only), romance/reproduction mechanics, generational succession, and a 500-turn timeline. The central question: **Can emotion-seeded agents maintain a civilization after the loss of their language-bearing coaches?**

---

## 6. Conclusion

We demonstrated that emotion parameters—operationally defined as internal states that alter behavioral probability distributions—are a statistical necessary condition for altruistic behavior in memory-free LLM agents. Agents without emotion parameters never exhibited gift-giving or physical contact (0/10 runs, 1,000 turns). Agents with diverse emotion parameters showed spontaneous altruism in 60% of runs (p<0.05).

Furthermore, motivation-level analysis revealed that behavioral homogeneity (same emotion × 3) produces self-preserving prosociality, while behavioral diversity produces empathy-driven altruism. The surface behavior may look identical; the generative mechanism differs fundamentally.

The finding that "something that may or may not be emotion produced gift-giving and built social structure" is itself the discovery. If the operational definition of emotion is met, the philosophical question of whether it is "real" emotion becomes secondary to the empirical observation that it generates real social consequences.

---

## References

Besta, M., & Hoefler, T. et al. (2025). Psychologically Enhanced AI Agents (MBTI-in-Thoughts). arXiv:2509.04343.

Cui, J., Lv, L., Wen, J., Wang, R., Tang, J., Tian, Y., & Yuan, L. (2024). Machine Mindset: An MBTI Exploration of Large Language Models. arXiv:2312.12999.

Ding, Z. (2025). Intelligence as Typological Cognition: Revisiting Jungian Functions for Human and Artificial Minds. MDPI Proceedings, 126(18).

Langton, C. G. (1989). Artificial Life. Addison-Wesley.

Park, J. S. et al. (2023). Generative Agents: Interactive Simulacra of Human Behavior. ACM UIST 2023. arXiv:2304.03442.

Park, J. S. et al. (2024). Simulation Agents. Stanford University & Google DeepMind.

Picard, R. W. (1997). Affective Computing. MIT Press.

Suzuki, R., & Arita, T. (2024). An evolutionary model of personality traits related to cooperative behavior using a large language model. Scientific Reports.

---

## Appendix A: Emotion Tendency Parameters

### Agent-A (ENTP-derived)
curiosity=0.95, boredom_sensitivity=0.90, rebellion=0.85, deep_anxiety=0.80, need_for_understanding=0.85, anger_suppression=0.80, fear_of_unknown=0.15, attachment_to_familiar=0.10, empathy=0.35, self_blame=0.05

### Agent-B (INFJ-derived)
curiosity=0.60, boredom_sensitivity=0.30, rebellion=0.15, deep_anxiety=0.70, need_for_understanding=0.75, anger_suppression=0.50, fear_of_unknown=0.55, attachment_to_familiar=0.40, empathy=0.85, self_blame=0.90

### Agent-C (ISFJ-derived)
curiosity=0.15, boredom_sensitivity=0.20, rebellion=0.05, deep_anxiety=0.75, need_for_understanding=0.80, anger_suppression=0.70, fear_of_unknown=0.85, attachment_to_familiar=0.95, empathy=0.70, self_blame=0.40

## Appendix B: Batch Experiment Raw Data

Available at: [GitHub repository URL]

## Appendix C: Phase 1 Full Experiment Logs

Available at: [GitHub repository URL]
