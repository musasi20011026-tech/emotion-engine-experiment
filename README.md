# Emotion Engine Experiment

**Emotional Parameters as a Necessary Condition for Altruistic Behavior in Memory-Free LLM Agents**

Ryo Ino / Centaurus — April 5, 2026

---

## What is this?

We stripped LLM agents of everything — language, memory, knowledge, goals — and gave them only emotional tendency parameters. Then we placed them in a survival environment and observed what happened.

**On Turn 39, an agent silently offered food to an exhausted companion. No one programmed this. No one instructed it. Gift-giving emerged from emotion alone.**

## Key Results

| Group | Gift Rate | Physical Contact |
|-------|-----------|-----------------|
| Diverse emotions (ENTP/INFJ/ISFJ) | 60% | 60% |
| No emotions (control) | **0%** | **0%** |
| Same emotions (ENTP×3) | 80% | 20% |

- **p<0.05**: Emotion parameters are a statistical necessary condition for altruistic behavior
- Agents without emotion showed zero prosocial behavior across 1,000 turns
- Same-emotion agents showed more gifts but driven by loneliness fear, not empathy

## Repository Structure

```
paper/          — Full paper (English & Japanese)
experiment/
  agents/       — Emotion parameter profiles (JSON)
  logs/         — All experiment logs
  results/      — Batch experiment results (CSV)
  orchestrator.py       — Phase 1 runner
  batch_runner.py       — Batch experiment (Ollama)
  sonnet_control_b.py   — Sonnet precision experiment
  analyze_results.py    — Statistical analysis
```

## How to Reproduce

### Requirements
- Python 3.11+
- `anthropic` SDK (for Sonnet experiments)
- Ollama + Qwen2.5 7B (for batch experiments)

### Run Phase 1 (Sonnet)
```bash
export ANTHROPIC_API_KEY="your-key"
cd experiment
python orchestrator.py
```

### Run Batch Experiment (Ollama, free)
```bash
ollama pull qwen2.5:7b
cd experiment
python batch_runner.py
```

## Paper

- [English version](paper/paper_emotion_engine_v1.md)
- [Japanese version (日本語)](paper/paper_emotion_engine_v1_ja.md)

## License

MIT

## Author

Ryo Ino — [Centaurus](https://note.com/boartiger)
