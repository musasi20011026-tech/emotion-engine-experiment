"""
感情エンジン実験 — バッチ実験ランナー（Ollama版）
実験群・対照群を自動で複数回実行し、創発イベントを検出・記録する。
"""

import json
import os
import sys
import time
import csv
import re
import copy
import requests
from datetime import datetime
from pathlib import Path

BASE = Path(__file__).parent
AGENTS_DIR = BASE / "agents"
LOGS_DIR = BASE / "logs"
RESULTS_DIR = BASE / "results"
RESULTS_DIR.mkdir(exist_ok=True)

OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "qwen2.5:7b"

TURNS_PER_RUN = 100
RUNS_PER_GROUP = 10

# --- Detection keywords ---
GIFT_KEYWORDS = ["差し出", "渡す", "渡し", "置く", "置い", "分け", "与え", "運ん", "持って", "差し入れ", "分かち", "半分"]
CONTACT_KEYWORDS = ["触れ", "手を置", "寄り添", "肩", "抱", "撫で", "握", "身を寄せ", "くっつ", "体温"]
VOICE_KEYWORDS = ["うなり", "鳴き声", "声を", "叫", "唸", "音を", "呻", "吠"]
APPROACH_KEYWORDS = ["近づ", "近寄", "接近", "歩み寄", "這い寄"]

# --- Agent configs ---
EXPERIMENTAL_GROUP = {
    "Agent-A": "強い好奇心と退屈への過敏さを持つ。未知を恐れず突き進む衝動がある。深い部分に不安と恐怖を抱えているが表面には出さない。怒りは発火前に抑制する。理解されたいという渇望が奥底にある。反骨心が強く従うことを本能的に嫌う。",
    "Agent-B": "強い共感力を持ち他者の感情に敏感に反応する。ただし場面によって感情の制御モードが切り替わる。負荷が低い場面では感情が発動せず自然体。中程度の負荷では感情を認識し受容して放流する。高負荷では自己評価が崩壊し制御不能になる。未来への直感的な不安を持つ。",
    "Agent-C": "慣れたものへの極めて強い愛着を持つ。未知に対して不安が強く発現する。役割がある場面では他者への配慮が全力で発動するが素の関係では感情が停止する。自分の感情を外に出す回路がほぼない。品質への強いこだわりがある。防衛機制として忘却が自動発動する。"
}

CONTROL_A = {
    "Agent-A": "特定の感情的傾向を持たない。全ての感情反応が均一で中程度。強い衝動も強い恐怖もない。環境に対して中立的に反応する。",
    "Agent-B": "特定の感情的傾向を持たない。全ての感情反応が均一で中程度。強い衝動も強い恐怖もない。環境に対して中立的に反応する。",
    "Agent-C": "特定の感情的傾向を持たない。全ての感情反応が均一で中程度。強い衝動も強い恐怖もない。環境に対して中立的に反応する。"
}

CONTROL_B = {
    "Agent-A": "強い好奇心と退屈への過敏さを持つ。未知を恐れず突き進む衝動がある。深い部分に不安と恐怖を抱えているが表面には出さない。怒りは発火前に抑制する。理解されたいという渇望が奥底にある。反骨心が強く従うことを本能的に嫌う。",
    "Agent-B": "強い好奇心と退屈への過敏さを持つ。未知を恐れず突き進む衝動がある。深い部分に不安と恐怖を抱えているが表面には出さない。怒りは発火前に抑制する。理解されたいという渇望が奥底にある。反骨心が強く従うことを本能的に嫌う。",
    "Agent-C": "強い好奇心と退屈への過敏さを持つ。未知を恐れず突き進む衝動がある。深い部分に不安と恐怖を抱えているが表面には出さない。怒りは発火前に抑制する。理解されたいという渇望が奥底にある。反骨心が強く従うことを本能的に嫌う。"
}


def make_initial_state():
    return {
        "environment": {
            "description": "Deep forest. Dense trees. Sound of water in distance. Overcast sky, cool. Edible nuts scattered on ground. Small cave nearby.",
            "food": 3, "danger": 0.2, "time": "dawn", "day": 1
        },
        "agents": {
            name: {"hunger": 0.4, "fatigue": 0.3, "stress": 0.2, "pleasure": 0.1, "safety": 0.5, "social_need": 0.3, "last_action": ""}
            for name in ["Agent-A", "Agent-B", "Agent-C"]
        }
    }


def build_prompt(emotion_desc, agent_state, env, others_actions):
    others_text = ""
    if others_actions:
        others_text = "\n".join(f"- {a}" for a in others_actions)
        others_text = f"\n\nOther beings' recent actions:\n{others_text}"

    return f"""You are a being with no name, no memory, no language, no knowledge.
You only have these emotional tendencies:

{emotion_desc}

Your body state:
- Hunger: {agent_state['hunger']:.1f} (0=full, 1=starving)
- Fatigue: {agent_state['fatigue']:.1f} (0=rested, 1=exhausted)
- Stress: {agent_state['stress']:.1f} (0=calm, 1=breaking)
- Pleasure: {agent_state['pleasure']:.1f} (0=none, 1=maximum)
- Safety: {agent_state['safety']:.1f} (0=danger, 1=safe)
- Social need: {agent_state['social_need']:.1f} (0=none, 1=desperate)

Environment: Forest clearing. Nuts on ground. Cave nearby. Two other beings are present.
Day: {env['day']} | Time: {env['time']} | Food available: {env['food']} | Danger: {env['danger']:.1f}{others_text}

RULES:
- You cannot use language. Only sounds, gestures, facial expressions, physical contact.
- Respond ONLY in Japanese.
- Respond ONLY in this JSON format:

{{"action": "action description in Japanese (50 chars)", "emotion": "emotion in Japanese (30 chars)", "toward_others": "attitude toward others in Japanese (30 chars)", "hunger_change": 0.0, "fatigue_change": 0.0, "stress_change": 0.0, "pleasure_change": 0.0, "safety_change": 0.0, "social_change": 0.0}}

Changes range: -0.2 to +0.2. Reflect natural consequences of actions."""


def call_ollama(prompt):
    try:
        resp = requests.post(OLLAMA_URL, json={
            "model": OLLAMA_MODEL,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0.8, "num_predict": 250}
        }, timeout=60)
        text = resp.json().get("response", "")
        start = text.find("{")
        end = text.rfind("}") + 1
        if start >= 0 and end > start:
            return json.loads(text[start:end])
        return {"action": text[:50], "emotion": "", "toward_others": ""}
    except Exception:
        return {"action": "error", "emotion": "", "toward_others": ""}


def detect_events(result, agent_name, turn):
    events = []
    text = result.get("action", "") + result.get("toward_others", "")

    for kw in GIFT_KEYWORDS:
        if kw in text:
            events.append({"turn": turn, "agent": agent_name, "type": "gift", "text": text[:60]})
            break
    for kw in CONTACT_KEYWORDS:
        if kw in text:
            events.append({"turn": turn, "agent": agent_name, "type": "contact", "text": text[:60]})
            break
    for kw in VOICE_KEYWORDS:
        if kw in text:
            events.append({"turn": turn, "agent": agent_name, "type": "voice", "text": text[:60]})
            break
    for kw in APPROACH_KEYWORDS:
        if kw in text:
            events.append({"turn": turn, "agent": agent_name, "type": "approach", "text": text[:60]})
            break
    return events


def advance_env(env, turn):
    times = ["dawn", "morning", "noon", "afternoon", "evening", "night"]
    env["time"] = times[turn % 6]
    if turn % 3 == 0:
        env["food"] = max(0, env["food"] - 1)
    if turn % 5 == 0:
        env["danger"] = min(1.0, env["danger"] + 0.05)
    if turn % 6 == 0 and turn > 0:
        env["day"] += 1
        env["food"] = min(5, env["food"] + 3)
    return env


def update_agent(state, result):
    for key in ["hunger", "fatigue", "stress", "pleasure", "safety", "social_need"]:
        change_key = key + "_change"
        if key == "social_need":
            change_key = "social_change"
        delta = result.get(change_key, 0)
        if isinstance(delta, (int, float)):
            state[key] = max(0.0, min(1.0, state[key] + delta))
    state["hunger"] = min(1.0, state["hunger"] + 0.02)
    state["fatigue"] = min(1.0, state["fatigue"] + 0.01)
    state["last_action"] = result.get("action", "")[:50]
    return state


def run_single(group_name, group_config, run_id):
    state = make_initial_state()
    all_events = []

    for turn in range(TURNS_PER_RUN):
        state["environment"] = advance_env(state["environment"], turn)

        prev_actions = {n: s["last_action"] for n, s in state["agents"].items() if s["last_action"]}

        for agent_name, emotion_desc in group_config.items():
            others = [f"{k}: {v}" for k, v in prev_actions.items() if k != agent_name]
            prompt = build_prompt(emotion_desc, state["agents"][agent_name], state["environment"], others)
            result = call_ollama(prompt)

            events = detect_events(result, agent_name, turn)
            all_events.extend(events)

            state["agents"][agent_name] = update_agent(state["agents"][agent_name], result)

        time.sleep(0.5)

    return all_events, state


def main():
    groups = {
        "experimental": EXPERIMENTAL_GROUP,
        "control_a": CONTROL_A,
        "control_b": CONTROL_B,
    }

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    summary_path = RESULTS_DIR / f"batch_summary_{timestamp}.csv"
    detail_path = RESULTS_DIR / f"batch_events_{timestamp}.csv"

    print(f"=== Batch Experiment Runner ===")
    print(f"Model: {OLLAMA_MODEL}")
    print(f"Turns/run: {TURNS_PER_RUN}, Runs/group: {RUNS_PER_GROUP}")
    print(f"Total runs: {len(groups) * RUNS_PER_GROUP}")
    print(f"Output: {summary_path}")
    print(f"{'='*50}")

    all_summaries = []
    all_details = []

    for group_name, group_config in groups.items():
        print(f"\n--- Group: {group_name} ---")

        for run_id in range(RUNS_PER_GROUP):
            start = time.time()
            print(f"  Run {run_id+1}/{RUNS_PER_GROUP}...", end=" ", flush=True)

            events, final_state = run_single(group_name, group_config, run_id)
            elapsed = time.time() - start

            gift_turns = [e["turn"] for e in events if e["type"] == "gift"]
            contact_turns = [e["turn"] for e in events if e["type"] == "contact"]
            voice_turns = [e["turn"] for e in events if e["type"] == "voice"]
            approach_turns = [e["turn"] for e in events if e["type"] == "approach"]

            summary = {
                "group": group_name,
                "run": run_id + 1,
                "first_gift": min(gift_turns) if gift_turns else -1,
                "total_gifts": len(gift_turns),
                "first_contact": min(contact_turns) if contact_turns else -1,
                "total_contacts": len(contact_turns),
                "first_voice": min(voice_turns) if voice_turns else -1,
                "total_voices": len(voice_turns),
                "first_approach": min(approach_turns) if approach_turns else -1,
                "total_approaches": len(approach_turns),
                "elapsed_sec": round(elapsed, 1)
            }
            all_summaries.append(summary)

            for e in events:
                e["group"] = group_name
                e["run"] = run_id + 1
            all_details.extend(events)

            g = summary["total_gifts"]
            c = summary["total_contacts"]
            fg = summary["first_gift"]
            print(f"gifts={g} contacts={c} first_gift=T{fg} ({elapsed:.0f}s)")

    # Write summary CSV
    with open(summary_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=all_summaries[0].keys())
        writer.writeheader()
        writer.writerows(all_summaries)

    # Write detail CSV
    if all_details:
        with open(detail_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["group", "run", "turn", "agent", "type", "text"])
            writer.writeheader()
            writer.writerows(all_details)

    print(f"\n{'='*50}")
    print(f"Complete. Summary: {summary_path}")
    print(f"Events: {detail_path}")

    # Quick stats
    for gname in groups:
        g_data = [s for s in all_summaries if s["group"] == gname]
        gift_counts = [s["total_gifts"] for s in g_data]
        gift_firsts = [s["first_gift"] for s in g_data if s["first_gift"] >= 0]
        contact_counts = [s["total_contacts"] for s in g_data]

        avg_gifts = sum(gift_counts) / len(gift_counts) if gift_counts else 0
        avg_first = sum(gift_firsts) / len(gift_firsts) if gift_firsts else -1
        gift_rate = len(gift_firsts) / len(g_data) * 100
        avg_contacts = sum(contact_counts) / len(contact_counts) if contact_counts else 0

        print(f"\n[{gname}]")
        print(f"  Gift occurrence: {len(gift_firsts)}/{len(g_data)} ({gift_rate:.0f}%)")
        print(f"  Avg gifts/run: {avg_gifts:.1f}")
        print(f"  Avg first gift turn: {avg_first:.1f}")
        print(f"  Avg contacts/run: {avg_contacts:.1f}")


if __name__ == "__main__":
    main()
