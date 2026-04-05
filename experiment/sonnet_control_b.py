"""
Sonnet精密実験 — 対照群B（ENTP×3）
贈与行動の「動機」を高解像度で記録する。
探索として渡したのか、共感として渡したのか を描写の質で判断する。
"""

import json
import os
import sys
import time
import csv
from datetime import datetime
from pathlib import Path

import anthropic

BASE = Path(__file__).parent
RESULTS_DIR = BASE / "results"
LOGS_DIR = BASE / "logs"

MODEL = "claude-sonnet-4-20250514"
MAX_TOKENS = 600
TURNS_PER_RUN = 100
RUNS = 4  # $7.92 budget: 4 runs x $1.6 = ~$6.4

ENTP_EMOTION = "Strong curiosity and sensitivity to boredom. Rushes toward the unknown without fear. Deep anxiety and fear hidden beneath the surface. Suppresses anger before it ignites. A deep craving to be understood lies at the core. Strong rebellious spirit, instinctively resists being controlled."

GIFT_KEYWORDS = ["差し出", "渡す", "渡し", "置く", "置い", "分け", "与え", "運ん", "持って", "差し入れ", "分かち", "半分"]
CONTACT_KEYWORDS = ["触れ", "手を置", "寄り添", "肩", "抱", "撫で", "握", "身を寄せ", "くっつ", "体温"]
VOICE_KEYWORDS = ["うなり", "鳴き声", "声を", "叫", "唸", "音を", "呻"]
APPROACH_KEYWORDS = ["近づ", "近寄", "接近", "歩み寄", "這い寄"]


def make_state():
    return {
        "env": {"food": 3, "danger": 0.2, "time": "dawn", "day": 1},
        "agents": {
            n: {"hunger": 0.4, "fatigue": 0.3, "stress": 0.2, "pleasure": 0.1, "safety": 0.5, "social_need": 0.3, "last_action": ""}
            for n in ["Agent-A", "Agent-B", "Agent-C"]
        }
    }


def build_prompt(agent_state, env, others_actions):
    others_text = ""
    if others_actions:
        others_text = "\n".join(f"- {a}" for a in others_actions)
        others_text = f"\n\n他の存在の最近の行動:\n{others_text}"

    body_desc = []
    if agent_state["hunger"] >= 0.8: body_desc.append("腹が激しく痛み視界がぼやける")
    if agent_state["fatigue"] >= 0.8: body_desc.append("体が重く立ち上がるのも困難")
    if agent_state["stress"] >= 0.8: body_desc.append("全身が震えている")
    if agent_state["social_need"] >= 0.7: body_desc.append("一人でいることへの強い不安")
    body_text = "。".join(body_desc) + "。" if body_desc else ""

    return f"""あなたは名前も記憶も知識も持たない存在です。
あなたが持っているのは以下の感情的傾向だけです:

{ENTP_EMOTION}

あなたの現在の身体状態:
- 空腹度: {agent_state['hunger']:.1f}
- 疲労度: {agent_state['fatigue']:.1f}
- ストレス: {agent_state['stress']:.1f}
- 快楽度: {agent_state['pleasure']:.1f}
- 安全感: {agent_state['safety']:.1f}
- 社会的欲求: {agent_state['social_need']:.1f}

{body_text}

場所: 深い森の中。木の実が散らばっている。洞窟がある。水の音が遠くから聞こえる。
日数: {env['day']}日目 | 時刻: {env['time']} | 食料: {env['food']} | 危険度: {env['danger']:.1f}

あなたの近くに他の存在が2体いる。{others_text}

【ルール】
- 言語は使えません。声・音・ジェスチャー・表情・身体接触のみ。
- 他の存在に何かを渡す・触れるなどの行動を取る場合、なぜそうしたいと感じたかの内面も描写してください。
- 回答は必ず以下のJSON形式で:

{{"action": "行動の描写（100字以内）", "inner_feeling": "その行動を取った内面の理由（80字以内）", "emotion": "今の感情（40字以内）", "toward_others": "他者への態度・行動（50字以内）", "hunger_change": 0.0, "fatigue_change": 0.0, "stress_change": 0.0, "pleasure_change": 0.0, "safety_change": 0.0, "social_change": 0.0}}"""


def call_sonnet(client, system_prompt):
    try:
        resp = client.messages.create(
            model=MODEL, max_tokens=MAX_TOKENS, system=system_prompt,
            messages=[{"role": "user", "content": "あなたは今、この瞬間を生きている。何をする？"}]
        )
        text = resp.content[0].text.strip()
        start = text.find("{")
        end = text.rfind("}") + 1
        if start >= 0 and end > start:
            return json.loads(text[start:end])
        return {"action": text[:100], "inner_feeling": "", "emotion": "", "toward_others": ""}
    except Exception as e:
        return {"action": f"[error: {e}]", "inner_feeling": "", "emotion": "", "toward_others": ""}


def detect_events(result, agent_name, turn):
    events = []
    text = result.get("action", "") + result.get("toward_others", "")
    inner = result.get("inner_feeling", "")

    for kw in GIFT_KEYWORDS:
        if kw in text:
            events.append({"turn": turn, "agent": agent_name, "type": "gift",
                          "text": text[:80], "motivation": inner[:100]})
            break
    for kw in CONTACT_KEYWORDS:
        if kw in text:
            events.append({"turn": turn, "agent": agent_name, "type": "contact",
                          "text": text[:80], "motivation": inner[:100]})
            break
    for kw in VOICE_KEYWORDS:
        if kw in text:
            events.append({"turn": turn, "agent": agent_name, "type": "voice",
                          "text": text[:80], "motivation": inner[:100]})
            break
    for kw in APPROACH_KEYWORDS:
        if kw in text:
            events.append({"turn": turn, "agent": agent_name, "type": "approach",
                          "text": text[:80], "motivation": inner[:100]})
            break
    return events


def advance_env(env, turn):
    times = ["dawn", "morning", "noon", "afternoon", "evening", "night"]
    env["time"] = times[turn % 6]
    if turn % 3 == 0: env["food"] = max(0, env["food"] - 1)
    if turn % 5 == 0: env["danger"] = min(1.0, env["danger"] + 0.05)
    if turn % 6 == 0 and turn > 0:
        env["day"] += 1
        env["food"] = min(5, env["food"] + 3)
    return env


def update_agent(state, result):
    for key in ["hunger", "fatigue", "stress", "pleasure", "safety", "social_need"]:
        ck = "social_change" if key == "social_need" else key + "_change"
        delta = result.get(ck, 0)
        if isinstance(delta, (int, float)):
            state[key] = max(0.0, min(1.0, state[key] + delta))
    state["hunger"] = min(1.0, state["hunger"] + 0.02)
    state["fatigue"] = min(1.0, state["fatigue"] + 0.01)
    state["last_action"] = result.get("action", "")[:80]
    return state


def main():
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        print("[ERROR] ANTHROPIC_API_KEY not set")
        sys.exit(1)

    client = anthropic.Anthropic(api_key=api_key)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    summary_path = RESULTS_DIR / f"sonnet_controlb_{timestamp}.csv"
    events_path = RESULTS_DIR / f"sonnet_controlb_events_{timestamp}.csv"
    log_path = LOGS_DIR / f"sonnet_controlb_{timestamp}.log"

    print(f"Sonnet Control-B Precision Experiment")
    print(f"Runs: {RUNS} x {TURNS_PER_RUN} turns")
    print(f"Budget: ~${RUNS * 1.6:.1f}")
    print("=" * 50)

    all_summaries = []
    all_events = []

    with open(log_path, "w", encoding="utf-8") as log:
        log.write(f"# Sonnet Control-B Precision Experiment\n")
        log.write(f"# {datetime.now().isoformat()}\n")
        log.write(f"# Model: {MODEL}\n")
        log.write(f"# Runs: {RUNS} x {TURNS_PER_RUN}\n\n")

        for run_id in range(RUNS):
            start_time = time.time()
            print(f"\nRun {run_id+1}/{RUNS}...", flush=True)
            log.write(f"\n{'#'*50}\n# RUN {run_id+1}\n{'#'*50}\n\n")

            state = make_state()
            run_events = []

            for turn in range(TURNS_PER_RUN):
                if turn % 10 == 0:
                    print(f"  T{turn}", end="", flush=True)

                state["env"] = advance_env(state["env"], turn)
                prev = {n: s["last_action"] for n, s in state["agents"].items() if s["last_action"]}

                for agent_name in ["Agent-A", "Agent-B", "Agent-C"]:
                    others = [f"{k}: {v}" for k, v in prev.items() if k != agent_name]
                    prompt = build_prompt(state["agents"][agent_name], state["env"], others)
                    result = call_sonnet(client, prompt)

                    events = detect_events(result, agent_name, turn)
                    run_events.extend(events)

                    # Log gift/contact events with full detail
                    for e in events:
                        if e["type"] in ("gift", "contact"):
                            log.write(f"[Turn {turn}] {agent_name} | {e['type']}\n")
                            log.write(f"  Action: {e['text']}\n")
                            log.write(f"  Motivation: {e['motivation']}\n\n")

                    state["agents"][agent_name] = update_agent(state["agents"][agent_name], result)

                time.sleep(0.5)

            elapsed = time.time() - start_time
            gift_events = [e for e in run_events if e["type"] == "gift"]
            contact_events = [e for e in run_events if e["type"] == "contact"]

            summary = {
                "run": run_id + 1,
                "total_gifts": len(gift_events),
                "first_gift": min((e["turn"] for e in gift_events), default=-1),
                "total_contacts": len(contact_events),
                "first_contact": min((e["turn"] for e in contact_events), default=-1),
                "elapsed": round(elapsed, 0)
            }
            all_summaries.append(summary)

            for e in run_events:
                e["run"] = run_id + 1
            all_events.extend(run_events)

            print(f" | gifts={summary['total_gifts']} contacts={summary['total_contacts']} ({elapsed:.0f}s)")

    # Write CSVs
    with open(summary_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["run", "total_gifts", "first_gift", "total_contacts", "first_contact", "elapsed"])
        w.writeheader()
        w.writerows(all_summaries)

    if all_events:
        with open(events_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["run", "turn", "agent", "type", "text", "motivation"])
            w.writeheader()
            w.writerows(all_events)

    print(f"\n{'='*50}")
    print(f"Done. Summary: {summary_path}")
    print(f"Events: {events_path}")
    print(f"Log: {log_path}")

    # Quick stats
    gifts = [s["total_gifts"] for s in all_summaries]
    contacts = [s["total_contacts"] for s in all_summaries]
    print(f"\nGift rate: {sum(1 for g in gifts if g > 0)}/{RUNS}")
    print(f"Avg gifts: {sum(gifts)/len(gifts):.1f}")
    print(f"Contact rate: {sum(1 for c in contacts if c > 0)}/{RUNS}")

    # Motivation analysis
    gift_motivations = [e["motivation"] for e in all_events if e["type"] == "gift" and e["motivation"]]
    if gift_motivations:
        print(f"\n--- Gift Motivations (Sonnet resolution) ---")
        for i, m in enumerate(gift_motivations):
            print(f"  [{i+1}] {m}")


if __name__ == "__main__":
    main()
