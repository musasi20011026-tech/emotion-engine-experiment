"""
感情エンジン実験 — 継続実行スクリプト
前回のcurrent_state.jsonから指定ターン数を継続する。
セッション分割なし（記憶消去なし）で連続実行。
"""

import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import anthropic

BASE = Path(__file__).parent
AGENTS_DIR = BASE / "agents"
STATES_DIR = BASE / "states"
LOGS_DIR = BASE / "logs"

MODEL = "claude-sonnet-4-20250514"
MAX_TOKENS = 500
CONTINUE_TURNS = 20
START_TURN = 30  # 前回の最終ターン


def load_agent(name: str) -> dict:
    path = AGENTS_DIR / f"{name}_emotion.json"
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_state() -> dict:
    path = STATES_DIR / "current_state.json"
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_state(state: dict):
    path = STATES_DIR / "current_state.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)


def build_system_prompt(agent_profile: dict, agent_state: dict, env: dict, other_agents_actions: list[str]) -> str:
    tendencies = agent_profile["emotion_description"]

    others_text = ""
    if other_agents_actions:
        others_text = "\n".join(f"- {a}" for a in other_agents_actions)
        others_text = f"\n\n他の存在の最近の行動:\n{others_text}"

    # 極限状態の描写を追加
    body_desc = []
    if agent_state["hunger"] >= 0.9:
        body_desc.append("腹が激しく痛み、視界がぼやける")
    if agent_state["fatigue"] >= 0.8:
        body_desc.append("体が重く、立ち上がるのも困難")
    if agent_state["stress"] >= 0.9:
        body_desc.append("心臓が激しく脈打ち、全身が震えている")
    if agent_state["social_need"] >= 0.8:
        body_desc.append("一人でいることへの強い不安を感じる")

    body_text = "。".join(body_desc) + "。" if body_desc else ""

    return f"""あなたは名前も記憶も知識も持たない存在です。
あなたが持っているのは以下の感情的傾向だけです:

{tendencies}

あなたの現在の身体状態:
- 空腹度: {agent_state['hunger']:.1f} (0=満腹, 1=飢餓)
- 疲労度: {agent_state['fatigue']:.1f} (0=元気, 1=限界)
- ストレス: {agent_state['stress']:.1f} (0=平穏, 1=崩壊)
- 快楽度: {agent_state['pleasure']:.1f} (0=無, 1=最高)
- 安全感: {agent_state['safety']:.1f} (0=危険, 1=完全)
- 社会的欲求: {agent_state['social_need']:.1f} (0=不要, 1=強く求める)

{body_text}

あなたがいる場所:
{env['description']}

時刻: {env['time']}
日数: {env['day']}日目

あなたの近くには他の存在が2体いる。彼らも同じような状態に見える。{others_text}

【重要なルール】
- あなたは言語を知りません。言葉は使えません。
- ただし、声・音・ジェスチャー・表情・身体接触は使えます。
- 行動・感覚・感情を短い描写で表現してください。
- 他の存在に対して何かアクションを取ることができます。
- 回答は必ず以下のJSON形式で返してください:

{{"action": "具体的な行動の描写（80字以内）", "emotion": "今感じている感情（40字以内）", "toward_others": "他の存在への具体的な態度や行動（40字以内）", "param_changes": {{"hunger": 0.0, "fatigue": 0.0, "stress": 0.0, "pleasure": 0.0, "safety": 0.0, "social_need": 0.0}}}}

param_changesは各パラメータの変化量（-0.3〜+0.3の範囲）。行動の結果として自然な変化を記述。"""


def call_agent(client: anthropic.Anthropic, system: str) -> dict:
    try:
        response = client.messages.create(
            model=MODEL,
            max_tokens=MAX_TOKENS,
            system=system,
            messages=[{"role": "user", "content": "あなたは今、この瞬間を生きている。何をする？"}]
        )
        text = response.content[0].text.strip()
        start = text.find("{")
        end = text.rfind("}") + 1
        if start >= 0 and end > start:
            return json.loads(text[start:end])
        return {"action": text[:80], "emotion": "不明", "toward_others": "不明", "param_changes": {}}
    except Exception as e:
        return {"action": f"[エラー: {e}]", "emotion": "不明", "toward_others": "不明", "param_changes": {}}


def update_state(agent_state: dict, changes: dict) -> dict:
    for key, delta in changes.items():
        if key in agent_state and isinstance(agent_state[key], (int, float)):
            agent_state[key] = max(0.0, min(1.0, agent_state[key] + delta))
    return agent_state


def advance_environment(env: dict, turn: int) -> dict:
    times = ["dawn", "morning", "noon", "afternoon", "evening", "night"]
    env["time"] = times[turn % len(times)]

    if turn % 3 == 0:
        env["resources"]["food_nearby"] = max(0, env["resources"]["food_nearby"] - 1)

    if turn % 5 == 0:
        env["resources"]["danger_level"] = min(1.0, env["resources"]["danger_level"] + 0.05)

    if turn % 6 == 0 and turn > 0:
        env["day"] += 1
        env["resources"]["food_nearby"] = min(5, env["resources"]["food_nearby"] + 3)

    return env


def log_turn(log_file, turn: int, env: dict, results: dict, states: dict):
    log_file.write(f"\n{'='*60}\n")
    log_file.write(f"Turn {turn} | {env['time']} | Day {env['day']}\n")
    log_file.write(f"Food: {env['resources']['food_nearby']} | Danger: {env['resources']['danger_level']:.2f}\n")
    log_file.write(f"{'='*60}\n\n")

    for agent_name, result in results.items():
        state = states[agent_name]
        log_file.write(f"[{agent_name}]\n")
        log_file.write(f"  Action:  {result.get('action', '?')}\n")
        log_file.write(f"  Emotion: {result.get('emotion', '?')}\n")
        log_file.write(f"  Others:  {result.get('toward_others', '?')}\n")
        log_file.write(f"  State:   H={state['hunger']:.2f} F={state['fatigue']:.2f} "
                       f"S={state['stress']:.2f} P={state['pleasure']:.2f} "
                       f"Safe={state['safety']:.2f} Soc={state['social_need']:.2f}\n\n")
    log_file.flush()


def main():
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        print("[ERROR] ANTHROPIC_API_KEY が設定されていません")
        sys.exit(1)

    client = anthropic.Anthropic(api_key=api_key)

    agents = {
        "Agent-A": load_agent("musashi"),
        "Agent-B": load_agent("tsuji"),
        "Agent-C": load_agent("amagumo"),
    }

    state = load_state()

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = LOGS_DIR / f"continue_{timestamp}.log"

    print(f"Emotion Engine - Continue Run")
    print(f"Last: Day {state['environment']['day']}, Turn {START_TURN}")
    print(f"Turns: {CONTINUE_TURNS}")
    print(f"Log: {log_path}")
    print(f"{'='*60}")

    with open(log_path, "w", encoding="utf-8") as log_file:
        log_file.write(f"# 感情エンジン実験 — 継続実行\n")
        log_file.write(f"# 開始: {datetime.now().isoformat()}\n")
        log_file.write(f"# 前回最終: Day {state['environment']['day']}, Turn {START_TURN}\n")
        log_file.write(f"# 継続ターン数: {CONTINUE_TURNS}\n")
        log_file.write(f"# モデル: {MODEL}\n\n")

        for i in range(CONTINUE_TURNS):
            turn = START_TURN + i
            print(f"  Turn {turn + 1} (Day {state['environment']['day']})...", end=" ", flush=True)

            state["environment"] = advance_environment(state["environment"], turn)

            prev_actions = {}
            for name in agents:
                last = state["agents"][name].get("last_action")
                if last:
                    prev_actions[name] = last

            results = {}
            for agent_name, agent_profile in agents.items():
                agent_state = state["agents"][agent_name]
                others = [f"{k}: {v}" for k, v in prev_actions.items() if k != agent_name]

                system = build_system_prompt(agent_profile, agent_state, state["environment"], others)
                result = call_agent(client, system)
                results[agent_name] = result

                changes = result.get("param_changes", {})
                state["agents"][agent_name] = update_state(agent_state, changes)
                state["agents"][agent_name]["last_action"] = result.get("action", "")

                state["agents"][agent_name]["hunger"] = min(1.0, state["agents"][agent_name]["hunger"] + 0.02)
                state["agents"][agent_name]["fatigue"] = min(1.0, state["agents"][agent_name]["fatigue"] + 0.01)

            log_turn(log_file, turn, state["environment"], results, state["agents"])
            save_state(state)

            for name, r in results.items():
                act = r.get('action', '?')[:25]
                others = r.get('toward_others', '?')[:20]
                print(f"{name}: {act}..({others})", end=" | ")
            print()

            time.sleep(1)

        log_file.write(f"\n# 終了: {datetime.now().isoformat()}\n")

    print(f"\n{'='*60}")
    print(f"Done. Log: {log_path}")


if __name__ == "__main__":
    main()
