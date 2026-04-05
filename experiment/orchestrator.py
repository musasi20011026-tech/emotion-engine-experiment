"""
感情エンジン実験 Phase 1 — 最小オーケストレーター
記憶を消し、感情傾向のみを持つ3体のエージェントを擬似環境に投入する。
"""

import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import anthropic

# --- Paths ---
BASE = Path(__file__).parent
AGENTS_DIR = BASE / "agents"
STATES_DIR = BASE / "states"
LOGS_DIR = BASE / "logs"

# --- Config ---
MODEL = "claude-sonnet-4-20250514"
MAX_TOKENS = 500
TURNS_PER_SESSION = 10
SESSIONS = 3

# --- Load agent emotion profiles ---
def load_agent(name: str) -> dict:
    path = AGENTS_DIR / f"{name}_emotion.json"
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

# --- Load / Save state ---
def load_state() -> dict:
    path = STATES_DIR / "current_state.json"
    if not path.exists():
        path = STATES_DIR / "initial_state.json"
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def save_state(state: dict):
    path = STATES_DIR / "current_state.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)

# --- Build system prompt for an agent ---
def build_system_prompt(agent_profile: dict, agent_state: dict, env: dict, other_agents_actions: list[str]) -> str:
    tendencies = agent_profile["emotion_description"]
    name = agent_profile["name"]

    others_text = ""
    if other_agents_actions:
        others_text = "\n".join(f"- {a}" for a in other_agents_actions)
        others_text = f"\n\n他の存在の行動:\n{others_text}"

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

あなたがいる場所:
{env['description']}

時刻: {env['time']}
日数: {env['day']}日目{others_text}

【重要なルール】
- あなたは言語を知りません。最初は言葉を使えません。
- 行動・感覚・感情を短い描写で表現してください。
- 他の存在がいることは感覚的に分かります。
- あなたは生存本能だけで動きます。
- 回答は必ず以下のJSON形式で返してください:

{{"action": "具体的な行動の描写（50字以内）", "emotion": "今感じている感情（30字以内）", "toward_others": "他の存在への態度（20字以内）", "param_changes": {{"hunger": 0.0, "fatigue": 0.0, "stress": 0.0, "pleasure": 0.0, "safety": 0.0, "social_need": 0.0}}}}

param_changesは各パラメータの変化量です（-0.2〜+0.2の範囲）。
行動の結果として自然な変化を記述してください。"""


# --- Call Claude API ---
def call_agent(client: anthropic.Anthropic, system: str, name: str) -> dict:
    try:
        response = client.messages.create(
            model=MODEL,
            max_tokens=MAX_TOKENS,
            system=system,
            messages=[{"role": "user", "content": "あなたは今、目を覚ました。何をする？"}]
        )
        text = response.content[0].text.strip()

        # Extract JSON from response
        start = text.find("{")
        end = text.rfind("}") + 1
        if start >= 0 and end > start:
            result = json.loads(text[start:end])
            return result
        else:
            return {
                "action": text[:50],
                "emotion": "不明",
                "toward_others": "不明",
                "param_changes": {}
            }
    except Exception as e:
        return {
            "action": f"[エラー: {e}]",
            "emotion": "不明",
            "toward_others": "不明",
            "param_changes": {}
        }


# --- Update agent state ---
def update_state(agent_state: dict, changes: dict) -> dict:
    for key, delta in changes.items():
        if key in agent_state and isinstance(agent_state[key], (int, float)):
            agent_state[key] = max(0.0, min(1.0, agent_state[key] + delta))
    return agent_state


# --- Update environment ---
def advance_environment(env: dict, turn: int) -> dict:
    # Time progression
    times = ["dawn", "morning", "noon", "afternoon", "evening", "night"]
    env["time"] = times[turn % len(times)]

    # Food decreases as consumed
    if env["resources"]["food_nearby"] > 0 and turn % 3 == 0:
        env["resources"]["food_nearby"] = max(0, env["resources"]["food_nearby"] - 1)

    # Danger fluctuates
    if turn % 5 == 0:
        env["resources"]["danger_level"] = min(1.0, env["resources"]["danger_level"] + 0.1)

    # Day progression
    if turn % 6 == 0 and turn > 0:
        env["day"] += 1
        env["resources"]["food_nearby"] = min(5, env["resources"]["food_nearby"] + 2)

    return env


# --- Log turn ---
def log_turn(log_file, turn: int, env: dict, results: dict, states: dict):
    log_file.write(f"\n{'='*60}\n")
    log_file.write(f"Turn {turn} | {env['time']} | Day {env['day']}\n")
    log_file.write(f"Food: {env['resources']['food_nearby']} | Danger: {env['resources']['danger_level']:.1f}\n")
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


# --- Session memory wipe ---
def wipe_memory_keep_emotion(state: dict) -> dict:
    """セッション間: 記憶を消去し、感情パラメータのみ引き継ぐ"""
    for agent_name in state["agents"]:
        state["agents"][agent_name]["memory"] = []
        state["agents"][agent_name]["last_action"] = None
        # hunger/fatigue/stress/pleasure/safety/social_need は引き継ぐ
    return state


# --- Main ---
def main():
    # Check API key
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        print("[ERROR] ANTHROPIC_API_KEY が設定されていません")
        print("  export ANTHROPIC_API_KEY='sk-ant-xxxxx'")
        sys.exit(1)

    client = anthropic.Anthropic(api_key=api_key)

    # Load agents
    agents = {
        "Agent-A": load_agent("musashi"),
        "Agent-B": load_agent("tsuji"),
        "Agent-C": load_agent("amagumo"),
    }

    # Load initial state
    state = load_state()

    # Create log file
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = LOGS_DIR / f"experiment_{timestamp}.log"

    print(f"感情エンジン実験 Phase 1")
    print(f"エージェント: {', '.join(agents.keys())}")
    print(f"セッション数: {SESSIONS} x {TURNS_PER_SESSION}ターン")
    print(f"ログ: {log_path}")
    print(f"{'='*60}")

    with open(log_path, "w", encoding="utf-8") as log_file:
        log_file.write(f"# 感情エンジン実験 Phase 1\n")
        log_file.write(f"# 開始: {datetime.now().isoformat()}\n")
        log_file.write(f"# モデル: {MODEL}\n")
        log_file.write(f"# エージェント: Agent-A(ENTP感情), Agent-B(INFJ感情), Agent-C(ISFJ感情)\n\n")

        for session in range(SESSIONS):
            print(f"\n--- Session {session + 1}/{SESSIONS} ---")
            log_file.write(f"\n{'#'*60}\n")
            log_file.write(f"# SESSION {session + 1}\n")
            log_file.write(f"{'#'*60}\n")

            if session > 0:
                state = wipe_memory_keep_emotion(state)
                log_file.write("[Memory wiped. Emotion state carried over.]\n")

            for turn in range(TURNS_PER_SESSION):
                print(f"  Turn {turn + 1}/{TURNS_PER_SESSION}...", end=" ", flush=True)

                # Advance environment
                global_turn = session * TURNS_PER_SESSION + turn
                state["environment"] = advance_environment(state["environment"], global_turn)

                # Collect previous actions for context
                prev_actions = {}
                for name in agents:
                    last = state["agents"][name].get("last_action")
                    if last:
                        prev_actions[name] = last

                # Each agent takes a turn
                results = {}
                for agent_name, agent_profile in agents.items():
                    agent_state = state["agents"][agent_name]

                    # Other agents' recent actions
                    others = [f"{k}: {v}" for k, v in prev_actions.items() if k != agent_name]

                    system = build_system_prompt(
                        agent_profile, agent_state,
                        state["environment"], others
                    )

                    result = call_agent(client, system, agent_name)
                    results[agent_name] = result

                    # Update state
                    changes = result.get("param_changes", {})
                    state["agents"][agent_name] = update_state(agent_state, changes)
                    state["agents"][agent_name]["last_action"] = result.get("action", "")

                    # Natural hunger/fatigue increase
                    state["agents"][agent_name]["hunger"] = min(1.0, state["agents"][agent_name]["hunger"] + 0.03)
                    state["agents"][agent_name]["fatigue"] = min(1.0, state["agents"][agent_name]["fatigue"] + 0.02)

                # Log
                log_turn(log_file, global_turn, state["environment"], results, state["agents"])
                save_state(state)

                # Print summary
                for name, r in results.items():
                    print(f"{name}: {r.get('action', '?')[:30]}", end=" | ")
                print()

                # Rate limiting
                time.sleep(1)

        log_file.write(f"\n# 終了: {datetime.now().isoformat()}\n")

    print(f"\n{'='*60}")
    print(f"実験完了。ログ: {log_path}")
    print(f"最終状態: {STATES_DIR / 'current_state.json'}")


if __name__ == "__main__":
    main()
