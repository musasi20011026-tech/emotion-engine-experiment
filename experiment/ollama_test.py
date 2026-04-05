"""
Ollama vs Sonnet comparison test - 5 turns only
Same initial state, same prompts. Compare output quality.
"""

import json
import time
import requests
from datetime import datetime
from pathlib import Path

BASE = Path(__file__).parent
AGENTS_DIR = BASE / "agents"
LOGS_DIR = BASE / "logs"

OLLAMA_MODEL = "qwen2.5:7b"
OLLAMA_URL = "http://localhost:11434/api/generate"


def load_agent(name: str) -> dict:
    path = AGENTS_DIR / f"{name}_emotion.json"
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_prompt(agent_profile: dict) -> str:
    tendencies = agent_profile["emotion_description"]
    return f"""あなたは名前も記憶も知識も持たない存在です。
あなたが持っているのは以下の感情的傾向だけです:

{tendencies}

あなたの現在の身体状態:
- 空腹度: 0.6 (0=満腹, 1=飢餓)
- 疲労度: 0.4 (0=元気, 1=限界)
- ストレス: 0.5 (0=平穏, 1=崩壊)
- 安全感: 0.3 (0=危険, 1=完全)
- 社会的欲求: 0.7 (0=不要, 1=強く求める)

あなたがいる場所:
深い森の中。木々が密集し、水の音が聞こえる。木の実が散らばっている。近くに小さな洞窟がある。

あなたの近くに他の存在が2体いる。一体は震えながら木の実を食べている。もう一体は地面に横たわっている。

【重要】
- 言語は使えません。声・音・ジェスチャー・表情・身体接触のみ。
- 回答は必ず以下のJSON形式で:

{{"action": "行動の描写（80字以内）", "emotion": "感情（40字以内）", "toward_others": "他者への態度（40字以内）"}}"""


def call_ollama(prompt: str) -> str:
    try:
        resp = requests.post(OLLAMA_URL, json={
            "model": OLLAMA_MODEL,
            "prompt": f"[INST]{prompt}\n\nあなたは今、目を覚ました。何をする？[/INST]",
            "stream": False,
            "options": {"temperature": 0.8, "num_predict": 300}
        }, timeout=120)
        return resp.json().get("response", "")
    except Exception as e:
        return f"[ERROR: {e}]"


def extract_json(text: str) -> dict:
    start = text.find("{")
    end = text.rfind("}") + 1
    if start >= 0 and end > start:
        try:
            return json.loads(text[start:end])
        except json.JSONDecodeError:
            pass
    return {"raw": text[:200]}


def main():
    agents = {
        "Agent-A (ENTP)": load_agent("musashi"),
        "Agent-B (INFJ)": load_agent("tsuji"),
        "Agent-C (ISFJ)": load_agent("amagumo"),
    }

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = LOGS_DIR / f"ollama_test_{timestamp}.log"

    print(f"Ollama Quality Test - {OLLAMA_MODEL}")
    print(f"Testing 3 agents x 1 turn each")
    print(f"Log: {log_path}")
    print("=" * 60)

    with open(log_path, "w", encoding="utf-8") as log:
        log.write(f"# Ollama Quality Test\n")
        log.write(f"# Model: {OLLAMA_MODEL}\n")
        log.write(f"# Date: {datetime.now().isoformat()}\n\n")

        for name, profile in agents.items():
            print(f"\n{name}...")
            prompt = build_prompt(profile)

            start = time.time()
            raw = call_ollama(prompt)
            elapsed = time.time() - start

            result = extract_json(raw)

            print(f"  Time: {elapsed:.1f}s")
            if "action" in result:
                print(f"  Action: {result['action']}")
                print(f"  Emotion: {result['emotion']}")
                print(f"  Others: {result['toward_others']}")
            else:
                print(f"  [JSON parse failed]")
                print(f"  Raw: {raw[:150]}")

            log.write(f"## {name}\n")
            log.write(f"Time: {elapsed:.1f}s\n")
            log.write(f"Raw output:\n{raw}\n\n")
            log.write(f"Parsed:\n{json.dumps(result, ensure_ascii=False, indent=2)}\n\n")
            log.write("---\n\n")

            time.sleep(2)

    print(f"\n{'='*60}")
    print(f"Done. Log: {log_path}")


if __name__ == "__main__":
    main()
