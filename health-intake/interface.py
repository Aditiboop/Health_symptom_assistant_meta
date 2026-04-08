import requests
import json
import time
import sys

BASE_URL = "http://localhost:8000"  # change if deployed
TIMEOUT = 5


def safe_print(tag, payload):
    try:
        print(f"[{tag}] " + json.dumps(payload, separators=(",", ":")))
        sys.stdout.flush()
    except Exception as e:
        print(f"[ERROR] {{\"message\":\"print_failed\",\"error\":\"{str(e)}\"}}")
        sys.stdout.flush()


def call_reset():
    r = requests.get(f"{BASE_URL}/reset", timeout=TIMEOUT)
    r.raise_for_status()
    return r.json()


def call_step(action):
    r = requests.post(f"{BASE_URL}/step", json={"action": action}, timeout=TIMEOUT)
    r.raise_for_status()
    return r.json()


def call_state():
    r = requests.get(f"{BASE_URL}/state", timeout=TIMEOUT)
    r.raise_for_status()
    return r.json()


def main():
    start_time = time.time()

    try:
        # START
        reset_data = call_reset()
        safe_print("START", {"state": reset_data.get("state", {}), "ts": time.time()})

        # Simulated agent loop (5 steps max)
        actions = [
            {"symptom": "fever"},
            {"symptom": "cough"},
            {"symptom": "fatigue"},
            {"symptom": "headache"},
            {"symptom": "nausea"},
        ]

        total_reward = 0.0
        done = False

        for i, act in enumerate(actions):
            if done:
                break

            step_data = call_step(act)

            # Validate reward bounds defensively
            reward = float(step_data.get("reward", 0.0))
            reward = max(0.0, min(1.0, reward))

            total_reward += reward
            done = bool(step_data.get("done", False))

            safe_print(
                "STEP",
                {
                    "step": i + 1,
                    "action": act,
                    "reward": reward,
                    "done": done,
                    "state": step_data.get("state", {}),
                    "ts": time.time(),
                },
            )

        # END
        final_state = call_state()
        duration = time.time() - start_time
        safe_print(
            "END",
            {
                "total_reward": round(total_reward, 4),
                "steps": i + 1,
                "done": done,
                "duration_sec": round(duration, 4),
                "final_state": final_state.get("state", {}),
                "ts": time.time(),
            },
        )

    except requests.exceptions.Timeout:
        safe_print("END", {"error": "timeout", "ts": time.time()})
    except requests.exceptions.RequestException as e:
        safe_print("END", {"error": "request_failed", "detail": str(e), "ts": time.time()})
    except Exception as e:
        safe_print("END", {"error": "unknown", "detail": str(e), "ts": time.time()})


if __name__ == "__main__":
    main()
