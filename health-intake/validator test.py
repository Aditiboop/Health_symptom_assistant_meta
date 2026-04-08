import requests
import subprocess
import re
import json
import time
from concurrent.futures import ThreadPoolExecutor

BASE_URL = "http://localhost:8000"

RESULTS = []


def log_result(test, passed, message=""):
    status = "PASS" if passed else "FAIL"
    RESULTS.append((test, status, message))
    print(f"[{status}] {test} - {message}")


# 1. Endpoint Integrity
def test_endpoints():
    try:
        r = requests.get(f"{BASE_URL}/reset")
        log_result("/reset endpoint", r.status_code == 200)

        r = requests.post(f"{BASE_URL}/step", json={"action": {"symptom": "test"}})
        log_result("/step endpoint", r.status_code == 200)

        r = requests.get(f"{BASE_URL}/state")
        log_result("/state endpoint", r.status_code == 200)

    except Exception as e:
        log_result("Endpoint Integrity", False, str(e))


# 2. YAML Check
def test_openenv_yaml():
    try:
        with open("openenv.yaml", "r") as f:
            content = f.read()

        required_keys = ["reset", "step", "state"]
        passed = all(key in content for key in required_keys)

        log_result("openenv.yaml structure", passed)

    except Exception as e:
        log_result("openenv.yaml", False, str(e))


# 3. Logging Format
def test_logging():
    try:
        process = subprocess.Popen(
            ["python", "inference.py"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True
        )

        pattern = re.compile(r"\[(START|STEP|END)\]\s*\{.*\}")

        start_found = False
        end_found = False
        valid = True

        for line in process.stdout:
            line = line.strip()

            if "[START]" in line:
                start_found = True
            if "[END]" in line:
                end_found = True

            if not pattern.match(line):
                valid = False

        process.wait(timeout=30)

        passed = valid and start_found and end_found
        log_result("Logging Format", passed)

    except Exception as e:
        log_result("Logging Format", False, str(e))


# 4. Reward Test
def test_reward_logic():
    scenarios = [
        {"symptom": "fever"},
        {"symptom": "cough"},
        {"symptom": "pain"},
        {"symptom": "fatigue"},
        {"symptom": "headache"},
    ]

    try:
        passed = True

        for s in scenarios:
            r = requests.post(f"{BASE_URL}/step", json={"action": s})
            data = r.json()
            reward = float(data.get("reward", -1))

            if not (0.0 <= reward <= 1.0):
                passed = False
                break

        log_result("Reward Range", passed)

    except Exception as e:
        log_result("Reward Logic", False, str(e))


# 5. Load Test
def test_load():
    def call():
        try:
            requests.get(f"{BASE_URL}/state")
            return True
        except:
            return False

    try:
        start = time.time()

        with ThreadPoolExecutor(max_workers=10) as executor:
            results = list(executor.map(lambda _: call(), range(50)))

        duration = time.time() - start
        passed = all(results) and duration < 1200

        log_result("Load Test (<20min)", passed, f"Time: {duration:.2f}s")

    except Exception as e:
        log_result("Load Test", False, str(e))


# 6. Error Handling
def test_error_handling():
    try:
        r = requests.post(f"{BASE_URL}/step", json={})
        passed = r.status_code in [200, 400]

        log_result("Error Handling", passed)

    except Exception as e:
        log_result("Error Handling", False, str(e))


# FINAL SUMMARY
def summary():
    print("\n===== FINAL REPORT =====")
    fails = [r for r in RESULTS if r[1] == "FAIL"]

    if len(fails) == 0:
        print("\n✅ READY FOR SUBMISSION")
    else:
        print("\n❌ NOT READY")
        for f in fails:
            print(f)


if __name__ == "__main__":
    print("Starting Validation Tests...\n")

    test_endpoints()
    test_openenv_yaml()
    test_logging()
    test_reward_logic()
    test_load()
    test_error_handling()

    summary()