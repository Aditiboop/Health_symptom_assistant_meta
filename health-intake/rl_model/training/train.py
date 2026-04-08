"""
Training loop for the DQN Health Intake Agent
Uses simulated patient episodes from the HealthIntakeEnv
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))

import numpy as np
import random
import json
from typing import Dict, List
from collections import defaultdict

from rl_model.environment.health_env import (
    HealthIntakeEnv, CONDITION_SYMPTOM_MAP, HIGH_RISK_CONDITIONS
)
from rl_model.agent.dqn_agent import DQNAgent


# ─── Simulated Patient Generator ─────────────────────────────────────────────
def generate_patient_profile() -> Dict:
    """Synthesize a realistic patient with a ground-truth condition."""
    condition = random.choice(list(CONDITION_SYMPTOM_MAP.keys()))
    symptoms = CONDITION_SYMPTOM_MAP[condition]
    age = random.randint(5, 85)
    gender = random.choice(["male", "female"])
    return {"condition": condition, "symptoms": symptoms, "age": age, "gender": gender}


def simulate_answer(question_id: str, patient: Dict) -> str:
    """Generate a realistic answer based on patient's condition."""
    q_symptom_map = {
        "q_fever":        ["fever"],
        "q_cough":        ["cough"],
        "q_shortness_breath": ["shortness_of_breath"],
        "q_chest_pain":   ["chest_pain"],
        "q_headache":     ["headache"],
        "q_nausea":       ["nausea", "vomiting"],
        "q_abdominal_pain": ["abdominal_pain"],
        "q_diarrhea":     ["diarrhea"],
        "q_fatigue":      ["fatigue"],
        "q_sore_throat":  ["sore_throat"],
        "q_runny_nose":   ["rhinorrhea"],
        "q_rash":         ["rash"],
        "q_joint_pain":   ["joint_pain"],
        "q_urination":    ["dysuria", "frequent_urination"],
        "q_dizziness":    ["dizziness"],
        "q_weight_loss":  ["weight_loss"],
        "q_night_sweats": ["night_sweats"],
        "q_chest_pain_radiation": ["radiating_pain"],
        "q_bp_high":      ["hypertension"],
        "q_diabetes":     ["diabetes"],
    }

    relevant = q_symptom_map.get(question_id, [])
    has_symptom = any(patient["symptoms"].get(s, 0) > 0.5 for s in relevant)

    if not relevant:
        return random.choice(["No", "Not that I know of", "Maybe", "Yes"])

    if has_symptom:
        severity = max(patient["symptoms"].get(s, 0) for s in relevant if s in patient["symptoms"])
        if severity > 0.8:
            return random.choice(["Yes, severely", "Yes, it's quite bad", "Yes"])
        return random.choice(["Yes", "A little", "Yes, mildly"])
    return random.choice(["No", "Not really", "No, I don't think so"])


# ─── Training ─────────────────────────────────────────────────────────────────
def train(
    num_episodes: int = 2000,
    save_path: str = "checkpoints/dqn_health_agent.pt",
    log_interval: int = 100,
):
    env = HealthIntakeEnv()
    state_dim = len(env.symptom_list) + len(env.question_ids) + 1 + 1 + 3  # age + gender_enc + symptoms + asked + risk
    action_dim = len(env.question_ids)

    agent = DQNAgent(
        state_dim=state_dim,
        action_dim=action_dim,
        lr=1e-3,
        gamma=0.95,
        epsilon_start=1.0,
        epsilon_end=0.05,
        epsilon_decay=0.995,
        batch_size=64,
    )

    metrics = defaultdict(list)
    print(f"Training DQN Agent | state_dim={state_dim} | action_dim={action_dim}")
    print(f"Questions in bank: {action_dim}")

    for episode in range(1, num_episodes + 1):
        patient = generate_patient_profile()
        obs = env.reset(
            session_id=f"train_{episode}",
            age=patient["age"],
            gender=patient["gender"],
        )

        episode_reward = 0.0
        done = False

        while not done:
            valid = env.get_valid_actions()
            if not valid:
                break

            action = agent.select_action(obs, valid)
            q_id = env.question_ids[action]
            answer = simulate_answer(q_id, patient)

            next_obs, reward, done, info = env.step(action, answer)
            next_valid = env.get_valid_actions()

            agent.store(obs, action, reward, next_obs, done, next_valid)
            loss = agent.learn()

            episode_reward += reward
            obs = next_obs

        # Record metrics
        top_dx = env.get_top_diagnoses(1)
        correct = top_dx[0][0] == patient["condition"] if top_dx else False
        metrics["rewards"].append(episode_reward)
        metrics["steps"].append(env.state.step_count)
        metrics["correct"].append(int(correct))
        metrics["risk_scores"].append(env.state.risk_score)
        metrics["epsilon"].append(agent.epsilon)

        if episode % log_interval == 0:
            recent = slice(-log_interval, None)
            avg_r = np.mean(metrics["rewards"][recent])
            avg_s = np.mean(metrics["steps"][recent])
            acc = np.mean(metrics["correct"][recent]) * 100
            print(
                f"Ep {episode:5d} | "
                f"Reward: {avg_r:+.3f} | "
                f"Steps: {avg_s:.1f} | "
                f"Accuracy: {acc:.1f}% | "
                f"ε: {agent.epsilon:.3f}"
            )

    agent.save(save_path)
    print(f"\nModel saved to {save_path}")

    # Save metrics
    with open("checkpoints/training_metrics.json", "w") as f:
        json.dump({k: [float(x) for x in v] for k, v in metrics.items()}, f, indent=2)
    print("Metrics saved to checkpoints/training_metrics.json")
    return agent, metrics


if __name__ == "__main__":
    os.makedirs("checkpoints", exist_ok=True)
    train(num_episodes=3000)
