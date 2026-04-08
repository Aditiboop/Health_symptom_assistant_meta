"""
Health Symptom Intake RL Environment
OpenAI Gym-style environment for medical question selection
"""

import numpy as np
import json
import pandas as pd
from sklearn.datasets import fetch_openml
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass, field
from enum import IntEnum


# ─── UCI Dataset Integration ───────────────────────────────────────────────────
class UCIDatasetManager:
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._data = None
            cls._instance._iterator = None
        return cls._instance

    def load_dataset(self):
        if self._data is None:
            # Load Heart Disease dataset from UCI (via OpenML)
            self._data = fetch_openml(name='heart-disease', version=1, as_frame=True)
            self._data.frame = self._data.frame.dropna()
        self.reset_iterator()

    def reset_iterator(self):
        if self._data is not None:
            self._iterator = iter(self._data.frame.sample(frac=1, random_state=42).itertuples(index=False))

    def get_next_sample(self) -> Optional[pd.Series]:
        if self._iterator is None:
            self.load_dataset()
        try:
            return next(self._iterator)
        except StopIteration:
            self.reset_iterator()
            return next(self._iterator)


uci_manager = UCIDatasetManager()


# ─── Risk Levels ────────────────────────────────────────────────────────────
class RiskLevel(IntEnum):
    LOW = 0
    MEDIUM = 1
    HIGH = 2
    CRITICAL = 3


# ─── Patient State ───────────────────────────────────────────────────────────
@dataclass
class PatientState:
    session_id: str
    age: int
    gender: str  # "male" | "female" | "other"
    symptoms: Dict[str, float] = field(default_factory=dict)   # symptom_id → severity (0-1)
    answer_history: Dict[str, Any] = field(default_factory=dict)  # question_id → answer
    asked_questions: List[str] = field(default_factory=list)
    risk_score: float = 0.0
    diagnosis_probs: Dict[str, float] = field(default_factory=dict)
    step_count: int = 0
    done: bool = False

    @property
    def age_group(self) -> str:
        if self.age < 12:
            return "child"
        elif self.age < 60:
            return "adult"
        return "elderly"

    def to_vector(self, symptom_list: List[str], question_list: List[str]) -> np.ndarray:
        """Encode state as flat numpy vector for RL model."""
        age_norm = self.age / 100.0
        gender_enc = [1, 0, 0] if self.gender == "male" else ([0, 1, 0] if self.gender == "female" else [0, 0, 1])
        symptom_vec = [self.symptoms.get(s, 0.0) for s in symptom_list]
        asked_vec = [1.0 if q in self.asked_questions else 0.0 for q in question_list]
        risk_vec = [self.risk_score]
        return np.array([age_norm] + gender_enc + symptom_vec + asked_vec + risk_vec, dtype=np.float32)


# ─── Question Bank ───────────────────────────────────────────────────────────
QUESTION_BANK = [
    {"id": "q_chief_complaint",    "text": "What is your main health concern today?",                   "category": "general",        "symptom_map": [],                           "age_groups": ["child","adult","elderly"]},
    {"id": "q_fever",              "text": "Do you have a fever or feel unusually warm?",               "category": "vital",          "symptom_map": ["fever"],                    "age_groups": ["child","adult","elderly"]},
    {"id": "q_fever_duration",     "text": "How long have you had the fever?",                          "category": "vital",          "symptom_map": ["fever"],                    "age_groups": ["child","adult","elderly"]},
    {"id": "q_cough",              "text": "Are you experiencing a cough?",                             "category": "respiratory",    "symptom_map": ["cough"],                    "age_groups": ["child","adult","elderly"]},
    {"id": "q_cough_type",         "text": "Is the cough dry or productive (with mucus)?",              "category": "respiratory",    "symptom_map": ["cough","chest_congestion"], "age_groups": ["adult","elderly"]},
    {"id": "q_shortness_breath",   "text": "Are you having difficulty breathing or shortness of breath?","category": "respiratory",   "symptom_map": ["shortness_of_breath"],      "age_groups": ["child","adult","elderly"]},
    {"id": "q_chest_pain",         "text": "Do you have any chest pain or tightness?",                  "category": "cardiac",        "symptom_map": ["chest_pain"],               "age_groups": ["adult","elderly"]},
    {"id": "q_chest_pain_radiation","text": "Does the pain spread to your arm, neck, or jaw?",          "category": "cardiac",        "symptom_map": ["chest_pain","radiating_pain"],"age_groups": ["adult","elderly"]},
    {"id": "q_headache",           "text": "Do you have a headache?",                                   "category": "neurological",   "symptom_map": ["headache"],                 "age_groups": ["child","adult","elderly"]},
    {"id": "q_headache_severity",  "text": "On a scale of 1–10, how severe is your headache?",          "category": "neurological",   "symptom_map": ["headache"],                 "age_groups": ["adult","elderly"]},
    {"id": "q_nausea",             "text": "Are you feeling nauseous or have you vomited?",             "category": "gastrointestinal","symptom_map": ["nausea","vomiting"],        "age_groups": ["child","adult","elderly"]},
    {"id": "q_abdominal_pain",     "text": "Do you have any stomach or abdominal pain?",                "category": "gastrointestinal","symptom_map": ["abdominal_pain"],           "age_groups": ["child","adult","elderly"]},
    {"id": "q_diarrhea",           "text": "Have you had diarrhea recently?",                           "category": "gastrointestinal","symptom_map": ["diarrhea"],                 "age_groups": ["child","adult","elderly"]},
    {"id": "q_fatigue",            "text": "Are you feeling unusually tired or fatigued?",              "category": "general",        "symptom_map": ["fatigue"],                  "age_groups": ["child","adult","elderly"]},
    {"id": "q_sore_throat",        "text": "Do you have a sore throat?",                               "category": "ENT",            "symptom_map": ["sore_throat"],              "age_groups": ["child","adult","elderly"]},
    {"id": "q_runny_nose",         "text": "Do you have a runny or blocked nose?",                     "category": "ENT",            "symptom_map": ["rhinorrhea"],               "age_groups": ["child","adult","elderly"]},
    {"id": "q_rash",               "text": "Have you noticed any skin rash or unusual spots?",         "category": "dermatological",  "symptom_map": ["rash"],                     "age_groups": ["child","adult","elderly"]},
    {"id": "q_joint_pain",         "text": "Do you have pain or swelling in any joints?",              "category": "musculoskeletal", "symptom_map": ["joint_pain"],               "age_groups": ["adult","elderly"]},
    {"id": "q_urination",          "text": "Any changes in urination — frequency, color, or burning?", "category": "urological",     "symptom_map": ["dysuria","frequent_urination"],"age_groups": ["adult","elderly"]},
    {"id": "q_dizziness",          "text": "Are you feeling dizzy or lightheaded?",                    "category": "neurological",   "symptom_map": ["dizziness"],                "age_groups": ["adult","elderly"]},
    {"id": "q_confusion",          "text": "Have you experienced confusion or memory issues?",         "category": "neurological",   "symptom_map": ["confusion"],                "age_groups": ["adult","elderly"]},
    {"id": "q_weight_loss",        "text": "Have you had unexplained weight loss recently?",           "category": "general",        "symptom_map": ["weight_loss"],              "age_groups": ["adult","elderly"]},
    {"id": "q_night_sweats",       "text": "Do you experience night sweats?",                          "category": "general",        "symptom_map": ["night_sweats"],             "age_groups": ["adult","elderly"]},
    {"id": "q_allergies",          "text": "Do you have any known allergies?",                         "category": "history",        "symptom_map": [],                           "age_groups": ["child","adult","elderly"]},
    {"id": "q_medications",        "text": "Are you currently taking any medications?",                "category": "history",        "symptom_map": [],                           "age_groups": ["adult","elderly"]},
    {"id": "q_travel",             "text": "Have you traveled outside your region in the last month?", "category": "history",        "symptom_map": [],                           "age_groups": ["adult","elderly"]},
    {"id": "q_contact_sick",       "text": "Have you been in contact with someone who was ill?",       "category": "history",        "symptom_map": [],                           "age_groups": ["child","adult","elderly"]},
    {"id": "q_bp_high",            "text": "Do you have a history of high blood pressure?",            "category": "cardiac",        "symptom_map": ["hypertension"],             "age_groups": ["adult","elderly"]},
    {"id": "q_diabetes",           "text": "Do you have diabetes or elevated blood sugar?",            "category": "metabolic",      "symptom_map": ["diabetes"],                 "age_groups": ["adult","elderly"]},
    {"id": "q_smoking",            "text": "Do you smoke or use tobacco products?",                    "category": "history",        "symptom_map": [],                           "age_groups": ["adult","elderly"]},
]

# Symptom → Condition probability mapping (simplified Bayesian prior)
CONDITION_SYMPTOM_MAP = {
    "Common Cold":          {"fever":0.5,"cough":0.9,"sore_throat":0.8,"rhinorrhea":0.9,"fatigue":0.5},
    "Influenza":            {"fever":0.9,"cough":0.8,"fatigue":0.9,"headache":0.7,"sore_throat":0.5,"joint_pain":0.6},
    "COVID-19":             {"fever":0.8,"cough":0.7,"shortness_of_breath":0.5,"fatigue":0.7,"headache":0.5},
    "Pneumonia":            {"fever":0.9,"cough":0.9,"shortness_of_breath":0.8,"chest_pain":0.5,"fatigue":0.8},
    "Acute Bronchitis":     {"cough":0.95,"chest_congestion":0.8,"fever":0.4,"fatigue":0.6},
    "Strep Throat":         {"sore_throat":0.95,"fever":0.8,"headache":0.5,"nausea":0.3},
    "Gastroenteritis":      {"nausea":0.9,"vomiting":0.8,"diarrhea":0.9,"abdominal_pain":0.8,"fever":0.5},
    "UTI":                  {"dysuria":0.95,"frequent_urination":0.9,"fever":0.4,"abdominal_pain":0.4},
    "Migraine":             {"headache":0.95,"nausea":0.7,"dizziness":0.5},
    "Hypertensive Crisis":  {"headache":0.8,"dizziness":0.7,"chest_pain":0.5,"hypertension":0.95},
    "Cardiac Event":        {"chest_pain":0.9,"radiating_pain":0.8,"shortness_of_breath":0.7,"dizziness":0.6},
    "Dengue Fever":         {"fever":0.95,"joint_pain":0.9,"rash":0.6,"headache":0.8,"fatigue":0.8},
    "Allergic Reaction":    {"rash":0.9,"rhinorrhea":0.7,"shortness_of_breath":0.4},
    "Diabetes (Undiagnosed)":{"fatigue":0.8,"frequent_urination":0.9,"weight_loss":0.7,"diabetes":0.6},
    "Tuberculosis":         {"cough":0.9,"night_sweats":0.8,"weight_loss":0.8,"fatigue":0.9,"fever":0.7},
}

HIGH_RISK_CONDITIONS = {"Cardiac Event", "Hypertensive Crisis", "Pneumonia", "COVID-19"}
HIGH_RISK_SYMPTOMS   = {"chest_pain", "shortness_of_breath", "confusion", "radiating_pain"}


class HealthIntakeEnv:
    """
    RL Environment for health symptom intake.
    Follows OpenAI Gym-like interface.
    """

    MAX_QUESTIONS = 15
    CONFIDENCE_THRESHOLD = 0.72
    MIN_QUESTIONS = 3

    def __init__(self):
        self.question_bank = QUESTION_BANK
        self.question_ids = [q["id"] for q in self.question_bank]
        self.symptom_list = sorted({s for q in self.question_bank for s in q["symptom_map"]})
        self.state: Optional[PatientState] = None

    # ── Gym interface ──────────────────────────────────────────────────────────

    def reset(self, session_id: str, age: int, gender: str) -> np.ndarray:
        self.state = PatientState(session_id=session_id, age=age, gender=gender)
        # Reset UCI dataset iterator
        uci_manager.reset_iterator()
        return self._get_obs()

    def step(self, action: int, answer: Any) -> Tuple[np.ndarray, float, bool, Dict]:
        """
        action: index into question_ids
        answer: user's answer (str, bool, or numeric)
        Returns: (obs, reward, done, info)
        """
        assert self.state is not None, "Call reset() first."
        q = self.question_bank[action]
        q_id = q["id"]

        # Record answer
        self.state.answer_history[q_id] = answer
        self.state.asked_questions.append(q_id)
        self.state.step_count += 1

        # Update symptom vector
        self._update_symptoms(q, answer)

        # Recompute risk + diagnosis
        self._compute_diagnosis()
        self._compute_risk()

        # Calculate reward
        reward = self._calculate_reward(q_id, answer)

        # Check termination
        done = self._should_terminate()
        self.state.done = done

        obs = self._get_obs()
        info = {
            "risk_score": self.state.risk_score,
            "diagnosis_probs": self.state.diagnosis_probs,
            "step": self.state.step_count,
        }
        return obs, reward, done, info

    def get_valid_actions(self) -> List[int]:
        """Return indices of questions not yet asked and appropriate for age group."""
        valid = []
        for i, q in enumerate(self.question_bank):
            if q["id"] not in self.state.asked_questions:
                if self.state.age_group in q["age_groups"]:
                    valid.append(i)
        return valid

    # ── Internal helpers ───────────────────────────────────────────────────────

    def _get_obs(self) -> np.ndarray:
        return self.state.to_vector(self.symptom_list, self.question_ids)

    def _update_symptoms(self, question: Dict, answer: Any):
        """Convert answer to symptom severity updates."""
        if not question["symptom_map"]:
            return
        # Normalize answer to 0-1
        if isinstance(answer, bool):
            severity = 1.0 if answer else 0.0
        elif isinstance(answer, (int, float)):
            severity = float(answer) / 10.0  # assume 0-10 scale
        elif isinstance(answer, str):
            pos = ["yes", "severe", "a lot", "very", "always", "definitely"]
            neg = ["no", "none", "never", "not at all"]
            answer_l = answer.lower()
            if any(p in answer_l for p in pos):
                severity = 0.9
            elif any(n in answer_l for n in neg):
                severity = 0.0
            else:
                severity = 0.5
        else:
            severity = 0.5

        for symptom in question["symptom_map"]:
            self.state.symptoms[symptom] = max(self.state.symptoms.get(symptom, 0.0), severity)

    def _compute_diagnosis(self):
        """Naive Bayes-style probability estimation."""
        probs = {}
        for condition, symptom_probs in CONDITION_SYMPTOM_MAP.items():
            score = 1.0
            for symptom, p_symptom_given_condition in symptom_probs.items():
                observed = self.state.symptoms.get(symptom, None)
                if observed is not None:
                    if observed > 0.3:
                        score *= p_symptom_given_condition
                    else:
                        score *= (1 - p_symptom_given_condition)
            probs[condition] = score

        total = sum(probs.values()) or 1.0
        self.state.diagnosis_probs = {k: v / total for k, v in probs.items()}

    def _compute_risk(self):
        """Compute risk score 0-1 based on symptoms and top diagnosis."""
        base = 0.0
        # High-risk symptom boost
        for s in HIGH_RISK_SYMPTOMS:
            if self.state.symptoms.get(s, 0) > 0.5:
                base += 0.25
        # High-risk condition contribution
        for cond in HIGH_RISK_CONDITIONS:
            base += self.state.diagnosis_probs.get(cond, 0) * 0.5
        # Age modifier
        if self.state.age > 65 or self.state.age < 5:
            base *= 1.3
        self.state.risk_score = min(1.0, base)

    def _calculate_reward(self, q_id: str, answer: Any) -> float:
        reward = 0.0
        # Penalty for redundant questions
        if q_id in self.state.asked_questions[:-1]:
            return -1.0
        # Reward for uncovering high-risk symptoms early
        for s in HIGH_RISK_SYMPTOMS:
            if s in self.state.symptoms and self.state.symptoms[s] > 0.5:
                if self.state.step_count <= 5:
                    reward += 0.5
        # Reward for diagnostic confidence
        top_prob = max(self.state.diagnosis_probs.values()) if self.state.diagnosis_probs else 0
        reward += top_prob * 0.3
        # Penalty for too many questions
        if self.state.step_count > 10:
            reward -= 0.1 * (self.state.step_count - 10)
        return reward

    def _should_terminate(self) -> bool:
        if self.state.step_count < self.MIN_QUESTIONS:
            return False
        if self.state.step_count >= self.MAX_QUESTIONS:
            return True
        top_prob = max(self.state.diagnosis_probs.values()) if self.state.diagnosis_probs else 0
        if top_prob >= self.CONFIDENCE_THRESHOLD:
            return True
        # Emergency stop for critical risk
        if self.state.risk_score > 0.85:
            return True
        return False

    def get_top_diagnoses(self, n: int = 3) -> List[Tuple[str, float]]:
        sorted_dx = sorted(self.state.diagnosis_probs.items(), key=lambda x: x[1], reverse=True)
        return sorted_dx[:n]

    def get_state_snapshot(self) -> Dict:
        return {
            "session_id": self.state.session_id,
            "age": self.state.age,
            "gender": self.state.gender,
            "age_group": self.state.age_group,
            "symptoms": self.state.symptoms,
            "asked_questions": self.state.asked_questions,
            "risk_score": self.state.risk_score,
            "risk_level": self._risk_label(),
            "top_diagnoses": self.get_top_diagnoses(),
            "step_count": self.state.step_count,
            "done": self.state.done,
        }

    def _risk_label(self) -> str:
        r = self.state.risk_score
        if r < 0.25: return "low"
        if r < 0.55: return "medium"
        if r < 0.80: return "high"
        return "critical"
