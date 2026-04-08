# MedIntake — AI Health Symptom Intake Assistant

A production-ready, RL-powered clinical intake chatbot that dynamically questions patients like a doctor — asking the minimum questions needed to maximise diagnostic accuracy.

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────────┐
│                        Frontend                          │
│   HTML + CSS + JS  │  Chatbot UI  │  Voice Input         │
│   Age-adaptive UI  │  Risk Panel  │  Progress Tracker     │
└────────────────────────────┬────────────────────────────┘
                             │ REST API
┌────────────────────────────▼────────────────────────────┐
│                     FastAPI Backend                       │
│  /start-session  /next-question  /submit-answer           │
│  /get-risk       /final-diagnosis                         │
└─────────────┬───────────────────────────┬───────────────┘
              │                           │
┌─────────────▼────────┐    ┌────────────▼───────────────┐
│    RL Agent (DQN)    │    │       MongoDB               │
│  PyTorch DuelingDQN  │    │  sessions / answers         │
│  Question Selection  │    │  diagnosis_results          │
│  Action Masking      │    │  model_logs                 │
└─────────────┬────────┘    └────────────────────────────┘
              │
┌─────────────▼────────────────────────────────────────────┐
│           HealthIntakeEnv  (OpenGym-style)                 │
│  reset() → step(action, answer) → (obs, reward, done)     │
│  State: age + gender + symptoms + history + risk           │
│  Reward: accuracy + efficiency − redundancy                │
└───────────────────────────────────────────────────────────┘
```

---

## Project Structure

```
health-intake/
├── frontend/
│   ├── index.html          # Chatbot UI (3 screens: intake → chat → results)
│   ├── style.css           # Clinical design system
│   └── app.js              # Chat logic, API calls, voice input
│
├── backend/
│   ├── main.py             # FastAPI app entrypoint
│   ├── requirements.txt
│   └── app/
│       ├── core/
│       │   ├── config.py         # Settings (env vars)
│       │   └── agent_manager.py  # Singleton: sessions + RL agent
│       ├── models/
│       │   └── schemas.py        # MongoDB document models
│       └── routes/
│           ├── session.py        # POST /start-session
│           ├── questions.py      # GET /next-question, POST /submit-answer
│           └── diagnosis.py      # GET /get-risk, GET /final-diagnosis
│
└── rl_model/
    ├── environment/
    │   └── health_env.py   # OpenGym-style RL environment
    ├── agent/
    │   └── dqn_agent.py    # Dueling Double DQN + Replay Buffer
    └── training/
        └── train.py        # Training loop with simulated patients
```

---

## Quick Start

### 1. Install dependencies

```bash
cd health-intake/backend
pip install -r requirements.txt
```

### 2. (Optional) Train the RL model

```bash
cd health-intake
python rl_model/training/train.py
# Trains for 3000 episodes, saves to rl_model/checkpoints/
```

> Without a trained checkpoint, the system falls back to a heuristic policy (still functional).

### 3. Start MongoDB

```bash
mongod --dbpath /data/db
# Or use Docker:
docker run -d -p 27017:27017 mongo:7
```

### 4. Run the backend

```bash
cd health-intake/backend
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

### 5. Open the app

Navigate to `http://localhost:8000` in your browser.

---

## API Reference

### `POST /api/start-session`
Begin a new intake session.

**Body:**
```json
{ "age": 34, "gender": "female", "chief_complaint": "I have a fever" }
```

**Response:**
```json
{ "session_id": "uuid", "age_group": "adult", "message": "Session started." }
```

---

### `GET /api/next-question/{session_id}`
Get the next RL-selected question.

**Response:**
```json
{
  "done": false,
  "action_index": 3,
  "question_id": "q_fever",
  "question_text": "Do you have a fever or feel unusually warm?",
  "category": "vital",
  "why_this_question": ["q_fever", "q_cough", "q_fatigue"]
}
```

---

### `POST /api/submit-answer`
Submit patient answer; environment advances.

**Body:**
```json
{ "session_id": "uuid", "action_index": 3, "answer": "Yes, since yesterday" }
```

**Response:** Full state snapshot including `risk_score`, `symptoms`, `done`.

---

### `GET /api/get-risk/{session_id}`
Get real-time risk assessment.

**Response:**
```json
{ "risk_score": 0.72, "risk_level": "high", "symptoms_flagged": {"fever": 0.9} }
```

---

### `GET /api/final-diagnosis/{session_id}`
Get completed diagnosis with ranked conditions.

**Response:**
```json
{
  "diagnoses": [
    { "condition": "Influenza", "probability": 42.3 },
    { "condition": "COVID-19",  "probability": 18.1 }
  ],
  "risk_level": "medium",
  "total_questions": 7,
  "disclaimer": "..."
}
```

---

## RL Model Design

### State Space
| Component | Encoding |
|-----------|----------|
| Age | Normalized float (age/100) |
| Gender | One-hot [male, female, other] |
| Symptoms | Float vector (0–1 severity per symptom) |
| Asked questions | Binary mask |
| Risk score | Float |

### Action Space
30 discrete actions — one per question in the question bank.
Invalid actions (already asked, wrong age group) are masked with −∞.

### Reward Function
| Event | Reward |
|-------|--------|
| Uncovering high-risk symptom early (≤ step 5) | +0.5 |
| Diagnostic confidence gain | +0.3 × top_probability |
| Redundant question | −1.0 |
| Excess questions (> 10) | −0.1 per extra question |

### Network Architecture
```
Input (state_dim)
     ↓
Shared: Linear→LayerNorm→ReLU (×2)
     ↓
  ┌──┴──┐
Value  Advantage
  └──┬──┘
Q = V + (A − mean(A))   ← Dueling aggregation
```

---

## Configuration

Create `backend/.env`:

```env
MONGODB_URL=mongodb://localhost:27017
MONGODB_DB=health_intake
MODEL_CHECKPOINT=rl_model/checkpoints/dqn_health_agent.pt
DEBUG=false
```

---

## Extending the System

### Adding new questions
Edit `QUESTION_BANK` in `rl_model/environment/health_env.py`. Each entry:
```python
{
  "id":         "q_unique_id",
  "text":       "Question text?",
  "category":   "respiratory",
  "symptom_map": ["cough", "shortness_of_breath"],
  "age_groups": ["adult", "elderly"],
}
```

### Adding new conditions
Edit `CONDITION_SYMPTOM_MAP` in `health_env.py`:
```python
"New Condition": {"symptom_a": 0.9, "symptom_b": 0.6}
```

### Retraining after changes
```bash
python rl_model/training/train.py
```

---

## Disclaimer

This system is for **informational and educational purposes only**. It is not a substitute for professional medical advice, diagnosis, or treatment. Always consult a qualified healthcare professional.
