# Consent-First Meeting Ops Agent RL Prototype

This repository contains a hackathon-ready prototype for a **hireEZ-aligned Customer Success Engineer solution** built around an **RL environment + agent loop** rather than a pure prompt demo.

## Why this concept fits the role

The target role is closer to **implementation, integration, debugging, and production-minded automation** than to speculative "emotion AI". The proposed solution is a:

> **Consent-First Meeting Ops Agent**

An agent that learns to turn meeting signals into approved CRM + Slack actions while optimizing for:

- CRM hygiene
- low-risk automation
- human approval compliance
- minimal rep disruption
- observable business outcomes

This mirrors how a Customer Success Engineer would think about customer deployments:

- integration adapters
- validation and error handling
- auditability
- human-in-the-loop workflows
- measurable operational outcomes

## Hackathon framing

This project addresses the Sundai theme:

- **RL environments + agents**
- **agentic harnesses**
- **self-improving tool use**
- **custom reward function for a realistic workflow**

Instead of training an agent to "detect emotions," this repo defines a small environment where the agent learns the right actions across a realistic revenue-ops workflow.

## Core idea

A meeting arrives with structured but imperfect signals:

- missing next step
- unclear stakeholder coverage
- weak confidence in extracted fields
- consent on/off
- risk of unnecessary automation

The agent must choose actions such as:

- extract structured fields
- ask for approval
- update CRM draft
- post Slack summary
- request clarification
- stay quiet in-call

The reward function encourages behavior that is:

- execution-oriented
- safe under uncertainty
- human-supervised when confidence is low
- useful for downstream systems

## Environment design

### State

Each episode simulates one meeting/workflow state with features like:

- `has_next_step`
- `has_stakeholder`
- `high_value_opportunity`
- `consent_granted`
- `confidence`
- `manager_requested_update`
- `rep_is_busy`
- `customer_risk_flag`

### Actions

The agent can choose one of these actions:

1. `wait`
2. `extract_fields`
3. `request_clarification`
4. `ask_human_approval`
5. `write_crm`
6. `post_slack_update`
7. `show_quiet_nudge`

### Reward intuition

The reward function favors:

- requesting clarification before automation when fields are incomplete
- asking for human approval before writing low-confidence updates
- writing to CRM only when consent and confidence make it appropriate
- Slack updates when they help coordination
- quiet nudges only when the rep is busy and a key item is missing

The reward function penalizes:

- writing to CRM without consent
- distracting the rep with unnecessary nudges
- posting weak or noisy updates
- skipping important workflow steps on high-value deals

## Why this is stronger than an "emotion detection" pitch

This is intentionally aligned with enterprise reality:

- **safer governance posture**
- **clearer reward definition**
- **closer to deployment work**
- **better fit for hireEZ's semi-autonomous, human-supervised agent model**

It also maps more directly to a CSE interview narrative:

- API adapters
- validation logic
- human approval gates
- logs and retries
- measurable workflow gains

## Files

- `meeting_ops_env.py` — RL environment, rule-based training harness, and evaluation
- `tests/test_meeting_ops_env.py` — lightweight correctness tests for environment transitions and reward behavior

## How to run

### Run the demo policy training loop

```bash
python3 meeting_ops_env.py
```

### Run tests

```bash
python3 -m unittest discover -s tests -p 'test_*.py'
```

## Demo talking points for presentation

### 1. Problem statement

"I built an RL environment for a Meeting Ops Agent that learns when to extract, clarify, escalate, approve, and update systems of record like CRM and Slack."

### 2. Why RL here

"This is a sequential decision problem with competing objectives: speed, accuracy, consent, and rep experience. RL is a better fit than a single prompt because the agent must learn trade-offs across multiple steps."

### 3. Why this fits hireEZ

"hireEZ's product model is semi-autonomous and workflow-native. My environment trains an agent to behave that way: human-supervised, tool-using, and integration-aware."

### 4. Why it fits a CSE role

"I biased the design toward implementation realism: approval gates, low-confidence handling, data quality checks, and execution into operational systems."

## Next steps if you extend this during the hackathon

1. Add a `SalesforceAdapter` mock with idempotency keys.
2. Add a `SlackAdapter` mock with routing rules.
3. Log every transition as JSON lines for debugging.
4. Add offline replay from real or synthetic transcripts.
5. Train with Q-learning or PPO against a larger synthetic episode generator.
6. Add a front-end dashboard showing state → action → reward → human approval.

## Suggested final demo line

> "I did not build a surveillance demo. I built a governed execution agent that learns how to improve revenue operations safely under uncertainty."
