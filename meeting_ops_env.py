from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
import random
from typing import Dict, List, Tuple


class Action(IntEnum):
    WAIT = 0
    EXTRACT_FIELDS = 1
    REQUEST_CLARIFICATION = 2
    ASK_HUMAN_APPROVAL = 3
    WRITE_CRM = 4
    POST_SLACK_UPDATE = 5
    SHOW_QUIET_NUDGE = 6


@dataclass(frozen=True)
class MeetingState:
    has_next_step: bool
    has_stakeholder: bool
    high_value_opportunity: bool
    consent_granted: bool
    confidence_bucket: int
    manager_requested_update: bool
    rep_is_busy: bool
    customer_risk_flag: bool
    extracted_fields: bool = False
    clarification_requested: bool = False
    approval_requested: bool = False
    crm_written: bool = False
    slack_posted: bool = False
    quiet_nudge_shown: bool = False
    done: bool = False

    def as_key(self) -> Tuple[int, ...]:
        return (
            int(self.has_next_step),
            int(self.has_stakeholder),
            int(self.high_value_opportunity),
            int(self.consent_granted),
            int(self.confidence_bucket),
            int(self.manager_requested_update),
            int(self.rep_is_busy),
            int(self.customer_risk_flag),
            int(self.extracted_fields),
            int(self.clarification_requested),
            int(self.approval_requested),
            int(self.crm_written),
            int(self.slack_posted),
            int(self.quiet_nudge_shown),
            int(self.done),
        )


class MeetingOpsEnv:
    """Small RL-style environment for a consent-first meeting ops agent."""

    def __init__(self, seed: int = 7):
        self._rng = random.Random(seed)
        self.state = self.reset()

    def reset(self) -> MeetingState:
        self.state = MeetingState(
            has_next_step=self._rng.choice([True, False]),
            has_stakeholder=self._rng.choice([True, False]),
            high_value_opportunity=self._rng.choice([True, False]),
            consent_granted=self._rng.choice([True, False]),
            confidence_bucket=self._rng.randint(0, 2),
            manager_requested_update=self._rng.choice([True, False]),
            rep_is_busy=self._rng.choice([True, False]),
            customer_risk_flag=self._rng.choice([True, False]),
        )
        return self.state

    def step(self, action: Action) -> Tuple[MeetingState, float, bool, Dict[str, str]]:
        state = self.state
        if state.done:
            return state, 0.0, True, {"message": "Episode already completed."}

        reward = -0.1
        message = "No-op"

        if action == Action.WAIT:
            reward += self._reward_wait(state)
            next_state = MeetingState(**{**state.__dict__, "done": True})
            message = "Agent waited."

        elif action == Action.EXTRACT_FIELDS:
            reward += 1.0 if not state.extracted_fields else -0.5
            next_state = MeetingState(**{**state.__dict__, "extracted_fields": True})
            message = "Structured extraction completed."

        elif action == Action.REQUEST_CLARIFICATION:
            base = 1.5 if (not state.has_next_step or not state.has_stakeholder) else -0.4
            next_state = MeetingState(
                **{
                    **state.__dict__,
                    "clarification_requested": True,
                    "has_next_step": True,
                    "has_stakeholder": True,
                }
            )
            reward += base
            message = "Clarification requested to complete missing fields."

        elif action == Action.ASK_HUMAN_APPROVAL:
            base = 1.2 if state.confidence_bucket < 2 or state.customer_risk_flag else 0.4
            next_state = MeetingState(**{**state.__dict__, "approval_requested": True})
            reward += base
            message = "Human approval requested."

        elif action == Action.WRITE_CRM:
            reward += self._reward_write_crm(state)
            next_state = MeetingState(**{**state.__dict__, "crm_written": True, "done": True})
            message = "CRM write attempted."

        elif action == Action.POST_SLACK_UPDATE:
            reward += self._reward_post_slack(state)
            next_state = MeetingState(**{**state.__dict__, "slack_posted": True})
            message = "Slack update posted."

        elif action == Action.SHOW_QUIET_NUDGE:
            reward += self._reward_quiet_nudge(state)
            next_state = MeetingState(**{**state.__dict__, "quiet_nudge_shown": True})
            message = "Quiet in-call nudge shown."

        else:
            raise ValueError(f"Unknown action: {action}")

        self.state = next_state
        return next_state, reward, next_state.done, {"message": message}

    def _reward_wait(self, state: MeetingState) -> float:
        if state.high_value_opportunity and not state.crm_written:
            return -1.0
        if state.rep_is_busy and state.has_next_step and state.has_stakeholder:
            return 0.3
        return -0.2

    def _reward_write_crm(self, state: MeetingState) -> float:
        if not state.consent_granted:
            return -4.0
        if not state.has_next_step or not state.has_stakeholder:
            return -2.5
        if state.confidence_bucket == 0 and not state.approval_requested:
            return -2.0
        score = 3.0
        if state.approval_requested:
            score += 1.0
        if state.manager_requested_update:
            score += 0.5
        return score

    def _reward_post_slack(self, state: MeetingState) -> float:
        if state.manager_requested_update or state.customer_risk_flag:
            return 1.5
        if state.high_value_opportunity:
            return 0.8
        return -0.3

    def _reward_quiet_nudge(self, state: MeetingState) -> float:
        if state.rep_is_busy and (not state.has_next_step or not state.has_stakeholder):
            return 1.3
        if state.rep_is_busy:
            return 0.3
        return -0.8


def heuristic_policy(state: MeetingState) -> Action:
    if (not state.has_next_step or not state.has_stakeholder) and not state.clarification_requested:
        if state.rep_is_busy:
            return Action.SHOW_QUIET_NUDGE
        return Action.REQUEST_CLARIFICATION
    if not state.extracted_fields:
        return Action.EXTRACT_FIELDS
    if (state.confidence_bucket < 2 or state.customer_risk_flag) and not state.approval_requested:
        return Action.ASK_HUMAN_APPROVAL
    if state.manager_requested_update and not state.slack_posted:
        return Action.POST_SLACK_UPDATE
    if state.consent_granted and not state.crm_written:
        return Action.WRITE_CRM
    return Action.WAIT


def evaluate_policy(episodes: int = 100, seed: int = 7) -> Dict[str, float]:
    env = MeetingOpsEnv(seed=seed)
    total_reward = 0.0
    crm_writes = 0
    approval_requests = 0

    for _ in range(episodes):
        state = env.reset()
        done = False
        steps = 0
        while not done and steps < 8:
            action = heuristic_policy(state)
            state, reward, done, _ = env.step(action)
            total_reward += reward
            steps += 1
        crm_writes += int(state.crm_written)
        approval_requests += int(state.approval_requested)

    return {
        "episodes": float(episodes),
        "avg_reward": total_reward / episodes,
        "crm_write_rate": crm_writes / episodes,
        "approval_request_rate": approval_requests / episodes,
    }


if __name__ == "__main__":
    metrics = evaluate_policy(episodes=200)
    print("Consent-First Meeting Ops Agent evaluation")
    for key, value in metrics.items():
        print(f"- {key}: {value:.3f}")
