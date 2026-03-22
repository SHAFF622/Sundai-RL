import unittest

from meeting_ops_env import Action, MeetingOpsEnv, MeetingState, heuristic_policy


class MeetingOpsEnvTest(unittest.TestCase):
    def test_write_crm_without_consent_is_penalized(self):
        env = MeetingOpsEnv(seed=1)
        env.state = MeetingState(
            has_next_step=True,
            has_stakeholder=True,
            high_value_opportunity=True,
            consent_granted=False,
            confidence_bucket=2,
            manager_requested_update=False,
            rep_is_busy=False,
            customer_risk_flag=False,
        )
        _, reward, done, _ = env.step(Action.WRITE_CRM)
        self.assertTrue(done)
        self.assertLess(reward, -3.0)

    def test_heuristic_requests_clarification_for_missing_fields(self):
        state = MeetingState(
            has_next_step=False,
            has_stakeholder=True,
            high_value_opportunity=False,
            consent_granted=True,
            confidence_bucket=2,
            manager_requested_update=False,
            rep_is_busy=False,
            customer_risk_flag=False,
        )
        self.assertEqual(heuristic_policy(state), Action.REQUEST_CLARIFICATION)

    def test_heuristic_prefers_approval_under_low_confidence(self):
        state = MeetingState(
            has_next_step=True,
            has_stakeholder=True,
            high_value_opportunity=False,
            consent_granted=True,
            confidence_bucket=0,
            manager_requested_update=False,
            rep_is_busy=False,
            customer_risk_flag=False,
            extracted_fields=True,
        )
        self.assertEqual(heuristic_policy(state), Action.ASK_HUMAN_APPROVAL)


if __name__ == "__main__":
    unittest.main()
