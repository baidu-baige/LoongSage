"""Unit tests for the BrowseComp-Plus (bcp) reward."""

import json
import unittest

from omegaconf import OmegaConf

from coda.reward import create_reward_fn
from coda.reward.functions.bcp import _outcome_reward


def _finish(answer):
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [{
            "id": "call_finish",
            "type": "function",
            "function": {"name": "finish", "arguments": json.dumps({"answer": answer})},
        }],
    }


class TestBcpOutcomeReward(unittest.TestCase):
    def test_exact_match(self):
        self.assertEqual(_outcome_reward("Georgia Hirst", "Georgia Hirst"), 1.0)

    def test_match_after_normalisation(self):
        self.assertEqual(_outcome_reward("  georgia hirst. ", "Georgia Hirst"), 1.0)
        self.assertEqual(_outcome_reward("The Dial", "Dial"), 1.0)
        self.assertEqual(_outcome_reward("1,944", "1944"), 1.0)

    def test_empty_prediction_is_zero(self):
        self.assertEqual(_outcome_reward(None, "Boston"), 0.0)
        self.assertEqual(_outcome_reward("", "Boston"), 0.0)
        self.assertEqual(_outcome_reward("  ", "Boston"), 0.0)

    def test_numeric_prediction(self):
        self.assertEqual(_outcome_reward(0, "0"), 1.0)
        self.assertEqual(_outcome_reward(1944, "1944"), 1.0)

    def test_answer_fragment_is_not_credited(self):
        self.assertEqual(_outcome_reward("Hirst", "Georgia Hirst"), 0.0)
        self.assertEqual(_outcome_reward("University", "Queen Arwa University"), 0.0)

    def test_numeric_superset_is_not_credited(self):
        self.assertEqual(_outcome_reward("2004", "200"), 0.0)
        self.assertEqual(_outcome_reward("21", "2"), 0.0)

    def test_list_of_guesses_is_not_credited(self):
        self.assertEqual(_outcome_reward("Boston, Chicago, New York, Paris", "Boston"), 0.0)

    def test_short_guess_inside_answer_is_not_credited(self):
        self.assertEqual(_outcome_reward("1", "1942"), 0.0)
        self.assertEqual(_outcome_reward("no", "Nobel Prize"), 0.0)


class TestBcpReward(unittest.TestCase):
    def setUp(self):
        self.reward_fn = create_reward_fn(OmegaConf.create({"name": "bcp", "group_rm": False}))

    def test_fragment_answer_gets_process_reward_only(self):
        messages = [{"role": "user", "content": "q"}, _finish("Hirst")]
        reward = self.reward_fn(messages, {"ground_truth": "Georgia Hirst"}, {})
        self.assertAlmostEqual(reward.final_reward, 0.2)
        self.assertFalse(reward.is_correct)

    def test_correct_answer(self):
        messages = [{"role": "user", "content": "q"}, _finish("Georgia Hirst")]
        reward = self.reward_fn(messages, {"ground_truth": "Georgia Hirst"}, {})
        self.assertAlmostEqual(reward.final_reward, 1.2)
        self.assertTrue(reward.is_correct)

    def test_non_dict_tool_arguments_and_none_query_list(self):
        messages = [
            {"role": "user", "content": "q"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "search", "arguments": "null"}},
                    {"id": "c2", "type": "function", "function": {"name": "search", "arguments": "[1, 2]"}},
                    {"id": "c3", "type": "function", "function": {"name": "search", "arguments": json.dumps({"query_list": None})}},
                    {"id": "c4", "type": "function", "function": {"name": "finish", "arguments": json.dumps(["not", "dict"])}},
                ],
            },
        ]
        reward = self.reward_fn(messages, {"ground_truth": "Boston"}, {})
        self.assertAlmostEqual(reward.final_reward, 0.2)
        self.assertFalse(reward.is_correct)

    def test_unhashable_query_list_items(self):
        def _search(query_list):
            return {
                "role": "assistant",
                "content": "",
                "tool_calls": [{
                    "id": "call_search",
                    "type": "function",
                    "function": {"name": "search", "arguments": json.dumps({"query_list": query_list})},
                }],
            }

        unique_msgs = [{"role": "user", "content": "q"}, _search([{"q": "a"}, {"q": "b"}]), _finish("Boston")]
        self.assertAlmostEqual(self.reward_fn(unique_msgs, {"ground_truth": "Boston"}, {}).final_reward, 1.4)

        dup_msgs = [{"role": "user", "content": "q"}, _search([{"q": "a"}, {"q": "a"}]), _finish("Boston")]
        self.assertAlmostEqual(self.reward_fn(dup_msgs, {"ground_truth": "Boston"}, {}).final_reward, 1.2)

    def test_non_dict_label_and_zero_ground_truth(self):
        messages = [{"role": "user", "content": "q"}, _finish("0")]
        self.assertAlmostEqual(self.reward_fn(messages, None, {}).final_reward, 0.2)
        self.assertAlmostEqual(self.reward_fn(messages, 123, {}).final_reward, 0.2)

        zero_gt = self.reward_fn(messages, {"ground_truth": 0}, {})
        self.assertAlmostEqual(zero_gt.final_reward, 1.2)
        self.assertTrue(zero_gt.is_correct)

        zero_val = self.reward_fn(messages, {"ground_truth": None, "value": 0}, {})
        self.assertAlmostEqual(zero_val.final_reward, 1.2)
        self.assertTrue(zero_val.is_correct)


if __name__ == "__main__":
    unittest.main()
