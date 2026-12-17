"""BrowseComp-Plus (https://texttron.github.io/BrowseComp-Plus/) reward function.

Three-tool setup (search / open_page / finish):
- Outcome reward (0 or 1.0): answer from the finish tool call compared against
  ground-truth using normalised string matching.
- Process reward (up to 0.5): behavioural signals from structured tool_calls:
    +0.2  finish tool was called           (agent reached a conclusion)
    +0.2  no repeated search queries       (anti death-loop)
    +0.1  open_page was called at least once  (encourage deep verification)
"""

import json
import logging
import re
import string

from omegaconf import DictConfig

from coda.reward import register_reward
from coda.reward.base import RewardFunction
from coda.reward.reward import Reward

logger = logging.getLogger(__name__)


def _normalize(text: str) -> str:
    """Lowercase, strip, remove articles / punctuation, collapse whitespace."""
    text = text.lower().strip()
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _outcome_reward(predicted: str | int | float | None, ground_truth: str) -> float:
    """Binary outcome reward: 1.0 if predicted matches ground_truth after normalisation, else 0.0.

    Substring containment is deliberately not accepted: a fragment of the answer (a surname for
    a full name, ``"200"`` for ``"2004"``), a numeric superset (``"2004"`` for ``"200"``) or a
    list of guesses that contains it would otherwise receive full credit.
    """
    # predicted comes from the finish tool's JSON and may be a number; 0 is a valid answer
    if predicted is None or not str(predicted).strip():
        return 0.0
    if str(predicted).strip().lower() == str(ground_truth).strip().lower():
        return 1.0
    norm_pred = _normalize(str(predicted))
    norm_exp = _normalize(str(ground_truth))
    return 1.0 if norm_exp and norm_pred == norm_exp else 0.0


@register_reward("bcp")
class BrowseCompPlusReward(RewardFunction):
    """BrowseComp-Plus reward function.

    Computes a combined process + outcome reward for agentic search tasks
    directly from the structured messages list — no regex, no solution_str.
    """

    def __init__(self, config: DictConfig):
        super().__init__(config)

    def __call__(self, messages: list[dict], label, context: dict | None = None, **kwargs) -> Reward:
        queries: list[str] = []
        n_search = n_open_page = n_finish = 0
        predicted_answer: str | None = None

        for msg in messages:
            if msg.get("role") != "assistant":
                continue
            for tc in msg.get("tool_calls") or []:
                fn = tc.get("function", {})
                name = fn.get("name", "")
                try:
                    args = json.loads(fn.get("arguments", "{}"))
                except (json.JSONDecodeError, TypeError):
                    args = {}
                if not isinstance(args, dict):
                    args = {}
                if name == "search":
                    n_search += 1
                    query_list = args.get("query_list")
                    if isinstance(query_list, (list, tuple)):
                        queries.extend(query_list)
                elif name == "open_page":
                    n_open_page += 1
                elif name == "finish":
                    n_finish += 1
                    predicted_answer = args.get("answer")

        # Process reward
        process = 0.0
        if n_finish > 0:
            process += 0.2
        if queries:
            try:
                unique_queries = len(set(queries))
            except TypeError:
                unique_queries = len(
                    {q if isinstance(q, str) else json.dumps(q, sort_keys=True, default=str) for q in queries}
                )
            if len(queries) == unique_queries:
                process += 0.2
        if n_open_page > 0:
            process += 0.1

        # Outcome reward
        if isinstance(label, str):
            ground_truth = label
        elif isinstance(label, dict):
            ground_truth = label.get("ground_truth")
            if ground_truth is None:
                ground_truth = label.get("value")
            if ground_truth is None:
                ground_truth = ""
        else:
            ground_truth = ""
        outcome = _outcome_reward(predicted_answer, ground_truth)

        score = process + outcome
        logger.info("ground_truth=%s predicted=%s acc=%s score=%s",
                    ground_truth, predicted_answer, outcome, score)
        return Reward(final_reward=score, is_correct=outcome > 0)
