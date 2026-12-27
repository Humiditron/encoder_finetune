"""Token-level GEC Precision, Recall, F0.5, and clean-prose FP metrics."""

__all__ = [
    "EditMetricAccumulator",
    "EditMetrics",
]

from dataclasses import dataclass

from gec_engine.data.tagger import IGNORE_INDEX


@dataclass(frozen=True, slots=True)
class EditMetrics:
    """Aggregated edit-tagging evaluation metrics (F0.5 weights precision 2x)."""

    precision: float
    recall: float
    f05: float
    true_positives: int
    false_positives: int
    false_negatives: int
    clean_sentence_fp_rate: float


class EditMetricAccumulator:
    """Streaming accumulator for token-level GEC F0.5 and clean-prose FP rate."""

    def __init__(self, *, keep_tag_id: int = 0) -> None:
        """Initialize counters with the ``$KEEP`` tag ID."""
        self._keep_id = keep_tag_id
        self._tp = 0
        self._fp = 0
        self._fn = 0
        self._clean_sentences = 0
        self._clean_sentences_with_fp = 0

    def _score_sentence(self, preds: list[int], golds: list[int]) -> None:
        """Update counters for a single predicted/gold token sequence."""
        is_clean_gold = True
        has_pred_edit = False
        for pred, gold in zip(preds, golds, strict=True):
            if gold == IGNORE_INDEX:
                continue
            gold_is_edit = gold != self._keep_id
            pred_is_edit = pred != self._keep_id
            is_clean_gold = is_clean_gold and not gold_is_edit
            has_pred_edit = has_pred_edit or pred_is_edit
            if pred_is_edit and gold_is_edit and pred == gold:
                self._tp += 1
            elif pred_is_edit:
                self._fp += 1
                if gold_is_edit:
                    self._fn += 1
            elif gold_is_edit:
                self._fn += 1

        if is_clean_gold:
            self._clean_sentences += 1
            if has_pred_edit:
                self._clean_sentences_with_fp += 1

    def update_batch(
        self,
        pred_tag_ids: list[list[int]],
        gold_tag_ids: list[list[int]],
    ) -> None:
        """Accumulate counts from a batch of predicted and gold tag ID sequences.

        Positions with ``gold == IGNORE_INDEX`` (-100) are skipped.

        Args:
            pred_tag_ids: Predicted integer tag IDs per sequence.
            gold_tag_ids: Ground-truth integer tag IDs per sequence.
        """
        for preds, golds in zip(pred_tag_ids, gold_tag_ids, strict=True):
            self._score_sentence(preds, golds)

    def compute(self) -> EditMetrics:
        """Compute final Precision, Recall, F0.5, and clean-sentence FP rate."""
        pred_total = self._tp + self._fp
        gold_total = self._tp + self._fn
        precision = self._tp / pred_total if pred_total > 0 else 0.0
        recall = self._tp / gold_total if gold_total > 0 else 0.0
        beta_sq = 0.25  # 0.5^2
        denom = (beta_sq * precision) + recall
        f05 = ((1.0 + beta_sq) * precision * recall / denom) if denom > 0.0 else 0.0
        clean_fp_rate = (
            self._clean_sentences_with_fp / self._clean_sentences
            if self._clean_sentences > 0
            else 0.0
        )
        return EditMetrics(
            precision=precision,
            recall=recall,
            f05=f05,
            true_positives=self._tp,
            false_positives=self._fp,
            false_negatives=self._fn,
            clean_sentence_fp_rate=clean_fp_rate,
        )
