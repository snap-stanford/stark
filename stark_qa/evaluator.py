from typing import List, Dict, Any
import torch
from torchmetrics.functional import (
    retrieval_hit_rate, retrieval_reciprocal_rank, retrieval_recall, 
    retrieval_precision, retrieval_average_precision, retrieval_normalized_dcg, 
    retrieval_r_precision
)

class Evaluator:
    
    def __init__(self, candidate_ids: List[int], device: str = 'cpu'):
        """
        Initializes the evaluator with the given candidate IDs.
        
        Args:
            candidate_ids (List[int]): List of candidate IDs.
        """
        self.candidate_ids = candidate_ids
        self.device = device
        # IDs can be sparse. Keep one row per candidate, restoring input
        # order (including duplicates) only if necessary for ranking ties.
        candidates = torch.as_tensor(candidate_ids, dtype=torch.long)
        if torch.all(candidates[1:] > candidates[:-1]):
            self._ids = candidates
            self._restore = None
        else:
            self._ids, self._restore = torch.unique(candidates, sorted=True, return_inverse=True)

    def _rows(self, ids):
        """Find compact rows, ignoring nodes outside the candidate set."""
        rows = torch.searchsorted(self._ids, ids.contiguous())
        rows.clamp_(max=len(self._ids) - 1)
        valid = self._ids[rows] == ids
        return rows[valid], valid

    def _prepare(self, pred_ids, pred, answer_ids):
        """Align scores and relevance labels without allocating up to max ID."""
        pred_ids = torch.as_tensor(pred_ids, dtype=torch.long)
        if torch.equal(pred_ids, self._ids):
            # VSS already returns the full score matrix in candidate order.
            scores = pred
        else:
            rows, valid = self._rows(pred_ids)
            scores = (pred.min() - 1).expand(len(self._ids), pred.shape[1]).clone()
            scores[rows] = pred[valid]

        labels = torch.zeros(scores.shape, dtype=torch.bool)
        for i, answers in enumerate(answer_ids):
            rows, _ = self._rows(answers.view(-1))
            labels[rows, i] = True
        if self._restore is not None:
            scores, labels = scores[self._restore], labels[self._restore]
        return scores.t(), labels.t()

    def __call__(self, 
                 pred_dict: Dict[int, float], 
                 answer_ids: torch.LongTensor, 
                 metrics: List[str] = ['mrr', 'hit@3', 'recall@20']) -> Dict[str, float]:
        """
        Evaluates the predictions using the specified metrics.
        
        Args:
            pred_dict (Dict[int, float]): Dictionary of predicted scores.
            answer_ids (torch.LongTensor): Ground truth answer IDs.
            metrics (List[str]): List of metrics to be evaluated, including 'mrr', 'hit@k', 'recall@k', 
                                 'precision@k', 'map@k', 'ndcg@k'.
                             
        Returns:
            Dict[str, float]: Dictionary of evaluation metrics.
        """
        return self.evaluate(pred_dict, answer_ids, metrics)
    
    def evaluate(self, 
                 pred_dict: Dict[int, float], 
                 answer_ids: torch.LongTensor, 
                 metrics: List[str] = ['mrr', 'hit@3', 'recall@20']) -> Dict[str, float]:
        """
        Evaluates the predictions using the specified metrics.
        
        Args:
            pred_dict (Dict[int, float]): Dictionary of predicted scores.
            answer_ids (torch.LongTensor): Ground truth answer IDs.
            metrics (List[str]): A list of metrics to be evaluated, including 'mrr', 'hit@k', 'recall@k', 
                                 'precision@k', 'map@k', 'ndcg@k'.
                             
        Returns:
            Dict[str, float]: Dictionary of evaluation metrics.
        """
        # Convert prediction dictionary to tensor
        pred_ids = torch.LongTensor(list(pred_dict.keys())).view(-1)
        pred = torch.FloatTensor(list(pred_dict.values())).view(-1)
        scores, labels = self._prepare(pred_ids, pred.view(-1, 1), [answer_ids])
        all_pred, bool_gd = scores[0], labels[0]

        # Compute evaluation metrics
        eval_metrics = {}
        for metric in metrics:
            k = int(metric.split('@')[-1]) if '@' in metric else None
            if metric == 'mrr':
                result = retrieval_reciprocal_rank(all_pred, bool_gd)
            elif metric == 'rprecision':
                result = retrieval_r_precision(all_pred, bool_gd)
            elif 'hit' in metric:
                result = retrieval_hit_rate(all_pred, bool_gd, top_k=k)
            elif 'recall' in metric:
                result = retrieval_recall(all_pred, bool_gd, top_k=k)
            elif 'precision' in metric:
                result = retrieval_precision(all_pred, bool_gd, top_k=k)
            elif 'map' in metric:
                result = retrieval_average_precision(all_pred, bool_gd, top_k=k)
            elif 'ndcg' in metric:
                result = retrieval_normalized_dcg(all_pred, bool_gd, top_k=k)
            eval_metrics[metric] = float(result)

        return eval_metrics
    
    def evaluate_batch(self, 
                       pred_ids,
                       pred,
                       answer_ids: List[Any], 
                       metrics: List[str] = ['mrr', 'hit@3', 'recall@20']) -> Dict[str, float]:

        all_pred, bool_gd = self._prepare(pred_ids, pred, answer_ids)
        all_pred = all_pred.to(self.device)
        bool_gd = bool_gd.to(self.device)

        results = []
        for i in range(len(answer_ids)):
            eval_metrics = {}
            for metric in metrics:
                k = int(metric.split('@')[-1]) if '@' in metric else None
                if metric == 'mrr':
                    result = retrieval_reciprocal_rank(all_pred[i], bool_gd[i])
                elif metric == 'rprecision':
                    result = retrieval_r_precision(all_pred[i], bool_gd[i])
                elif 'hit' in metric:
                    result = retrieval_hit_rate(all_pred[i], bool_gd[i], top_k=k)
                elif 'recall' in metric:
                    result = retrieval_recall(all_pred[i], bool_gd[i], top_k=k)
                elif 'precision' in metric:
                    result = retrieval_precision(all_pred[i], bool_gd[i], top_k=k)
                elif 'map' in metric:
                    result = retrieval_average_precision(all_pred[i], bool_gd[i], top_k=k)
                elif 'ndcg' in metric:
                    result = retrieval_normalized_dcg(all_pred[i], bool_gd[i], top_k=k)
                eval_metrics[metric] = float(result)
            results.append(eval_metrics)
        return results
