import argparse
import random
from Utils.process_smiles import *
import csv
import math
from sklearn.metrics import precision_recall_curve, roc_auc_score
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from typing import Tuple, Iterator

def parameters_set():
    parser = argparse.ArgumentParser(description='using GAT process association matrix and GIN&Conv process feature')
    parser.add_argument('--gpu', type=int, default=-1,
                        help='which GPU to use. Set -1 to use CPU.')
    parser.add_argument('--hypergraph_loss_ratio', type=float, default=0.8,
                        help='the weight of hypergraph_loss_ratio')
    parser.add_argument('--epochs', type=int, default=3000,
                        help='number of training epochs')
    parser.add_argument('--top_1', type=int, default=1,
                        help='hit@top,ndcg@top')
    parser.add_argument('--top_3', type=int, default=3,
                        help='hit@top,ndcg@top')
    parser.add_argument('--top_5', type=int, default=5,
                        help='hit@top,ndcg@top')

    parser.add_argument('--train_data', type=str, default='4_type',
                        help='train_data_neg_type: '
                             'ratio_4_type,4_type,del_1th_type,del_2th_type,del_3th_type,del_4th_type,'
                             'only_1th_type,only_2th_type,only_3th_type,only_4th_type')  # 4_type

    parser.add_argument('--bio_out_dim', type=int, default=32,
                        help='bio_out_dim of the dru,mic,dis ')  # 32 worked best for warm-start splits and 8 for cold-start splits.
    parser.add_argument('--hgnn_dim_1', type=int, default=512,
                        help='hgnn_dim_1 of feature')  # 512

    parser.add_argument('--cold_class', type=str, default='dis')

    parser.add_argument('--lr', type=float, default=0.001,  # 0.005
                        help='learning rate')
    parser.add_argument('--seed', type=int, default=6,
                        help='the random seeds')
    parser.add_argument('--k_fold', type=int, default=5,
                        help='k_fold')
    parser.add_argument('--BATCH_SIZE', type=int, default=30,
                        help='BATCH_SIZE')

    args = parser.parse_args()
    return args
'''
class Metrics():
    def __init__(self, step, test_data, predict_1, batch_size, top):
        self.pair = []
        self.step = step
        self.test_data = test_data
        self.predict_1 = predict_1
        self.top = top
        self.dcgsum = 0
        self.idcgsum = 0
        self.hit = 0
        self.ndcg = 0
        self.batch_size = batch_size
        self.val_top = []

    def hits_ndcg(self):
        for i in range(self.step * self.batch_size, (self.step + 1) * self.batch_size):
            g = []
            g.extend([self.test_data[i, 3], self.predict_1[i].item()])
            self.pair.append(g)
        np.random.seed(1)
        np.random.shuffle(self.pair)
        pre_val = sorted(self.pair, key=lambda item: item[1], reverse=True)
        self.val_top = pre_val[0: self.top]

        for i in range(len(self.val_top)):
            if self.val_top[i][0] == 1:
                self.hit = self.hit + 1
                self.dcgsum = (2 ** self.val_top[i][0] - 1) / np.log2(i + 2)
                break
        ideal_list = sorted(self.val_top, key=lambda item: item[0], reverse=True)
        for i in range(len(ideal_list)):
            if ideal_list[i][0] == 1:
                self.idcgsum = (2 ** ideal_list[i][0] - 1) / np.log2(i + 2)
                break
        if self.idcgsum == 0:
            self.ndcg = 0
        else:
            self.ndcg = self.dcgsum / self.idcgsum
        return self.hit, self.ndcg
'''

def degree_stratified_kfold(triplets_df: pd.DataFrame, n_splits: int = 5, random_state: int = 42) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
    """Split triplets into folds stratified by their lowest entity degree.

    Count how many triplets contain each drug, gene, and ADR. Use the smallest
    of the three degrees to assign each triplet to a group.

    - Cold start (minimum degree 1).
    - Low degree (minimum degree 2 or 3).
    - Higher degree (minimum degree greater than 3).

    The stratified split balances these groups across the folds.

    Args:
        triplets_df: DataFrame with Drug_ID, Gene_ID, and ADR_ID columns.
        n_splits: Number of folds. Defaults to 5.
        random_state: Seed for reproducible splits.

    Returns:
        Iterator of (training_indices, validation_indices) pairs.

    Example:
        >>> for train_idx, val_idx in degree_stratified_kfold(triplets_df, n_splits=5):
        ...     train_df = triplets_df.iloc[train_idx]
        ...     val_df = triplets_df.iloc[val_idx]
    """
    
    print("=" * 80)
    print("Degree-stratified K-fold splitting")
    print("=" * 80)
    
    # 1. Count degrees for the three entity types.
    print("\n1. Computing entity degrees...")
    drug_counts = triplets_df['Drug_ID'].value_counts()
    gene_counts = triplets_df['Gene_ID'].value_counts()
    adr_counts = triplets_df['ADR_ID'].value_counts()
    
    print(f"   Drug: {len(drug_counts)} unique entities")
    print(f"   Gene: {len(gene_counts)} unique entities")
    print(f"   ADR: {len(adr_counts)} unique entities")
    
    # 2. Assign a difficulty level using the minimum degree in each triplet.
    print("\n2. Assigning triplets to difficulty groups...")
    stratify_labels = []
    sample_details = []
    
    for idx, row in triplets_df.iterrows():
        d_deg = drug_counts.get(row['Drug_ID'], 0)
        g_deg = gene_counts.get(row['Gene_ID'], 0)
        a_deg = adr_counts.get(row['ADR_ID'], 0)
        
        # Use the smallest of the three entity degrees.
        min_deg = min(d_deg, g_deg, a_deg)
        
        # Assign difficulty labels.
        if min_deg == 1:
            label = 0  # Cold-start triplets contain a degree-one drug, gene, or ADR.
        elif min_deg <= 3:
            label = 1  # Low-degree triplets.
        else:
            label = 2  # Higher-degree triplets.
        
        stratify_labels.append(label)
        sample_details.append({
            'drug_deg': d_deg,
            'gene_deg': g_deg,
            'adr_deg': a_deg,
            'min_deg': min_deg,
            'label': label
        })
    
    stratify_labels = np.array(stratify_labels)
    
    # Summarize the difficulty distribution.
    unique, counts = np.unique(stratify_labels, return_counts=True)
    print("\n   Difficulty group distribution:")
    label_names = {0: "Cold start", 1: "Low degree", 2: "High degree"}
    for label, count in zip(unique, counts):
        percentage = count / len(stratify_labels) * 100
        print(f"     {label_names[label]}: {count} ({percentage:.1f}%)")
    
    # 3. Create the stratified folds.
    print(f"\n3. Creating the stratified folds (n_splits={n_splits})...")
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    
    fold_num = 0
    for train_idx, val_idx in skf.split(triplets_df, y=stratify_labels):
        fold_num += 1
        
        # Summarize the difficulty distribution in each fold.
        train_labels = stratify_labels[train_idx]
        val_labels = stratify_labels[val_idx]
        
        train_unique, train_counts = np.unique(train_labels, return_counts=True)
        val_unique, val_counts = np.unique(val_labels, return_counts=True)
        
        print(f"\n   Fold {fold_num}:")
        print(f"     Training set: {len(train_idx)} samples")
        for label, count in zip(train_unique, train_counts):
            percentage = count / len(train_idx) * 100
            print(f"       {label_names[label]}: {count} ({percentage:.1f}%)")
        
        print(f"     Validation set: {len(val_idx)} samples")
        for label, count in zip(val_unique, val_counts):
            percentage = count / len(val_idx) * 100
            print(f"       {label_names[label]}: {count} ({percentage:.1f}%)")
        
        yield train_idx, val_idx
    
    print("\n" + "=" * 80)
    print("K-fold splitting complete")
    print("=" * 80)

class Metrics():
    def __init__(self, step, test_data, predict_1, batch_size, top):
        self.pair = []
        self.step = step
        self.test_data = test_data
        self.predict_1 = predict_1
        self.top = top
        self.dcgsum = 0
        self.idcgsum = 0
        self.hit = 0
        self.ndcg = 0
        self.batch_size = batch_size
        self.val_top = []

    def hits_ndcg(self):
        for i in range(self.step * self.batch_size, (self.step + 1) * self.batch_size):
            g = []
            g.extend([self.test_data[i, 3], self.predict_1[i].item()])
            self.pair.append(g)

        pre_val = sorted(self.pair, key=lambda item: item[1], reverse=True)
        self.val_top = pre_val[0: self.top]

        for i in range(len(self.val_top)):
            if self.val_top[i][0] == 1:
                self.hit = self.hit + 1
                self.dcgsum = (2 ** self.val_top[i][0] - 1) / np.log2(i + 2)
                break
        ideal_list = sorted(self.val_top, key=lambda item: item[0], reverse=True)
        for i in range(len(ideal_list)):
            if ideal_list[i][0] == 1:
                self.idcgsum = (2 ** ideal_list[i][0] - 1) / np.log2(i + 2)
                break
        if self.idcgsum == 0:
            self.ndcg = 0
        else:
            self.ndcg = self.dcgsum / self.idcgsum
        return self.hit, self.ndcg

    def calculate_mrr(self):
        sorted_pairs = sorted(self.pair, key=lambda item: item[1], reverse=True)
        for rank, item in enumerate(sorted_pairs, start=1):
            if item[0] == 1:
                return 1.0 / rank
        return 0  # Use zero MRR for queries with no relevant items.

def hit_ndcg_value(pred_val, val_data, top):
    loader_val = torch.utils.data.DataLoader(dataset=pred_val, batch_size=4, shuffle=False)
    hits = 0
    ndcg_val = 0
    mrr_val = 0  # Initialize the reciprocal-rank accumulator.

    for step, batch_val in enumerate(loader_val):
        metrix = Metrics(step, val_data, pred_val, batch_size=4, top=top)
        hit, ndcg = metrix.hits_ndcg()
        mrr = metrix.calculate_mrr()  # Compute MRR.
        hits += hit
        ndcg_val += ndcg
        mrr_val += mrr

    # Average Hits, NDCG, and reciprocal rank.
    hits = hits / int(len(val_data) / 4)
    ndcg = ndcg_val / int(len(val_data) / 4)
    mrr = mrr_val / int(len(val_data) / 4)  # Average the reciprocal ranks.

    return hits, ndcg, mrr



def metrics_graph(yt, yp):
    precision, recall, _ = precision_recall_curve(yt, yp)
    aupr = -np.trapz(precision, recall)
    auc = roc_auc_score(yt, yp)
    # ---f1,acc,recall, specificity, precision
    real_score = np.mat(yt)
    predict_score = np.mat(yp)
    sorted_predict_score = np.array(sorted(list(set(np.array(predict_score).flatten()))))
    sorted_predict_score_num = len(sorted_predict_score)
    thresholds = sorted_predict_score[np.int32(sorted_predict_score_num * np.arange(1, 1000) / 1000)]
    thresholds = np.mat(thresholds)
    thresholds_num = thresholds.shape[1]
    predict_score_matrix = np.tile(predict_score, (thresholds_num, 1))
    negative_index = np.where(predict_score_matrix < thresholds.T)
    positive_index = np.where(predict_score_matrix >= thresholds.T)
    predict_score_matrix[negative_index] = 0
    predict_score_matrix[positive_index] = 1
    TP = predict_score_matrix.dot(real_score.T)
    FP = predict_score_matrix.sum(axis=1) - TP
    FN = real_score.sum() - TP
    TN = len(real_score.T) - TP - FP - FN
    tpr = TP / (TP + FN)
    recall_list = tpr
    precision_list = TP / (TP + FP)
    f1_score_list = 2 * TP / (len(real_score.T) + TP - TN)
    accuracy_list = (TP + TN) / len(real_score.T)
    specificity_list = TN / (TN + FP)
    max_index = np.argmax(f1_score_list)
    f1_score = f1_score_list[max_index]
    accuracy = accuracy_list[max_index]
    specificity = specificity_list[max_index]
    recall = recall_list[max_index]
    precision = precision_list[max_index]
    return auc, aupr, f1_score[0, 0], accuracy[0, 0]  # , recall[0, 0], specificity[0, 0], precision[0, 0]

def calculate_hits_ranking_based(ranks, k_list=[1, 3, 5]):
    """Compute Hit@K from the same target ranks used for MRR.

    Args:
        ranks: Target rank for each positive example, as an array or list.
        k_list: Cutoffs to evaluate.

    Returns:
        Dictionary of Hit@K values.
    """
    if len(ranks) == 0:
        return {f'hit@{k}': 0.0 for k in k_list}

    ranks = np.array(ranks)
    hits = {}

    for k in k_list:
        # Count positive samples with ranks at or below k.
        hits_at_k = np.sum(ranks <= k) / len(ranks)
        hits[f'hit@{k}'] = hits_at_k

    return hits

def calculate_hits_binary_classification(y_true, y_pred, k_list=[1, 3, 5]):
    """Compute binary Hit@K from predicted scores and true labels.

    Args:
        y_true: True labels as an array or list.
        y_pred: Predicted scores as an array or list.
        k_list: Cutoffs to evaluate.

    Returns:
        Dictionary of Hit@K values.
    """
    # Pair scores with labels and sort by descending score.
    pred_true_pairs = list(zip(y_pred, y_true))
    pred_true_pairs.sort(key=lambda x: x[0], reverse=True)

    # Count positive samples.
    total_positives = np.sum(y_true)

    if total_positives == 0:
        # Return zero when the fold contains no positives.
        return {f'hit@{k}': 0.0 for k in k_list}

    hits = {}
    for k in k_list:
        # Select the top-k predictions.
        top_k_labels = [pair[1] for pair in pred_true_pairs[:k]]
        # Check for a positive in the top-k predictions.
        hits_at_k = 1.0 if sum(top_k_labels) > 0 else 0.0
        hits[f'hit@{k}'] = hits_at_k

    return hits

def metrics_graph_with_hits(yt, yp, k_list=[1, 3, 5]):
    """Compute graph metrics and Hit@K scores.

    Args:
        yt: True labels.
        yp: Predicted scores.
        k_list: Hit@K cutoffs.

    Returns:
        (auc, aupr, f1_score, accuracy, hits_dict).
    """
    # Compute the base evaluation metrics.
    auc, aupr, f1_score, accuracy = metrics_graph(yt, yp)

    # Compute Hit@K.
    hits = calculate_hits_binary_classification(yt, yp, k_list)

    return auc, aupr, f1_score, accuracy, hits

def write_type_1234(file_name, fold_th, auc_1_max, aupr_1_max, f1_score_1_max, accuracy_1_max, epoch_max_1=None,
                    auc_2_max=None, aupr_2_max=None, f1_score_2_max=None, accuracy_2_max=None, epoch_max_2=None,
                    auc_3_max=None, aupr_3_max=None, f1_score_3_max=None, accuracy_3_max=None, epoch_max_3=None,
                    auc_4_max=None, aupr_4_max=None, f1_score_4_max=None, accuracy_4_max=None, epoch_max_4=None):
    with open(file_name, 'a') as f:
        f.write(str(fold_th) + '\t' + str(auc_1_max) + '\t' + str(aupr_1_max) + '\t' + str(f1_score_1_max) + '\t' + str(accuracy_1_max) + '\t' + str(epoch_max_1) + '\t'
                + str(auc_2_max) + '\t' + str(aupr_2_max) + '\t' + str(f1_score_2_max) + '\t' + str(accuracy_2_max) + '\t' + str(epoch_max_2) + '\t'
                + str(auc_3_max) + '\t' + str(aupr_3_max) + '\t' + str(f1_score_3_max) + '\t' + str(accuracy_3_max) + '\t' + str(epoch_max_3) + '\t'
                + str(auc_4_max) + '\t' + str(aupr_4_max) + '\t' + str(f1_score_4_max) + '\t' + str(accuracy_4_max) + '\t' + str(epoch_max_4) + '\n')


def set_seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
