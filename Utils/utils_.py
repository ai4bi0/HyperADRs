"""Model utilities, data preparation, training, and result export for HyperADRs."""

import gc
import math
import os
import random
from argparse import Namespace
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_squared_error, precision_recall_curve, r2_score, roc_auc_score
from sklearn.metrics.pairwise import cosine_similarity, euclidean_distances, manhattan_distances
from sklearn.preprocessing import normalize, StandardScaler

from Utils.negative_sampling_improved import generate_fold_negatives
from Utils.Tools2 import calculate_hits_ranking_based, degree_stratified_kfold, metrics_graph_with_hits

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
SCRIPT_DIR = Path(__file__).resolve().parents[1]


def uniform(size, tensor):
    if tensor is not None:
        bound = 1.0 / math.sqrt(size)
        tensor.data.uniform_(-bound, bound)


def kaiming_uniform(tensor, fan, a):
    if tensor is not None:
        bound = math.sqrt(6 / ((1 + a ** 2) * fan))
        tensor.data.uniform_(-bound, bound)


def glorot(tensor):
    if tensor is not None:
        stdv = math.sqrt(6.0 / (tensor.size(-2) + tensor.size(-1)))
        tensor.data.uniform_(-stdv, stdv)


def glorot_orthogonal(tensor, scale):
    if tensor is not None:
        torch.nn.init.orthogonal_(tensor.data)
        scale /= ((tensor.size(-2) + tensor.size(-1)) * tensor.var())
        tensor.data *= scale.sqrt()


def zeros(tensor):
    if tensor is not None:
        tensor.data.fill_(0)


def ones(tensor):
    if tensor is not None:
        tensor.data.fill_(1)


def normal(tensor, mean, std):
    if tensor is not None:
        tensor.data.normal_(mean, std)


def reset(nn):
    def _reset(item):
        if hasattr(item, 'reset_parameters'):
            item.reset_parameters()

    if nn is not None:
        if hasattr(nn, 'children') and len(list(nn.children())) > 0:
            for item in nn.children():
                _reset(item)
        else:
            _reset(nn)

def metrics_graph(yt, yp):
    precision, recall, _, = precision_recall_curve(yt, yp)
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



def set_seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class DataManager:
    """Load and index experiment data."""
    def __init__(self, config: Namespace):
        self.config = config
        self.drug_to_idx = {}
        self.gene_to_idx = {}
        self.cui_to_idx = {}
        self.gene_offset = 0
        self.adr_offset = 0

    def load_all_data(self) -> Dict[str, pd.DataFrame]:
        """Load entity features, supervised triplets, and the shared relation table."""
        data_files = {
            'drug': 'PharmGKB_drug_embeddings.csv',
            'gene': 'PharmGKB_gene_embeddings.csv',
            'triplets': 'PharmGKB.csv',
            'adr': 'PharmGKB_ADR_embeddings.csv',
        }
        data = {
            key: pd.read_csv(os.path.join(self.config.data_dir, filename))
            for key, filename in data_files.items()
        }
        data['kg'] = pd.read_csv(
            self.config.kg_path,
            usecols=['relation_type', 'source_id', 'target_id', 'gene_id'],
            dtype=str,
            keep_default_na=False,
        )
        return data

    def create_index_mappings(self, data: Dict[str, pd.DataFrame]):
        """Assign a contiguous index to each entity of each type."""
        self.drug_to_idx = {d: idx for idx, d in enumerate(data['drug']['DrugBank ID'].unique())}
        self.gene_to_idx = {g: idx for idx, g in enumerate(data['gene']['Gene'].unique())}
        self.cui_to_idx = {c: idx for idx, c in enumerate(data['adr']['CUI'].unique())}

        self.gene_offset = len(self.drug_to_idx)
        self.adr_offset = self.gene_offset + len(self.gene_to_idx)

    def process_entity_features(self, df: pd.DataFrame, id_col: str, idx_mapping: Dict) -> torch.Tensor:
        """Prepare a feature tensor in entity index order."""
        processed = df.set_index(id_col).reset_index().drop_duplicates(subset=id_col, keep='first').set_index(id_col)
        feature_cols = [c for c in processed.columns if c != id_col]
        return build_feature_matrix(processed, idx_mapping, feature_cols)

    def offset_binary_edges(self, edges_array: np.ndarray, entity_type1_offset: int, entity_type2_offset: int) -> Optional[np.ndarray]:
        """Offset the endpoint indices of each binary edge."""
        if edges_array is None or edges_array.shape[1] == 0:
            return None
        offsetted_edges = edges_array.copy()
        offsetted_edges[0, :] += entity_type1_offset
        offsetted_edges[1, :] += entity_type2_offset
        return offsetted_edges

    def prepare_gene_hyperedges(self, memberships: pd.DataFrame) -> List[List[int]]:
        """Group pathway members into lists of mapped gene indices."""
        hyperedges = []
        for _, members in memberships.groupby('source_id', sort=False):
            genes = [self.gene_to_idx[gene] for gene in members['target_id'] if gene in self.gene_to_idx]
            if len(genes) >= 2:
                hyperedges.append(genes)
        return hyperedges

    def offset_gene_hyperedges(self, hyperedges: List[List[int]]) -> List[List[int]]:
        """Offset the gene indices in each hyperedge."""
        if not hyperedges:
            return []
        
        offset_hyperedges = []
        for hyperedge in hyperedges:
            offset_hyperedge = [gene_id + self.gene_offset for gene_id in hyperedge]
            offset_hyperedges.append(offset_hyperedge)
        
        return offset_hyperedges

def calculate_adr_disease_similarity(adr_features, disease_features, similarity_metric='cosine'):
    """Compute similarities between ADR and disease feature vectors.

    Args:
        adr_features: ADR feature matrix of shape (n_adrs, n_features).
        disease_features: Disease feature matrix of shape (n_diseases, n_features).
        similarity_metric: Pairwise similarity metric.

    Returns:
        Similarity matrix of shape (n_adrs, n_diseases).
    """
    print(f"Computing ADR-disease similarity using {similarity_metric}...")
    
    if similarity_metric == 'cosine':
        similarities = cosine_similarity(adr_features, disease_features)
    elif similarity_metric == 'euclidean':
        distances = euclidean_distances(adr_features, disease_features)
        similarities = 1 / (1 + distances)
    elif similarity_metric == 'manhattan':
        distances = manhattan_distances(adr_features, disease_features)
        similarities = 1 / (1 + distances)
    else:
        raise ValueError(f"Unsupported similarity metric: {similarity_metric}")
    
    print(f"Similarity matrix shape: {similarities.shape}")
    print(f"Similarity range: [{similarities.min():.4f}, {similarities.max():.4f}]")
    
    return similarities

def get_diseases_above_threshold_for_adrs(similarities, adr_to_idx, disease_to_idx, threshold=0.5):
    """Find diseases with similarity scores above the threshold for each ADR.

    Args:
        similarities: Similarity matrix of shape (n_adrs, n_diseases).
        adr_to_idx: Mapping from ADR IDs to row indices.
        disease_to_idx: Mapping from disease IDs to column indices.
        threshold: Select only scores strictly greater than this value.

    Returns:
        Mapping from each ADR ID to a list of (disease_id, similarity_score) pairs.
    """
    print(f"Selecting diseases with similarity > {threshold} for each ADR...")
    
    adr_ids = list(adr_to_idx.keys())
    disease_ids = list(disease_to_idx.keys())
    
    adr_threshold_diseases = {}
    total_selected = 0
    
    for i, adr_id in enumerate(adr_ids):
        # Get similarity scores between this ADR and all diseases.
        adr_similarities = similarities[i]
        
        # Select diseases above the threshold.
        above_threshold_indices = np.where(adr_similarities > threshold)[0]
        
        # Collect disease IDs and their scores.
        threshold_diseases = []
        for idx in above_threshold_indices:
            disease_id = disease_ids[idx]
            similarity_score = adr_similarities[idx]
            threshold_diseases.append((disease_id, similarity_score))
        
        # Sort matches in descending order of similarity.
        threshold_diseases.sort(key=lambda x: x[1], reverse=True)
        adr_threshold_diseases[adr_id] = threshold_diseases
        total_selected += len(threshold_diseases)
    
    print(f"Across {len(adr_ids)} ADRs, {total_selected} disease matches exceeded the threshold.")
    avg_per_adr = total_selected / len(adr_ids) if len(adr_ids) > 0 else 0
    print(f"Mean disease matches per ADR: {avg_per_adr:.2f}")
    
    return adr_threshold_diseases

def build_adr_disease_connections(adr_threshold_diseases, drug_disease_df, gene_disease_df, 
                                drug_to_idx, gene_to_idx, cui_to_idx):
    """Build ADR-drug and ADR-protein edges from ADR-disease similarities.

    Args:
        adr_threshold_diseases: ADR IDs mapped to lists of (disease_id, similarity_score) pairs.
        drug_disease_df: Drug-disease relation table.
        gene_disease_df: Gene-disease relation table.
        drug_to_idx: Mapping from drug IDs to indices.
        gene_to_idx: Mapping from gene IDs to indices.
        cui_to_idx: Mapping from CUIs to indices.

    Returns:
        The ADR-drug and ADR-protein edge arrays as two distinct relation sets.
    """
    print("Building separate ADR-drug and ADR-protein edges from ADR-disease similarity...")
    
    adr_drug_edges = []
    adr_protein_edges = []
    
    # Process drug-disease links.
    if not drug_disease_df.empty:
        drug_col = drug_disease_df.columns[0]  # The first column contains drug IDs.
        disease_col = drug_disease_df.columns[1]  # The second column contains disease IDs.
        
        for adr_id, threshold_diseases in adr_threshold_diseases.items():
            if adr_id not in cui_to_idx:
                continue
                
            adr_idx = cui_to_idx[adr_id]
            threshold_disease_ids = [disease_id for disease_id, _ in threshold_diseases]
            
            # Find the drugs associated with these diseases.
            for disease_id in threshold_disease_ids:
                related_drugs = drug_disease_df[
                    drug_disease_df[disease_col] == disease_id
                ][drug_col].tolist()
                
                for drug_id in related_drugs:
                    if drug_id in drug_to_idx:
                        drug_idx = drug_to_idx[drug_id]
                        # Store each undirected ADR-drug edge once.
                        adr_drug_edges.append([adr_idx, drug_idx])
    
    # Process gene-disease links using gene IDs for proteins.
    if not gene_disease_df.empty:
        gene_col = gene_disease_df.columns[0]  # The first column contains gene IDs.
        disease_col = gene_disease_df.columns[1]  # The second column contains disease IDs.
        
        for adr_id, threshold_diseases in adr_threshold_diseases.items():
            if adr_id not in cui_to_idx:
                continue
                
            adr_idx = cui_to_idx[adr_id]
            threshold_disease_ids = [disease_id for disease_id, _ in threshold_diseases]
            
            # Find the genes associated with these diseases.
            for disease_id in threshold_disease_ids:
                related_genes = gene_disease_df[
                    gene_disease_df[disease_col] == disease_id
                ][gene_col].tolist()
                
                for gene_id in related_genes:
                    if gene_id in gene_to_idx:
                        gene_idx = gene_to_idx[gene_id]
                        # Store each undirected ADR-protein edge once.
                        adr_protein_edges.append([adr_idx, gene_idx])
    
    # Convert the lists to arrays and remove duplicate edges.
    if adr_drug_edges:
        adr_drug_edges = np.array(adr_drug_edges).T
        adr_drug_edges = np.unique(adr_drug_edges, axis=1)
        print(f"ADR-drug edges: {adr_drug_edges.shape[1]}")
    else:
        adr_drug_edges = np.empty((2, 0), dtype=np.int64)
    
    if adr_protein_edges:
        adr_protein_edges = np.array(adr_protein_edges).T
        adr_protein_edges = np.unique(adr_protein_edges, axis=1)
        print(f"ADR-protein edges: {adr_protein_edges.shape[1]}")
    else:
        adr_protein_edges = np.empty((2, 0), dtype=np.int64)
    
    return adr_drug_edges, adr_protein_edges

def calculate_adr_mechanism_similarity(train_adr_features: np.ndarray, test_adr_features: np.ndarray, 
                                     similarity_metric: str = 'cosine') -> np.ndarray:
    """Compute mechanism similarities between test ADRs and training ADRs.

    Args:
        train_adr_features: Training ADR mechanism features of shape (n_train_adrs, n_features).
        test_adr_features: Test ADR mechanism features of shape (n_test_adrs, n_features).
        similarity_metric: Pairwise similarity metric.

    Returns:
        Similarity matrix of shape (n_test_adrs, n_train_adrs).
    """
    if similarity_metric == 'cosine':
        similarities = cosine_similarity(test_adr_features, train_adr_features)
    elif similarity_metric == 'euclidean':
        distances = euclidean_distances(test_adr_features, train_adr_features)
        similarities = 1 / (1 + distances)
    elif similarity_metric == 'manhattan':
        distances = manhattan_distances(test_adr_features, train_adr_features)
        similarities = 1 / (1 + distances)
    else:
        raise ValueError(f"Unsupported similarity metric: {similarity_metric}")
    
    return similarities

def get_topk_similar_adrs(similarities: np.ndarray, test_adr_ids: List, train_adr_ids: List, 
                         k: int) -> Dict[str, List[Tuple[str, float]]]:
    """Select the top-k most similar training ADRs for each test ADR.

    Args:
        similarities: Similarity matrix of shape (n_test_adrs, n_train_adrs).
        test_adr_ids: IDs in the order of the similarity matrix rows.
        train_adr_ids: IDs in the order of the similarity matrix columns.
        k: Number of candidates to select.

    Returns:
        Mapping from each test ADR ID to its selected (train_adr_id, similarity_score) pairs.
    """
    test_adr_topk_similar = {}
    
    for i, test_adr_id in enumerate(test_adr_ids):
        # Get similarities from this test ADR to all training ADRs.
        adr_similarities = similarities[i]
        
        # Select the indices of the top-k training ADRs.
        topk_indices = np.argsort(adr_similarities)[-k:][::-1]  # In descending order
        
        # Collect the selected ADR IDs and their scores.
        topk_similar_adrs = []
        for idx in topk_indices:
            train_adr_id = train_adr_ids[idx]
            similarity_score = adr_similarities[idx]
            topk_similar_adrs.append((train_adr_id, similarity_score))
        
        test_adr_topk_similar[test_adr_id] = topk_similar_adrs
    
    return test_adr_topk_similar

def build_adr_mechanism_edges(test_adr_topk_similar: Dict[str, List[Tuple[str, float]]], 
                            cui_to_idx: Dict[str, int]) -> np.ndarray:
    """Build bidirectional ADR-ADR edges from mechanism similarity.

    Args:
        test_adr_topk_similar: Mapping from test ADRs to their top-k training ADRs.
        cui_to_idx: Mapping from ADR CUIs to indices.

    Returns:
        ADR edge matrix of shape (2, n_edges), with both directions of each relation.
    """
    edges = []
    
    for test_adr_id, similar_adrs in test_adr_topk_similar.items():
        if test_adr_id not in cui_to_idx:
            continue
            
        test_adr_idx = cui_to_idx[test_adr_id]
        
        for train_adr_id, similarity_score in similar_adrs:
            if train_adr_id not in cui_to_idx:
                continue
                
            train_adr_idx = cui_to_idx[train_adr_id]
            
            # Add both directions of each test-training ADR link.
            edges.append([test_adr_idx, train_adr_idx])
            edges.append([train_adr_idx, test_adr_idx])
    
    if edges:
        return np.array(edges).T  # Transpose to (2, n_edges).
    else:
        return np.empty((2, 0), dtype=np.int64)

def build_train_adr_mechanism_edges(train_adr_topk_similar: Dict[str, List[Tuple[str, float]]], 
                                  cui_to_idx: Dict[str, int]) -> np.ndarray:
    """Build ADR-ADR edges within the training set using mechanism similarity.

    Args:
        train_adr_topk_similar: Mapping from training ADRs to their top-k training ADRs.
        cui_to_idx: Mapping from ADR CUIs to indices.

    Returns:
        Training ADR edge matrix of shape (2, n_edges).
    """
    edges = []
    
    for source_adr_id, similar_adrs in train_adr_topk_similar.items():
        if source_adr_id not in cui_to_idx:
            continue
            
        source_adr_idx = cui_to_idx[source_adr_id]
        
        for target_adr_id, similarity_score in similar_adrs:
            if target_adr_id not in cui_to_idx:
                continue
            
            # Skip self-links.
            if source_adr_id == target_adr_id:
                continue
                
            target_adr_idx = cui_to_idx[target_adr_id]
            
            # Add both directions of the ADR link.
            edges.append([source_adr_idx, target_adr_idx])
            edges.append([target_adr_idx, source_adr_idx])
    
    if edges:
        return np.array(edges).T  # Transpose to (2, n_edges).
    else:
        return np.empty((2, 0), dtype=np.int64)

def apply_adr_weighted_aggregation(adr_features: torch.Tensor, 
                                 adr_similarity_info: dict, 
                                 device: torch.device) -> torch.Tensor:
    """Update ADR features with similarity-weighted aggregation.

    Args:
        adr_features: Current ADR feature matrix of shape (n_adrs, feature_dim).
        adr_similarity_info: Precomputed ADR similarity information.
        device: Target device.

    Returns:
        ADR feature matrix after weighted aggregation.
    """
    if adr_similarity_info is None:
        return adr_features
    
    # Read the precomputed similarity information.
    test_adr_topk_similar = adr_similarity_info['test_adr_topk_similar']
    train_adr_topk_similar = adr_similarity_info['train_adr_topk_similar']
    valid_train_adr_ids = adr_similarity_info['valid_train_adr_ids']
    valid_test_adr_ids = adr_similarity_info['valid_test_adr_ids']
    train_adr_indices = adr_similarity_info['train_adr_indices']
    test_adr_indices = adr_similarity_info['test_adr_indices']
    
    # Get the current ADR embeddings.
    current_adr_features = adr_features.cpu().numpy()
    current_train_adr_embeddings = current_adr_features[train_adr_indices]
    current_test_adr_embeddings = current_adr_features[test_adr_indices]
    
    # Compute weighted-average training ADR embeddings.
    weighted_train_embeddings = current_train_adr_embeddings.copy()
    for i, train_adr_id in enumerate(valid_train_adr_ids):
        if train_adr_id in train_adr_topk_similar:
            similar_adrs = train_adr_topk_similar[train_adr_id]
            
            # Collect embeddings and weights for similar training ADRs.
            similar_embeddings = []
            weights = []
            
            # Include the ADR's own embedding with weight 1.0.
            similar_embeddings.append(current_train_adr_embeddings[i])
            weights.append(1.0)
            
            # Include embeddings for similar training ADRs.
            for similar_train_adr_id, similarity_score in similar_adrs:
                if similar_train_adr_id in valid_train_adr_ids and similar_train_adr_id != train_adr_id:
                    similar_train_idx = valid_train_adr_ids.index(similar_train_adr_id)
                    similar_embeddings.append(current_train_adr_embeddings[similar_train_idx])
                    weights.append(similarity_score)
            
            if len(similar_embeddings) > 1:  # Check whether similar ADRs are available.
                # Compute the weighted mean.
                similar_embeddings = np.array(similar_embeddings)
                weights = np.array(weights)
                weights = weights / weights.sum()  # Normalize the weights.
                
                weighted_embedding = np.average(similar_embeddings, axis=0, weights=weights)
                weighted_train_embeddings[i] = weighted_embedding
    
    # Compute weighted-average test ADR embeddings.
    weighted_test_embeddings = current_test_adr_embeddings.copy()
    for i, test_adr_id in enumerate(valid_test_adr_ids):
        if test_adr_id in test_adr_topk_similar:
            similar_adrs = test_adr_topk_similar[test_adr_id]
            
            # Collect embeddings and weights for similar training ADRs.
            similar_embeddings = []
            weights = []
            
            # Include the ADR's own embedding with weight 1.0.
            similar_embeddings.append(current_test_adr_embeddings[i])
            weights.append(1.0)
            
            # Include embeddings for similar training ADRs.
            for similar_train_adr_id, similarity_score in similar_adrs:
                if similar_train_adr_id in valid_train_adr_ids:
                    train_adr_idx = valid_train_adr_ids.index(similar_train_adr_id)
                    similar_embeddings.append(current_train_adr_embeddings[train_adr_idx])
                    weights.append(similarity_score)
            
            if len(similar_embeddings) > 1:  # Check whether similar ADRs are available.
                # Compute the weighted mean.
                similar_embeddings = np.array(similar_embeddings)
                weights = np.array(weights)
                weights = weights / weights.sum()  # Normalize the weights.
                
                weighted_embedding = np.average(similar_embeddings, axis=0, weights=weights)
                weighted_test_embeddings[i] = weighted_embedding
    
    # Write the aggregated embeddings to the ADR feature matrix.
    updated_adr_features = adr_features.clone()
    updated_adr_features[train_adr_indices] = torch.FloatTensor(weighted_train_embeddings).to(device)
    updated_adr_features[test_adr_indices] = torch.FloatTensor(weighted_test_embeddings).to(device)
    
    return updated_adr_features

def build_drug_gene_disease_hyperedges(drug_gene_disease_df: pd.DataFrame,
                                      drug_to_idx: Dict[str, int],
                                      gene_to_idx: Dict[str, int], 
                                      cui_to_idx: Dict[str, int],
                                      drug_offset: int = 0,
                                      gene_offset: int = 0,
                                      disease_offset: int = 0) -> np.ndarray:
    """Map drug-gene-disease triplets to hyperedges.

    Args:
        drug_gene_disease_df: Drug-gene-disease triplet table.
        drug_to_idx: Mapping from drug IDs to indices.
        gene_to_idx: Mapping from gene IDs to indices.
        cui_to_idx: Mapping from disease CUIs to indices in the shared ADR space.
        drug_offset: Offset for drug nodes.
        gene_offset: Offset for gene nodes.
        disease_offset: Offset for disease nodes in the ADR space.

    Returns:
        Drug-gene-disease hyperedge matrix of shape (3, n_hyperedges).
    """
    if drug_gene_disease_df is None or drug_gene_disease_df.empty:
        return np.empty((3, 0), dtype=np.int64)
    
    hyperedges = []
    
    for _, row in drug_gene_disease_df.iterrows():
        drug_id = row['DrugBank ID']
        gene_id = row['Gene']
        disease_id = row['CUI']
        
        # Check that all three IDs have node indices.
        if (drug_id in drug_to_idx and 
            gene_id in gene_to_idx and 
            disease_id in cui_to_idx):
            
            drug_idx = drug_to_idx[drug_id] + drug_offset
            gene_idx = gene_to_idx[gene_id] + gene_offset  
            disease_idx = cui_to_idx[disease_id] + disease_offset
            
            hyperedges.append([drug_idx, gene_idx, disease_idx])
    
    if hyperedges:
        hyperedges_array = np.array(hyperedges).T  # Transpose to (3, n_hyperedges).
        print(f"Built {hyperedges_array.shape[1]} drug-gene-disease hyperedges.")
        return hyperedges_array
    else:
        print("Warning: No valid drug-gene-disease triplets were found.")
        return np.empty((3, 0), dtype=np.int64)

def build_hypergraph(
    data, ppi_data=None, adr_protein_data=None, dpi_data=None, ddi_data=None,
    gene_hyperedges=None, gene_disease_data=None, drug_disease_data=None,
    drug_gene_disease_hyperedges=None, adr_mechanism_data=None,
    adr_disease_drug_data=None, adr_disease_protein_data=None,
):
    """Build the hypergraph index from row-wise triplets and column-wise relations."""
    node_blocks = []
    size_blocks = []

    def add_edges(edges):
        if edges is not None:
            nodes_per_edge, edge_count = edges.shape
            node_blocks.append(edges.T.reshape(-1))
            size_blocks.append(np.full(edge_count, nodes_per_edge, dtype=np.int64))

    for edges in (data[:, :3].T, ppi_data, adr_protein_data, dpi_data, ddi_data,
                  adr_mechanism_data, gene_disease_data, drug_disease_data):
        add_edges(edges)

    if gene_hyperedges:
        node_blocks.append(np.concatenate(gene_hyperedges))
        size_blocks.append(np.array([len(edge) for edge in gene_hyperedges], dtype=np.int64))

    for edges in (drug_gene_disease_hyperedges, adr_disease_drug_data, adr_disease_protein_data):
        add_edges(edges)

    edge_sizes = np.concatenate(size_blocks)
    node_ids = np.concatenate(node_blocks)
    edge_ids = np.repeat(np.arange(edge_sizes.size), edge_sizes)
    return torch.as_tensor(np.stack((node_ids, edge_ids)), dtype=torch.long, device=device)


def apply_offsets(data, gene_offset, adr_offset):
    """Apply entity-type offsets to the triplet indices."""
    data[:, 1] += gene_offset  # Offset the Gene_ID column.
    data[:, 2] += adr_offset  # Offset the ADR_ID column.
    return data



def build_feature_matrix(df, entity_to_idx, feature_cols):
    """Build a feature matrix, using the first row for repeated entity IDs."""
    # Allocate a matrix with one row per entity and one column per feature.
    num_entities = len(entity_to_idx)
    num_features = len(feature_cols)
    feature_matrix = np.zeros((num_entities, num_features))

    # Populate the feature matrix.
    for entity, idx in entity_to_idx.items():
        if entity in df.index:
            # Select the entity rows explicitly.
            entity_data = df.loc[[entity]].head(1)  # Use the first row when an entity is repeated.
            feature_vector = entity_data[feature_cols].values.flatten()  # Flatten the feature vector.
            feature_matrix[idx] = feature_vector
        else:
            # Use zeros for missing entity features.
            feature_matrix[idx] = np.zeros(num_features)

    return torch.FloatTensor(feature_matrix).to(device)

def prepare_binary_edges_global_ids(df, col1, col2, idx_mapper1, idx_mapper2):
    """Map binary relation endpoints, such as PPI, DPI, and API, to unshifted node indices."""
    if df.empty or col1 not in df.columns or col2 not in df.columns:
        return np.empty((2, 0), dtype=np.int64) # Return an empty edge array.

    # Vectorized mapping
    mapped_col1 = df[col1].map(idx_mapper1).fillna(-1).astype(np.int64)
    mapped_col2 = df[col2].map(idx_mapper2).fillna(-1).astype(np.int64)

    # Filter out invalid mappings
    valid_mask = (mapped_col1 != -1) & (mapped_col2 != -1)

    if not valid_mask.any():
        return np.empty((2, 0), dtype=np.int64)

    node1_indices = mapped_col1[valid_mask].values
    node2_indices = mapped_col2[valid_mask].values
    
    return np.vstack((node1_indices, node2_indices))





def train_step(model, optimizer, loss_func, drug_embed, gene_embed, adr_embed, hp_pos, hp_neg, index, train_pos, epoch, adr_similarity_info=None, alpha=0.4):
    """Run one training step."""
    loss_train = 0
    optimizer.zero_grad()

    # Apply weighted ADR aggregation when configured.
    current_adr_embed = adr_embed
    if adr_similarity_info is not None:
        current_adr_embed = apply_adr_weighted_aggregation(adr_embed, adr_similarity_info, device)

    pred, CL_loss, mrr, ranks = model(drug_embed, gene_embed, current_adr_embed, hp_pos, hp_neg, index[:, 0],
                    index[:, 1], index[:, 2], train_pos[:, 0], train_pos[:, 1], train_pos[:, 2])
    target = torch.from_numpy(index[:, 3]).view(-1, 1).float().to(device)
    loss_1 = loss_func(pred.view(-1, 1), target)
    loss = (1 - alpha) * loss_1 + alpha * CL_loss
    loss.backward(retain_graph=True)
    optimizer.step()
    loss_train += loss.item()

    # Compute and print Hit@K.
    if len(ranks) > 0:
        hits = calculate_hits_ranking_based(ranks, [1, 3, 5])
        print('epoch:{:02d},'.format(epoch + 1), 'loss_train:{:.6f},'.format(loss.item()),
              'MRR:{:.6f},'.format(mrr), 'Hit@1:{:.6f},'.format(hits['hit@1']),
              'Hit@3:{:.6f},'.format(hits['hit@3']), 'Hit@5:{:.6f}'.format(hits['hit@5']))
    else:
        print('epoch:{:02d},'.format(epoch + 1), 'loss_train:{:.6f}'.format(loss.item()))

    return loss_train


def test_step(model, drug_embed, gene_embed, adr_embed, hp_pos, hp_neg, val_data, test_pos):
    """Evaluate the model on a test fold."""
    model.eval()
    with torch.no_grad():
        val_data = np.array(val_data)
        pred, _, mrr, ranks = model(drug_embed, gene_embed, adr_embed,
                               hp_pos, hp_neg, val_data[:, 0], val_data[:, 1], val_data[:, 2],
                               test_pos[:, 0], test_pos[:, 1], test_pos[:, 2])

        pred_np = pred.detach().cpu().numpy()

        # Compute the binary classification metrics.
        auc, aupr, _, _, _ = metrics_graph_with_hits(val_data[:, 3], pred_np)

        # Compute Hit@K from the same ranks used for MRR.
        hits_ranking = calculate_hits_ranking_based(ranks, [1, 3, 5])

        print('val:', 'AUC:{:.6f},'.format(auc), 'AUPR:{:.6f}'.format(aupr), 'MRR:{:.6f}'.format(mrr))
        print('hits:', 'Hit@1:{:.6f},'.format(hits_ranking['hit@1']), 'Hit@3:{:.6f},'.format(hits_ranking['hit@3']), 'Hit@5:{:.6f}'.format(hits_ranking['hit@5']))

    return [auc, aupr, mrr, hits_ranking['hit@1'], hits_ranking['hit@3'], hits_ranking['hit@5']], val_data, pred_np, ranks


def prepare_adr_disease_edges(
    config: Namespace, data_manager: DataManager, adr_fea: torch.Tensor, relations: pd.DataFrame,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build ADR-drug and ADR-gene edges from ADR-disease similarity."""
    adr_disease_drug_edges = np.empty((2, 0), dtype=np.int64)
    adr_disease_gene_edges = np.empty((2, 0), dtype=np.int64)

    print("\n=== Computing ADR-disease similarity ===")

    try:
        # Load the disease features.
        if os.path.exists(config.disease_embeddings_path):
            disease_embeddings_df = pd.read_csv(config.disease_embeddings_path, dtype={0: str}, low_memory=False)
            print(f"Disease features loaded: {disease_embeddings_df.shape}")

            # Build the disease index for the similarity calculation.
            disease_ids = disease_embeddings_df.iloc[:, 0].unique()
            adr_disease_to_idx = {disease_id: idx for idx, disease_id in enumerate(disease_ids)}

            # Prepare the disease feature matrix.
            disease_feature_cols = disease_embeddings_df.columns[1:].tolist()
            disease_features = build_feature_matrix(
                disease_embeddings_df.set_index(disease_embeddings_df.columns[0]), 
                adr_disease_to_idx, 
                disease_feature_cols
            )

            # Get the ADR features.
            adr_features_np = adr_fea.cpu().numpy()
            disease_features_np = disease_features.cpu().numpy()

            # Match the ADR and disease feature dimensions.
            min_dim = min(adr_features_np.shape[1], disease_features_np.shape[1])
            if adr_features_np.shape[1] != disease_features_np.shape[1]:
                print(f"Using the first {min_dim} features to align the ADR and disease dimensions.")
                adr_features_np = adr_features_np[:, :min_dim]
                disease_features_np = disease_features_np[:, :min_dim]

            # Standardize the features.
            if config.adr_disease_normalize:
                print("Standardizing ADR and disease features...")
                scaler = StandardScaler()
                all_features = np.vstack([adr_features_np, disease_features_np])
                all_features_scaled = scaler.fit_transform(all_features)
                adr_features_np = all_features_scaled[:len(adr_features_np)]
                disease_features_np = all_features_scaled[len(adr_features_np):]

            # Compute similarity scores.
            similarities = calculate_adr_disease_similarity(
                adr_features_np, 
                disease_features_np, 
                config.adr_disease_similarity_metric
            )

            # Select diseases above the threshold.
            adr_threshold_diseases = get_diseases_above_threshold_for_adrs(
                similarities,
                data_manager.cui_to_idx,
                adr_disease_to_idx,
                config.adr_disease_similarity_threshold
            )

            relation_types = relations['relation_type']
            endpoint_columns = ['source_id', 'target_id']
            drug_disease_df = relations.loc[relation_types == 'drug_disease', endpoint_columns]
            gene_disease_df = relations.loc[relation_types == 'gene_disease', endpoint_columns]

            # Build the separate ADR-drug and ADR-protein relations.
            adr_disease_drug_edges, adr_disease_gene_edges = build_adr_disease_connections(
                adr_threshold_diseases, 
                drug_disease_df, 
                gene_disease_df,
                data_manager.drug_to_idx, 
                data_manager.gene_to_idx, 
                data_manager.cui_to_idx
            )

            print("ADR-disease similarity calculation complete.")
            print(f"Added ADR-drug edges: {adr_disease_drug_edges.shape[1]}")
            print(f"Added ADR-gene edges: {adr_disease_gene_edges.shape[1]}")

        else:
            print(f"Warning: Disease embedding file not found at {config.disease_embeddings_path}")

    except Exception as e:
        print(f"ADR-disease similarity calculation failed: {str(e)}")
        import traceback
        traceback.print_exc()
    return adr_disease_drug_edges, adr_disease_gene_edges


def prepare_adr_mechanism_edges(
    config: Namespace, data_manager: DataManager, triplets_df: pd.DataFrame
) -> np.ndarray:
    """Build ADR-ADR edges from mechanism features."""
    print("=== Computing ADR mechanism similarity ===")
    try:
        frame = pd.read_csv(config.adr_mechanism_embeddings_path, low_memory=False)
        id_column = frame.columns[0]
        features = build_feature_matrix(
            frame.set_index(id_column), data_manager.cui_to_idx, frame.columns[1:].tolist()
        )

        adr_ids = [adr_id for adr_id in triplets_df['CUI'].unique() if adr_id in data_manager.cui_to_idx]
        adr_indices = [data_manager.cui_to_idx[adr_id] for adr_id in adr_ids]
        if not adr_indices:
            return np.empty((2, 0), dtype=np.int64)

        mechanism_features = features.cpu().numpy()[adr_indices]
        if config.adr_mechanism_normalize:
            mechanism_features = normalize(mechanism_features, norm='l2')

        similarities = calculate_adr_mechanism_similarity(
            mechanism_features, mechanism_features, config.adr_mechanism_similarity_metric
        )
        topk = get_topk_similar_adrs(similarities, adr_ids, adr_ids, config.adr_mechanism_k)
        edges = build_train_adr_mechanism_edges(topk, data_manager.cui_to_idx)
        print(f"ADR-ADR mechanism edges: {edges.shape[1]}")
        return edges

    except FileNotFoundError:
        print(f"Warning: ADR mechanism embedding file not found at {config.adr_mechanism_embeddings_path}")
    except Exception as exc:
        print(f"ADR mechanism similarity calculation failed: {exc}")
        import traceback
        traceback.print_exc()

    return np.empty((2, 0), dtype=np.int64)


def prepare_kg_edges(
    data_manager: DataManager, data: Dict[str, pd.DataFrame],
    adr_fea: torch.Tensor, triplets_df: pd.DataFrame,
) -> dict:
    """Map the six KG relation types to the shared node index space."""
    config = data_manager.config
    gene_offset = data_manager.gene_offset
    adr_offset = data_manager.adr_offset
    gene_to_idx = data_manager.gene_to_idx
    relations = data['kg']
    relation_types = relations['relation_type']
    ppi_edges = prepare_binary_edges_global_ids(
        relations.loc[relation_types == 'ppi'], 'source_id', 'target_id', gene_to_idx, gene_to_idx
    )

    dpi_edges = prepare_binary_edges_global_ids(
        relations.loc[relation_types == 'dpi'], 'source_id', 'target_id', data_manager.drug_to_idx, gene_to_idx
    )

    gene_hyperedges = data_manager.prepare_gene_hyperedges(relations.loc[relation_types == 'gene_hyperedges'])
    adr_drug_edges, adr_gene_edges = prepare_adr_disease_edges(config, data_manager, adr_fea, relations)
    adr_mechanism_edges = prepare_adr_mechanism_edges(config, data_manager, triplets_df)

    return {
        'ppi_data': data_manager.offset_binary_edges(ppi_edges, gene_offset, gene_offset),
        'dpi_data': data_manager.offset_binary_edges(dpi_edges, 0, gene_offset),
        'gene_hyperedges': data_manager.offset_gene_hyperedges(gene_hyperedges),
        'adr_disease_drug_data': data_manager.offset_binary_edges(adr_drug_edges, adr_offset, 0),
        'adr_disease_protein_data': data_manager.offset_binary_edges(adr_gene_edges, adr_offset, gene_offset),
        'adr_mechanism_data': data_manager.offset_binary_edges(adr_mechanism_edges, adr_offset, adr_offset),
    }


def prepare_drug_gene_disease_hyperedges(data_manager: DataManager, relations: pd.DataFrame) -> np.ndarray:
    """Build drug-gene-disease hyperedges from the shared relation table."""
    print("=== Building drug-gene-disease hyperedges ===")
    triplets = relations.loc[relations['relation_type'] == 'drug_gene_disease']
    triplets = triplets.rename(columns={'source_id': 'DrugBank ID', 'gene_id': 'Gene', 'target_id': 'CUI'})
    return build_drug_gene_disease_hyperedges(
        triplets,
        data_manager.drug_to_idx,
        data_manager.gene_to_idx,
        data_manager.cui_to_idx,  # Use the shared CUI index.
        drug_offset=0,  # Drug indices start at zero.
        gene_offset=data_manager.gene_offset,  # Offset the gene indices.
        disease_offset=data_manager.adr_offset,  # Disease CUIs use the ADR index space.
    )


def run_mode_experiment(
    current_mode: List[str], triplets_df: pd.DataFrame, pos_global_set: set, graph_edges: dict,
    data_manager: DataManager, drug_fea: torch.Tensor, gene_fea: torch.Tensor, adr_fea: torch.Tensor,
    config: Namespace, drug_name_map: dict, adr_name_map: dict,
):
    """Run cross-validation for the specified prediction mode."""
    stage_name = "KG+DGD" if config.use_kg else "NoKG+DGD"
    print(f"\n--- Mode {current_mode}, graph configuration {stage_name} ({config.epochs} epochs) ---")

    splitter = degree_stratified_kfold(triplets_df, n_splits=config.n_splits, random_state=config.random_state)
    for fold, (train_idx, val_idx) in enumerate(splitter):
        print(f"\\n=== Processing Fold {fold + 1}/{config.n_splits} ===")
        print(f"Training samples: {len(train_idx)}, validation samples: {len(val_idx)}")
        set_seed_all(config.random_state + fold)

        # Split the training and validation sets.
        train_df = triplets_df.iloc[train_idx]
        val_df = triplets_df.iloc[val_idx]

        # Build the negative-sampling pools.
        train_drug_ids_pool = [data_manager.drug_to_idx[d] for d in train_df['DrugBank ID'].unique()
                              if d in data_manager.drug_to_idx]
        train_gene_ids_pool = [data_manager.gene_to_idx[g] for g in train_df['Gene'].unique()
                              if g in data_manager.gene_to_idx]
        train_adr_ids_pool = [data_manager.cui_to_idx[c] for c in train_df['CUI'].unique()
                              if c in data_manager.cui_to_idx]

        # Sample negative triplets.
        train_neg, val_neg = generate_fold_negatives(
            pos_train=train_df[['Drug_ID', 'Gene_ID', 'ADR_ID']].values,
            pos_val=val_df[['Drug_ID', 'Gene_ID', 'ADR_ID']].values,
            drug_pool=train_drug_ids_pool,
            gene_pool=train_gene_ids_pool,
            adr_pool=train_adr_ids_pool,
            global_exclude=pos_global_set,
            replace_dims=current_mode,
            neg_ratio=config.neg_ratio,
            max_attempts=config.max_attempts
        )

        # Apply node offsets and prepare the training data.
        train_pos_offset = apply_offsets(train_df[['Drug_ID', 'Gene_ID', 'ADR_ID', 'Label']].values.copy(),
                                   data_manager.gene_offset, data_manager.adr_offset)
        val_pos_offset = apply_offsets(val_df[['Drug_ID', 'Gene_ID', 'ADR_ID', 'Label']].values.copy(),
                                 data_manager.gene_offset, data_manager.adr_offset)
        train_neg_offset = apply_offsets(np.array(train_neg).copy(),
                                   data_manager.gene_offset, data_manager.adr_offset)
        val_neg_offset = apply_offsets(np.array(val_neg).copy(),
                                 data_manager.gene_offset, data_manager.adr_offset)

        # Combine positives and negatives, then shuffle.
        train_data = np.concatenate([train_pos_offset, train_neg_offset])
        val_data = np.concatenate([val_pos_offset, val_neg_offset])
        np.random.shuffle(train_data)
        np.random.shuffle(val_data)

        # Build the positive and negative hypergraphs with the same auxiliary relations.
        hypergraph_train_pos = build_hypergraph(train_pos_offset, **graph_edges)
        hypergraph_train_neg = build_hypergraph(train_neg_offset, **graph_edges)

        # Train the model.
        test_result = train_fold_model(
            current_mode, stage_name, fold, train_data, val_data, train_pos_offset, val_pos_offset,
            hypergraph_train_pos, hypergraph_train_neg, drug_fea, gene_fea, adr_fea, config
        )
        test_metrics, val_data_array, pred_np, ranks = test_result

        # Save the evaluation metrics.
        save_results(current_mode, stage_name, fold, test_metrics)

        # Export predictions and model weights.
        save_predictions_to_csv(current_mode, stage_name, fold, val_data_array, pred_np)
        save_best_model_to_folder(current_mode, stage_name, fold)

        _append_fold_rows_to_two_csv(
            current_mode=current_mode,
            stage_name=stage_name,
            fold=fold,
            val_data_array=val_data_array,
            pred_np=pred_np,
            val_pos_offset=val_pos_offset,
            ranks=ranks,
            data_manager=data_manager,
            drug_name_map=drug_name_map,
            adr_name_map=adr_name_map,
        )

        # Release memory between folds.
        torch.cuda.empty_cache()
        gc.collect()


def train_fold_model(current_mode: List[str], stage_name: str, fold: int, train_data: np.ndarray, val_data: np.ndarray,
                    train_pos_offset: np.ndarray, val_pos_offset: np.ndarray,
                    hypergraph_train_pos: torch.Tensor, hypergraph_train_neg: torch.Tensor,
                    drug_fea: torch.Tensor, gene_fea: torch.Tensor, adr_fea: torch.Tensor,
                    config: Namespace, adr_similarity_info: dict = None) -> tuple:
    """Train and evaluate the model for one fold."""
    from model import BioEncoder, Decoder, HGNN, HgnnEncoder

    # Create the model.
    model = HGNN(
        BioEncoder(dim_drug=drug_fea.shape[-1], dim_gene=gene_fea.shape[-1], dim_adr=adr_fea.shape[-1],
                   encoder_output_dim=config.encoder_output_dim),
        HgnnEncoder(config.encoder_output_dim, config.hidden_dim),
        Decoder((config.hidden_dim // 4) * 3),
        (config.hidden_dim // 4),
        replace_dims=current_mode,
        loss_type=config.loss_type
    ).to(device)

    loss_func = torch.nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)

    # Train for the configured number of epochs.
    best_mrr = 0
    for epoch in range(config.epochs):
        model.train()
        train_step(model, optimizer, loss_func, drug_fea, gene_fea, adr_fea, hypergraph_train_pos, hypergraph_train_neg, train_data, train_pos_offset, epoch, adr_similarity_info, config.alpha)

        # Evaluate on the validation fold.
        model.eval()
        with torch.no_grad():
            # Apply weighted ADR aggregation when configured.
            val_adr_fea = adr_fea
            if adr_similarity_info is not None:
                val_adr_fea = apply_adr_weighted_aggregation(adr_fea, adr_similarity_info, device)
            
            val_data_np = np.array(val_data)
            pred, _, mrr, ranks = model(drug_fea, gene_fea, val_adr_fea, hypergraph_train_pos, hypergraph_train_neg,
                               val_data_np[:, 0], val_data_np[:, 1], val_data_np[:, 2],
                               val_pos_offset[:, 0], val_pos_offset[:, 1], val_pos_offset[:, 2])  # Use the offset validation positives.
            auc, aupr, _, _, _ = metrics_graph_with_hits(val_data_np[:, 3], pred.detach().cpu().numpy())

            # Compute Hit@K from the same ranks used for MRR.
            hits = calculate_hits_ranking_based(ranks, [1, 3, 5])

            print('val:', 'auc_val:{:.6f},'.format(auc), 'aupr_val:{:.6f}'.format(aupr), 'MRR:{:.6f}'.format(mrr))
            print('hits:', 'Hit@1:{:.6f},'.format(hits['hit@1']), 'Hit@3:{:.6f},'.format(hits['hit@3']), 'Hit@5:{:.6f}'.format(hits['hit@5']))

            # Save the best model.
            if mrr > best_mrr:
                best_mrr = mrr
                best_hit1 = hits['hit@1']
                best_hit3 = hits['hit@3']
                best_hit5 = hits['hit@5']
                #print(f'*** New Best Model *** AUC:{auc:.6f}, AUPR:{aupr:.6f}, MRR:{best_mrr:.6f}, Hit@1:{best_hit1:.6f}, Hit@3:{best_hit3:.6f}, Hit@5:{best_hit5:.6f}')
                torch.save(model.state_dict(), f'best_model_{"_".join(current_mode)}_{stage_name}_{fold + 1}.pth')

    # Load and evaluate the best model.
    model.load_state_dict(torch.load(f'best_model_{"_".join(current_mode)}_{stage_name}_{fold + 1}.pth'))
    
    # Apply weighted ADR aggregation when configured.
    test_adr_fea = adr_fea
    if adr_similarity_info is not None:
        test_adr_fea = apply_adr_weighted_aggregation(adr_fea, adr_similarity_info, device)
    
    test_result = test_step(model, drug_fea, gene_fea, test_adr_fea, hypergraph_train_pos, hypergraph_train_neg, val_data, val_pos_offset)
    test_metrics, val_data_array, pred_np, ranks = test_result

    # Print the final test metrics.
    print(f'=== Final Test Results ===')
    print(f'AUC: {test_metrics[0]:.6f}, AUPR: {test_metrics[1]:.6f}, MRR: {test_metrics[2]:.6f}')
    print(f'Hit@1: {test_metrics[3]:.6f}, Hit@3: {test_metrics[4]:.6f}, Hit@5: {test_metrics[5]:.6f}')

    # Release the model.
    del model, optimizer, loss_func

    return test_metrics, val_data_array, pred_np, ranks


def _append_df(csv_path: str, df: pd.DataFrame):
    write_header = not os.path.exists(csv_path)
    df.to_csv(csv_path, mode='a', header=write_header, index=False)


def _load_drug_name_map():
    path = SCRIPT_DIR / 'Data' / 'data' / 'pharmgkb&drugbank_labeled_drug.csv'
    if not os.path.exists(path):
        print(f"Warning: drug name file not found: {path}")
        return {}
    df = pd.read_csv(path)
    drugbank_col = None
    for c in ['DrugBank ID', 'drugbank_id', 'drugbank', 'DrugBankID']:
        if c in df.columns:
            drugbank_col = c
            break
    name_col = None
    for c in ['drug name', 'Drug name', 'Drug_Name', 'drug_name', 'Name', 'name']:
        if c in df.columns:
            name_col = c
            break
    if drugbank_col is None or name_col is None:
        print(f"Warning: drug name file columns not recognized. Columns: {df.columns.tolist()}")
        return {}
    mapping = {}
    for _, row in df[[drugbank_col, name_col]].dropna().iterrows():
        mapping[str(row[drugbank_col]).strip()] = str(row[name_col]).strip()
    return mapping


def _load_adr_name_map():
    path = SCRIPT_DIR / 'Data' / 'data' / 'pharmgkb&drugbank_labeled_adrs.csv'
    if not os.path.exists(path):
        print(f"Warning: adr name file not found: {path}")
        return {}
    df = pd.read_csv(path)
    cui_col = None
    for c in ['CUI', 'cui', 'Cui']:
        if c in df.columns:
            cui_col = c
            break
    name_col = None
    for c in ['ADR name', 'adr name', 'ADR_Name', 'adr_name', 'CUI_name', 'Name', 'name']:
        if c in df.columns:
            name_col = c
            break
    if cui_col is None or name_col is None:
        print(f"Warning: adr name file columns not recognized. Columns: {df.columns.tolist()}")
        return {}
    mapping = {}
    for _, row in df[[cui_col, name_col]].dropna().iterrows():
        mapping[str(row[cui_col]).strip()] = str(row[name_col]).strip()
    return mapping


def _append_fold_rows_to_two_csv(
    current_mode: List[str],
    stage_name: str,
    fold: int,
    val_data_array: np.ndarray,
    pred_np: np.ndarray,
    val_pos_offset: np.ndarray,
    ranks: torch.Tensor,
    data_manager: DataManager,
    drug_name_map: dict,
    adr_name_map: dict,
):
    results_dir = get_results_folder_path(stage_name, current_mode)
    all_samples_csv = os.path.join(results_dir, 'all_samples_predictions.csv')
    positive_rank_csv = os.path.join(results_dir, 'positive_samples_rank.csv')

    idx_to_drugbank = {idx: k for k, idx in data_manager.drug_to_idx.items()}
    idx_to_gene = {idx: k for k, idx in data_manager.gene_to_idx.items()}
    idx_to_cui = {idx: k for k, idx in data_manager.cui_to_idx.items()}

    val_data_array = np.array(val_data_array)
    rows = []
    for i in range(val_data_array.shape[0]):
        drug_id = int(val_data_array[i, 0])
        gene_id = int(val_data_array[i, 1])
        adr_id = int(val_data_array[i, 2])

        drug_idx = drug_id
        gene_idx = gene_id - data_manager.gene_offset
        adr_idx = adr_id - data_manager.adr_offset

        drugbank_id = idx_to_drugbank.get(drug_idx, str(drug_idx))
        gene_name = idx_to_gene.get(gene_idx, str(gene_idx))
        cui = idx_to_cui.get(adr_idx, str(adr_idx))

        drug_name = drug_name_map.get(str(drugbank_id), str(drugbank_id))
        adr_name = adr_name_map.get(str(cui), str(cui))

        rows.append({
            'Fold': fold + 1,
            'Mode': current_mode[0],
            'Stage': stage_name,
            'DrugBank_ID': str(drugbank_id),
            'Drug_Name': drug_name,
            'Gene': gene_name,
            'ADR_CUI': str(cui),
            'ADR_Name': adr_name,
            'True_Label': int(val_data_array[i, 3]),
            'Predicted_Score': float(pred_np[i]),
        })
    _append_df(all_samples_csv, pd.DataFrame(rows))

    ranks_np = ranks.detach().cpu().numpy() if isinstance(ranks, torch.Tensor) else np.array(ranks)
    pos_data_np = np.array(val_pos_offset)
    pos_rows = []
    for i in range(pos_data_np.shape[0]):
        drug_id = int(pos_data_np[i, 0])
        gene_id = int(pos_data_np[i, 1])
        adr_id = int(pos_data_np[i, 2])

        drug_idx = drug_id
        gene_idx = gene_id - data_manager.gene_offset
        adr_idx = adr_id - data_manager.adr_offset

        drugbank_id = idx_to_drugbank.get(drug_idx, str(drug_idx))
        gene_name = idx_to_gene.get(gene_idx, str(gene_idx))
        cui = idx_to_cui.get(adr_idx, str(adr_idx))

        drug_name = drug_name_map.get(str(drugbank_id), str(drugbank_id))
        adr_name = adr_name_map.get(str(cui), str(cui))

        pos_rows.append({
            'Fold': fold + 1,
            'Mode': current_mode[0],
            'Stage': stage_name,
            'DrugBank_ID': str(drugbank_id),
            'Drug_Name': drug_name,
            'Gene': gene_name,
            'ADR_CUI': str(cui),
            'ADR_Name': adr_name,
            'Rank': int(ranks_np[i]),
        })
    _append_df(positive_rank_csv, pd.DataFrame(pos_rows))

def save_results(current_mode: List[str], stage_name: str, fold: int, test_metrics: List[float]):
    """Save experiment metrics."""
    results_filename = '5_CV_fold_ablation_results.txt'
    with open(results_filename, 'a') as f:
        f.write(
            f"Mode: {current_mode[0]} | Ablation: {stage_name} | Fold: {fold + 1} | "
            f"AUC: {test_metrics[0]:.6f} | AUPR: {test_metrics[1]:.6f} | MRR: {test_metrics[2]:.6f} | "
            f"Hit@1: {test_metrics[3]:.6f} | Hit@3: {test_metrics[4]:.6f} | Hit@5: {test_metrics[5]:.6f}\n"
        )

def get_results_folder_path(stage_name: str, current_mode: List[str]) -> str:
    """Return the output directory for the given experiment stage and prediction mode."""
    import os
    base_results_dir = 'HyperADRs_results'
    stage_dir = os.path.join(base_results_dir, stage_name)
    mode_results_dir = os.path.join(stage_dir, f'results_{current_mode[0]}')
    os.makedirs(mode_results_dir, exist_ok=True)
    return mode_results_dir

def save_predictions_to_csv(current_mode: List[str], stage_name: str, fold: int, val_data: np.ndarray, pred_np: np.ndarray):
    """Write a fold's prediction scores and ground-truth labels to CSV."""
    import os
    
    # Get the output directory.
    results_dir = get_results_folder_path(stage_name, current_mode)
    
    # Build the prediction table.
    predictions_df = pd.DataFrame({
        'Mode': current_mode[0],
        'Stage': stage_name,
        'Fold': fold + 1,
        'Drug_ID': val_data[:, 0].astype(int),
        'Gene_ID': val_data[:, 1].astype(int),
        'ADR_ID': val_data[:, 2].astype(int),
        'True_Label': val_data[:, 3].astype(int),
        'Predicted_Score': pred_np
    })
    
    # Write the prediction CSV.
    csv_filename = os.path.join(results_dir, f'fold_{fold+1}_predictions.csv')
    predictions_df.to_csv(csv_filename, index=False)
    print(f"Predictions saved to: {csv_filename}")

def save_best_model_to_folder(current_mode: List[str], stage_name: str, fold: int):
    """Copy the best checkpoint to the fold results directory."""
    import os
    import shutil
    
    # Get the output directory.
    results_dir = get_results_folder_path(stage_name, current_mode)
    
    # Find the source checkpoint.
    source_model = f'best_model_{"_".join(current_mode)}_{stage_name}_{fold + 1}.pth'
    
    # Choose the destination checkpoint path.
    target_model = os.path.join(results_dir, f'fold_{fold+1}_best_model.pth')
    
    # Copy the model checkpoint.
    if os.path.exists(source_model):
        shutil.copy(source_model, target_model)
        print(f"Best model saved to: {target_model}")
    else:
        print(f"Warning: Model file {source_model} not found")
