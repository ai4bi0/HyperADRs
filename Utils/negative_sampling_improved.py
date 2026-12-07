from typing import List, Union, Set, Tuple, Optional
import numpy as np
import random

def is_known_relation(drug: int, gene: int, adr: int, 
                     dpi_data: Optional[np.ndarray], 
                     api_data: Optional[np.ndarray]) -> bool:
    """Check whether a candidate triplet contains a known binary relation.

    Args:
        drug: Drug ID.
        gene: Gene ID.
        adr: ADR ID.
        dpi_data: Drug-protein interaction edges.
        api_data: ADR-protein interaction edges.

    Returns:
        True when the triplet contains one of the supplied binary relations.
    """
    # Checking for a known link requires relation data.
    if dpi_data is None and api_data is None:
        return False
    
    # Check the drug-gene relation.
    if dpi_data is not None and dpi_data.shape[1] > 0:
        dpi_pairs = set(tuple(row) for row in dpi_data.T.tolist())
        if (drug, gene) in dpi_pairs:
            return True
    
    # Check the gene-ADR relation.
    if api_data is not None and api_data.shape[1] > 0:
        api_pairs = set(tuple(row) for row in api_data.T.tolist())
        if (gene, adr) in api_pairs:
            return True
    
    return False

def generate_fold_negatives(
        pos_train: np.ndarray,
        pos_val: np.ndarray,
        drug_pool: List[int],
        gene_pool: List[int],
        adr_pool: List[int],
        global_exclude: Set[tuple],
        dpi_data: Optional[np.ndarray] = None,
        api_data: Optional[np.ndarray] = None,
        neg_ratio: int = 3,
        replace_dims: Union[List[str], str] = "all",
        max_attempts: int = 50
) -> Tuple[np.ndarray, np.ndarray]:
    """Sample training and validation negatives for a cross-validation fold.

    Args:
        pos_train: Positive training samples of shape (N, 3) or (N, 4).
        pos_val: Positive validation samples of shape (N, 3) or (N, 4).
        drug_pool: Eligible drug IDs.
        gene_pool: Eligible gene IDs.
        adr_pool: Eligible ADR IDs.
        global_exclude: Set of all known positive triplets.
        dpi_data: Optional drug-protein interaction array of shape (2, M).
        api_data: Optional ADR-protein interaction array of shape (2, M).
        neg_ratio: Negatives per positive sample. Defaults to 3.
        replace_dims: "all" or a sequence with "drug", "gene", or "adr".
        max_attempts: Maximum attempts per negative sample. Defaults to 50.

    Returns:
        The training and validation negative sample arrays.
    """
    # Normalize the replacement options.
    if isinstance(replace_dims, str):
        replace_dims = ["drug", "gene", "adr"] if replace_dims == "all" else [replace_dims]
    
    # Normalize the input array format.
    pos_train_triplets = pos_train[:, :3] if pos_train.shape[1] >= 3 else pos_train
    pos_val_triplets = pos_val[:, :3] if pos_val.shape[1] >= 3 else pos_val
    
    # Initialize the negative sample lists.
    train_neg = []
    val_neg = []
    
    # Generate training negatives.
    train_neg = _generate_negatives(
        pos_samples=pos_train_triplets,
        drug_pool=drug_pool,
        gene_pool=gene_pool,
        adr_pool=adr_pool,
        global_exclude=global_exclude,
        dpi_data=dpi_data,
        api_data=api_data,
        neg_ratio=neg_ratio,
        replace_dims=replace_dims,
        max_attempts=max_attempts
    )
    
    # Generate validation negatives.
    val_neg = _generate_negatives(
        pos_samples=pos_val_triplets,
        drug_pool=drug_pool,
        gene_pool=gene_pool,
        adr_pool=adr_pool,
        global_exclude=global_exclude,
        dpi_data=dpi_data,
        api_data=api_data,
        neg_ratio=neg_ratio,
        replace_dims=replace_dims,
        max_attempts=max_attempts
    )
    
    return np.array(train_neg), np.array(val_neg)

def _generate_negatives(
        pos_samples: np.ndarray,
        drug_pool: List[int],
        gene_pool: List[int],
        adr_pool: List[int],
        global_exclude: Set[tuple],
        dpi_data: Optional[np.ndarray],
        api_data: Optional[np.ndarray],
        neg_ratio: int,
        replace_dims: List[str],
        max_attempts: int
) -> List[List[int]]:
    """Generate negatives by replacing entities in positive triplets.

    Args:
        pos_samples: Positive samples of shape (N, 3).
        drug_pool: Eligible drug IDs.
        gene_pool: Eligible gene IDs.
        adr_pool: Eligible ADR IDs.
        global_exclude: Set of all known positive triplets.
        dpi_data: Optional drug-protein interaction array of shape (2, M).
        api_data: Optional ADR-protein interaction array of shape (2, M).
        neg_ratio: Negatives per positive sample.
        replace_dims: Entity types to replace, drawn from "drug", "gene", and "adr".
        max_attempts: Maximum attempts per negative sample.

    Returns:
        Negative samples of the form [drug_id, gene_id, adr_id, 0].
    """
    negatives = []
    local_exclude = set(global_exclude)  # Copy the exclusion set locally.
    
    # Check the candidate pool sizes.
    valid_dims = []
    if "drug" in replace_dims and len(drug_pool) > 1:
        valid_dims.append("drug")
    if "gene" in replace_dims and len(gene_pool) > 1:
        valid_dims.append("gene")
    if "adr" in replace_dims and len(adr_pool) > 1:
        valid_dims.append("adr")
    
    if not valid_dims:
        print("Warning: No valid entity types selected for negative sampling.")
        return negatives
    
    # Generate negatives for each positive triplet.
    for sample in pos_samples:
        d, g, a = sample[:3]
        
        # Sample replacements for each selected entity type.
        for dim in valid_dims:
            # Determine the number of negatives for this entity type.
            samples_needed = neg_ratio // len(valid_dims)
            if samples_needed == 0:
                samples_needed = 1  # Generate at least one negative.
            
            samples_generated = 0
            attempts = 0
            
            while samples_generated < samples_needed and attempts < max_attempts:
                attempts += 1
                
                # Choose a replacement entity from the current pool.
                if dim == "drug" and len(drug_pool) > 1:
                    candidate_drugs = [x for x in drug_pool if x != d]
                    new_d = random.choice(candidate_drugs)
                    triplet = (new_d, g, a)
                    
                    if triplet not in local_exclude and not is_known_relation(new_d, g, a, dpi_data, api_data):
                        negatives.append([new_d, g, a, 0])
                        local_exclude.add(triplet)
                        samples_generated += 1
                
                elif dim == "gene" and len(gene_pool) > 1:
                    candidate_genes = [x for x in gene_pool if x != g]
                    new_g = random.choice(candidate_genes)
                    triplet = (d, new_g, a)
                    
                    if triplet not in local_exclude and not is_known_relation(d, new_g, a, dpi_data, api_data):
                        negatives.append([d, new_g, a, 0])
                        local_exclude.add(triplet)
                        samples_generated += 1
                
                elif dim == "adr" and len(adr_pool) > 1:
                    candidate_adrs = [x for x in adr_pool if x != a]
                    new_a = random.choice(candidate_adrs)
                    triplet = (d, g, new_a)
                    
                    if triplet not in local_exclude and not is_known_relation(d, g, new_a, dpi_data, api_data):
                        negatives.append([d, g, new_a, 0])
                        local_exclude.add(triplet)
                        samples_generated += 1
            
            # Report when fewer than the requested negatives are found.
            if samples_generated < samples_needed:
                print(f"Warning: Could not generate enough negatives for {(d, g, a)} when replacing {dim}.")
    
    # Update the shared exclusion set.
    global_exclude.update(local_exclude - global_exclude)
    
    return negatives

def check_negative_samples(pos_samples: np.ndarray, neg_samples: np.ndarray) -> bool:
    """Check that the negative and positive triplet sets are disjoint.

    Args:
        pos_samples: Positive samples with at least three columns.
        neg_samples: Negative samples with at least three columns.

    Returns:
        True when the two sets share no triplets.
    """
    # Extract the triplet IDs.
    pos_triplets = set(tuple(x[:3]) for x in pos_samples)
    neg_triplets = set(tuple(x[:3]) for x in neg_samples)
    
    # Find triplets shared by both sets.
    overlap = pos_triplets.intersection(neg_triplets)
    
    if overlap:
        print(f"Found {len(overlap)} triplets shared by the positive and negative sets.")
        for triplet in overlap:
            print(f"Overlapping triplet: {triplet}")
        return False
    else:
        print("The positive and negative triplet sets are disjoint.")
        return True 
