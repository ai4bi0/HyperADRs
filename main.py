"""Entry point for HyperADRs five-fold cross-validation."""

import argparse
import os
from collections.abc import Sequence
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
MODES = ("drug", "gene", "adr")
SIMILARITY_METRICS = ("cosine", "euclidean", "manhattan")


def build_experiment_parser(
    description: str = "HyperADRs five-fold cross-validation", *, contextual: bool = False,
) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=description,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    training = parser.add_argument_group("Training")
    training.add_argument("--epochs", type=int, default=1000, help="Training epochs per fold")
    training.add_argument("--lr", dest="learning_rate", type=float, default=0.005,
                          help="Adam learning rate")
    training.add_argument("--weight_decay", type=float, default=1e-4, help="Adam weight decay")
    training.add_argument("--alpha", type=float, default=0.9, help="Contrastive loss weight")
    training.add_argument("--loss_type", nargs="*", choices=("cl",), default=["cl"],
                          help="Contrastive loss options. Pass --loss_type alone to disable contrastive loss")

    data = parser.add_argument_group("Data and negative sampling")
    data.add_argument("--data_dir", type=str, default="Data/PharmGKB",
                      help="Input directory relative to the script, or an absolute path")
    data.add_argument("--neg_ratio", type=int, default=3, help="Negative samples per positive")
    data.add_argument("--max_attempts", type=int, default=50,
                      help="Maximum negative sampling attempts")

    cv = parser.add_argument_group("Cross-validation")
    cv.add_argument("--seed", dest="random_state", type=int, default=0, help="Random seed")
    cv.add_argument("--n_splits", type=int, default=5, help="Number of cross-validation folds")
    parser.set_defaults(modes=("adr",), contextual_modes=MODES)
    modes_field = "contextual_modes" if contextual else "modes"
    cv.add_argument("--modes", dest=modes_field, nargs="+", choices=MODES, help="Entities to rank, in run order")

    model = parser.add_argument_group("Model")
    model.add_argument("--encoder_output_dim", type=int, default=128,
                       help="Entity encoder output size")
    model.add_argument("--hidden_dim", type=int, default=512, help="Hypergraph encoder hidden size")

    kg = parser.add_argument_group("Knowledge graph")
    kg.add_argument("--kg", dest="use_kg", action=argparse.BooleanOptionalAction, default=True,
                    help="Include the six KG relation types as one group")
    kg.add_argument("--adr_disease_similarity_threshold", type=float, default=0.8,
                    help="ADR-disease similarity threshold")
    kg.add_argument("--adr_disease_similarity_metric", choices=SIMILARITY_METRICS, default="cosine",
                    help="ADR-disease similarity metric")
    kg.add_argument("--adr_disease_normalize", action=argparse.BooleanOptionalAction, default=False,
                    help="Standardize ADR and disease features before computing similarity")
    kg.add_argument("--adr_mechanism_k", type=int, default=5,
                    help="Number of candidates selected by ADR mechanism similarity")
    kg.add_argument("--adr_mechanism_similarity_metric", choices=SIMILARITY_METRICS, default="cosine",
                    help="ADR mechanism similarity metric")
    kg.add_argument("--adr_mechanism_normalize", action=argparse.BooleanOptionalAction, default=False,
                    help="Apply L2 normalization to ADR mechanism features")

    return parser


def parse_experiment_args(
    parser: argparse.ArgumentParser, argv: Sequence[str] | None = None,
) -> argparse.Namespace:
    """Parse experiment options and resolve input paths relative to this script."""
    args = parser.parse_args(argv)
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    if args.n_splits < 2:
        parser.error("--n_splits must be at least 2")
    if args.encoder_output_dim < 1 or args.hidden_dim < 8:
        parser.error("--encoder_output_dim must be positive and --hidden_dim must be at least 8")

    args.loss_type = list(args.loss_type)
    data_dir = (SCRIPT_DIR / Path(args.data_dir).expanduser()).resolve()
    args.data_dir = str(data_dir)
    args.kg_path = str(data_dir / "kg_relations.csv")
    args.disease_embeddings_path = str(data_dir / "PharmGKB_disease_embeddings.csv")
    args.adr_mechanism_embeddings_path = str(data_dir / "adr_mechanism_wide_embeddings.csv")
    return args


def run_experiment(config: argparse.Namespace | None = None, *, modes: Sequence[str] | str | None = None):
    """Run the full experiment."""
    if config is None:
        config = parse_experiment_args(build_experiment_parser(), [])
    if modes is None:
        modes = config.modes
    if isinstance(modes, str):
        modes = (modes,)
    selected_modes = tuple(dict.fromkeys(modes))
    if not selected_modes or any(mode not in MODES for mode in selected_modes):
        raise ValueError("Select one or more valid modes from drug, gene, and adr.")

    from Utils.utils_ import (
        DataManager,
        _load_adr_name_map,
        _load_drug_name_map,
        prepare_drug_gene_disease_hyperedges,
        prepare_kg_edges,
        run_mode_experiment,
        set_seed_all,
    )

    set_seed_all(config.random_state)
    data_manager = DataManager(config)

    print("=== Loading and preprocessing data ===")
    # Load the input data.
    data = data_manager.load_all_data()

    # Build entity index mappings.
    data_manager.create_index_mappings(data)

    # Prepare entity features.
    drug_fea = data_manager.process_entity_features(data['drug'], 'DrugBank ID', data_manager.drug_to_idx)
    gene_fea = data_manager.process_entity_features(data['gene'], 'Gene', data_manager.gene_to_idx)
    adr_fea = data_manager.process_entity_features(data['adr'], 'CUI', data_manager.cui_to_idx)

    drug_name_map = _load_drug_name_map()
    adr_name_map = _load_adr_name_map()

    # Prepare the training triplets.
    pharmgkb_triplets_df = data['triplets'][['DrugBank ID', 'Gene', 'CUI']].copy()
    pharmgkb_triplets_df['Label'] = 1
    pharmgkb_triplets_df['Drug_ID'] = pharmgkb_triplets_df['DrugBank ID'].map(data_manager.drug_to_idx).fillna(-1).astype(int)
    pharmgkb_triplets_df['Gene_ID'] = pharmgkb_triplets_df['Gene'].map(data_manager.gene_to_idx).fillna(-1).astype(int)
    pharmgkb_triplets_df['ADR_ID'] = pharmgkb_triplets_df['CUI'].map(data_manager.cui_to_idx).fillna(-1).astype(int)

    # Collect all known positive triplets using unshifted IDs.
    pharmgkb_pos_global_set = set(tuple(x) for x in pharmgkb_triplets_df[['Drug_ID', 'Gene_ID', 'ADR_ID']].values)

    graph_edges = {}
    if config.use_kg:
        graph_edges = prepare_kg_edges(data_manager, data, adr_fea, pharmgkb_triplets_df)
    graph_edges["drug_gene_disease_hyperedges"] = prepare_drug_gene_disease_hyperedges(data_manager, data["kg"])

    print("=== Data loading and preprocessing complete ===")

    for mode in selected_modes:
        run_mode_experiment(
            [mode], pharmgkb_triplets_df, pharmgkb_pos_global_set, graph_edges,
            data_manager, drug_fea, gene_fea, adr_fea, config, drug_name_map, adr_name_map,
        )


def main():
    config = parse_experiment_args(build_experiment_parser())
    # Save models and results beside this script when launched directly.
    os.chdir(SCRIPT_DIR)
    run_experiment(config)


if __name__ == "__main__":
    main()
