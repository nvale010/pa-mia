import argparse

from pamia._internal import (
    SAMPLING_METHODS,
    ASYNC_SAMPLING_METHODS,
    POSTPROCESS_METHODS,
    INFERENCE_METHODS,
)

def _data_arg(v):
    valid = {"swj0419/WikiMIA", "iamgroot42/mimir", "SimMIA/WikiMIA-25"}
    if v in valid or v.startswith("local:"):
        return v
    raise argparse.ArgumentTypeError(
        f"--data must be one of {valid} or start with 'local:'"
    )



def add_arguments(parser: argparse.ArgumentParser):
    # Basic
    parser.add_argument(
        "--gpu_ids", type=str, nargs="+", default=[], help="the GPUs to use"
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=5,
        help="the max concurrency for calling APIs",
    )
    parser.add_argument(
        "--model_name_or_path",
        type=str,
        default="EleutherAI/pythia-6.9b",
        help="the model to attack",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="the directory to store the result",
    )
    parser.add_argument(
        "--overwrite", action="store_true", help="whether to rewrite the cached result"
    )

    # Data
    parser.add_argument(
    "--data",
    type=_data_arg,
    default="swj0419/WikiMIA",
    )
    parser.add_argument(
        "--sub_dataset",
        type=str,
        default=None,
        help="the subset of the dataset to evaluate",
    )
    split_choices = ["ngram_7_0.2", "ngram_13_0.2"]
    parser.add_argument(
        "--split",
        type=str,
        choices=split_choices,
        default="ngram_7_0.2",
        help=f"Required if `--data iamgroot42/mimir`. Choices: {split_choices}",
    )

    # Preprocess
    parser.add_argument("--num_shots", type=int, default=1, help="the prefix shots")
    parser.add_argument(
        "--prefix_len", type=int, default=-1, help="the length of the non member prfix."
    )
    parser.add_argument(
        "--prefix_ratio",
        type=float,
        default=0.0,
        help="the part that will not calculate as test",
    )

    # Sampling
    parser.add_argument(
        "--sampling",
        type=str,
        default="relative_word_by_word",
        choices=set(SAMPLING_METHODS.list_keys() + ASYNC_SAMPLING_METHODS.list_keys()),
        help="the function name to sample for each test instance",
    )
    parser.add_argument(
        "--probe",
        type=str,
        default=None,
        help="force a specific probe; if unset, route by --sub_dataset",
    )
    parser.add_argument(
    "--hierarchical_positions",
    type=int,
    default=120,
    help=(
        "evenly sampled positions for hackernews_hierarchical "
        "(must be >=80)"
    ),
    )
    parser.add_argument(
    "--hierarchical_folds",
    type=int,
    default=5,
    help="cross-fitting folds for hackernews_hierarchical scoring",
)
    parser.add_argument("--cloze_style", choices=["suffix", "inline"], default="suffix")
    parser.add_argument(
        "--route",
        type=str,
        choices=["static", "agentic"],
        default="static",
        help="static: domain lookup. agentic: a separate LLM classifies each text.",
    )
    parser.add_argument(
    "--max_examples",
    type=int,
    default=None,
    help="maximum number of dataset examples to process; useful for smoke tests",
)
    parser.add_argument("--cloze_sim", choices=["exact", "embed"], default="exact")
    parser.add_argument("--cloze_k", type=float, default=1.0)
    parser.add_argument(
        "--router_model",
        type=str,
        default=None,
        help="orchestrator model for --route agentic. MUST be an api: model and "
             "SHOULD differ from --model_name_or_path (the target).",
    )
    parser.add_argument(
    "--wikimia_router_mode",
    choices=["train_binary", "consensus", "numeric_only", "digit_only", "uniform"],
    default="train_binary",
    help="WikiMIA binary-router scoring mode.",
    )
    parser.add_argument(
    "--wikimia_router_auc_threshold",
    type=float,
    default=0.60,
    help="Training-only category AUC threshold for binary weight=1.",
    )
    parser.add_argument(
    "--wikimia_router_folds",
    type=int,
    default=5,
    help="Cross-fitting folds for wikimia_binary_router.",
    )
    parser.add_argument(
    "--wikimia_router_min_per_class",
    type=int,
    default=20,
    help="Minimum member and nonmember passages required to select a category.",
    )
    parser.add_argument(
    "--wikimia_exclude_years",
    action="store_true",
    help="Exclude bare four-digit 1000-2999 targets from router fitting/scoring.",
    )
    parser.add_argument(
    "--wikimia_holdout_repeats",
    type=int,
    default=0,
    help="Number of repeated held-out WikiMIA evaluations. 0 disables automatic holdout validation.",
)

    parser.add_argument(
        "--wikimia_holdout_test_size",
        type=float,
        default=0.30,
        help="Held-out test fraction for repeated WikiMIA validation.",
    )
    parser.add_argument(
        "--wikimia_numeric_gate_folds",
        type=int,
        default=5,
        help="Number of outer cross-fitting folds for the WikiMIA numeric-gated attack.",
    )

    parser.add_argument(
        "--wikimia_numeric_gate_k_values",
        type=int,
        nargs="+",
        default=[1, 2, 3, 5],
        help="Candidate minimum numeric-position counts learned on training data only.",
    )
    parser.add_argument(
        "--wikimia_holdout_output_dir",
        type=str,
        default="",
        help="Directory for automatic WikiMIA held-out validation outputs.",
    )
    parser.add_argument("--cloze_all_positions", action="store_true")
    parser.add_argument("--cloze_relative", action="store_true")
    parser.add_argument("--cloze_baseline_words", type=int, default=2)
    parser.add_argument(
        "--router_max_chars",
        type=int,
        default=1500,
        help="chars of each text shown to the router",
    )
    parser.add_argument(
        "--normalize_scores",
        type=str,
        choices=["none", "rank"],
        default="none",
        help="none: pool raw (single-probe runs only). rank: per-probe rank-norm "
             "before pooling (required for mixed-probe/agentic runs).",
    )
    parser.add_argument(
        "--probe_top_tokens",
        type=int,
        default=8,
        help="max high-rarity tokens to probe per instance",
    )
    parser.add_argument(
        "--context_guard",
        action="store_true",
        help="trim the non-member shot prefix (from the left) so relative "
             "word-by-word prompts stay inside the model's context window. "
             "Off by default to reproduce upstream SimMIA exactly.",
    )
    parser.add_argument(
        "--top_k", type=int, default=20, help="the top_k value of sampling generation"
    )
    parser.add_argument(
        "--num_samples",
        type=int,
        default=100,
        help="the number of samples of sampling generation",
    )
    parser.add_argument("--seed", type=int, default=42, help="the random seed used for data/generation")

    # RL-policy options
    parser.add_argument(
        "--rl_probe_variant",
        type=str,
        choices=["reliability", "joint"],
        default="reliability",
        help="RL-policy variant to use for scoring/evaluation.",
    )
    parser.add_argument(
        "--rl_probe_artifacts",
        type=str,
        default="",
        help=(
            "Optional path to the retained RL-policy artifact directory. "
            "If omitted, use pamia/rl_probe_artifacts."
        ),
    )
    parser.add_argument(
        "--rl_boundary_samples",
        type=int,
        default=20,
        help="Number of samples used by the RL policy's Wikipedia Boundary Cloze evidence.",
    )
    parser.add_argument(
        "--rl_boundary_sites",
        type=int,
        default=40,
        help="Maximum number of sites used by the RL policy's Wikipedia Boundary Cloze evidence.",
    )
    parser.add_argument(
        "--rl_hierarchy_samples",
        type=int,
        default=10,
        help="Number of samples used by the RL policy's HackerNews hierarchy evidence.",
    )

    parser.add_argument(
        "--rl_checkpoint_seed",
        type=int,
        default=None,
        help=(
            "Frozen RL-policy checkpoint seed. If omitted, defaults to --seed. "
            "Use this to vary generation randomness without changing the retained "
            "RL checkpoint (available checkpoints: 13, 29, 41, 53, 67)."
        ),
    )

    # Postprocess
    parser.add_argument(
        "--postprocess",
        type=str,
        default=None,
        choices=POSTPROCESS_METHODS.list_keys(),
        help="the function name to postprocess each test instance",
    )
    parser.add_argument(
        "--embedding_model",
        type=str,
        default="sentence-transformers/all-MiniLM-L6-v2",
        help="the model used to compute semantic similarity",
    )
    parser.add_argument("--adapt_mode", choices=["rule", "agentic"], default="rule",
        help="rule: deterministic hand-rules (reproducible, no extra LLM). "
             "agentic: the router LLM drives commit/switch/intensify.")
    parser.add_argument("--max_adapt_steps", type=int, default=2)
    parser.add_argument("--min_probe_sites", type=int, default=3,
        help="below this, a structured probe is deemed unfit -> switch")
    parser.add_argument("--min_concentration", type=float, default=0.4,
        help="below this, intensify (more samples) once before committing")
    parser.add_argument(
        "--smoothing", action="store_true", help="whether to apply Laplace Smoothing"
    )
    parser.add_argument(
        "--exact_match_number",
        action="store_true",
        help="compute exact match for numbers",
    )
   

    # Membership inference
    parser.add_argument(
        "--inference",
        type=str,
        default="relative_semantic_ratio",
        choices=INFERENCE_METHODS.list_keys(),
        help="the function name to infer the membership for each test instance",
    )

    # Additional
    parser.add_argument(
        "--params",
        type=str,
        default=None,
        help="the additional hyperparameter setting, e.g., `decoding:greedy`",
    )

    return parser
