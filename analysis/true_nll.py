#!/usr/bin/env python3
"""
compute_true_ppl_all_domains.py

Compute true teacher-forced token log-probabilities, NLL, and perplexity for
Pythia-6.9B (or another Hugging Face causal LM) over the exact benchmark text.

Designed for the 8-domain Membership Inference Attack project:
  - WikiMIA_length32
  - pubmed_central
  - pile_cc
  - github
  - wikipedia_(en)
  - arxiv
  - hackernews
  - dm_mathematics

Input:
  1) A directory containing the existing SaMIA result ZIPs. The script
     auto-discovers */full_dataset.jsonl inside each ZIP and prefers the /7/
     run when multiple seeds/runs exist.
  2) Direct .jsonl files are also supported.

Expected record schema (auto-detected):
  text:  input | text | passage | content | sequence
  label: label | membership_label | member | is_member
  id:    sample_id | id | passage_id | record_id | index  (optional)

The current SaMIA full_dataset.jsonl files have:
    {"input": ..., "label": 0|1, "prefix": ...}
and no explicit sample ID. For those files this script assigns a stable ID
<domain>:<zero-padded source row index>, while preserving source_record_index
and a SHA-256 hash of the exact input text.

Output:
  <output_dir>/<domain>_true_ppl.jsonl
  <output_dir>/ALL_DOMAINS_true_ppl.jsonl
  <output_dir>/ppl_manifest.json

Each output JSONL row contains passage-level mean NLL/PPL plus token-level
log-probability, NLL, probability, and token perplexity for every scored token.

This is a privileged/white-box diagnostic. The MIAs themselves can remain
black-box; this script is used only to measure the true target-model likelihood
that the attacks are trying to approximate.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Tuple

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer


TEXT_FIELDS = ("input", "text", "passage", "content", "sequence")
LABEL_FIELDS = ("label", "membership_label", "member", "is_member")
ID_FIELDS = ("sample_id", "id", "passage_id", "record_id", "index")

CANONICAL_DOMAINS = (
    "WikiMIA_length32",
    "pubmed_central",
    "pile_cc",
    "github",
    "wikipedia_(en)",
    "arxiv",
    "hackernews",
    "dm_mathematics",
)

DOMAIN_ALIASES = {
    "wikimia": "WikiMIA_length32",
    "wikimia_length32": "WikiMIA_length32",
    "pubmed": "pubmed_central",
    "pubmed_central": "pubmed_central",
    "pile": "pile_cc",
    "pile_cc": "pile_cc",
    "github": "github",
    "wikipedia": "wikipedia_(en)",
    "wikipedia_en": "wikipedia_(en)",
    "wikipedia_(en)": "wikipedia_(en)",
    "arxiv": "arxiv",
    "hackernews": "hackernews",
    "hacker_news": "hackernews",
    "dm": "dm_mathematics",
    "dm_mathematics": "dm_mathematics",
}


@dataclass
class Source:
    domain: str
    kind: str                 # "zip" or "jsonl"
    path: Path
    inner_path: Optional[str] = None


def normalize_domain(raw: str) -> Optional[str]:
    s = raw.lower().replace("-", "_").replace(" ", "_")
    if "wikimia" in s and ("length32" in s or "length_32" in s or "wiki" in s):
        return "WikiMIA_length32"
    if "pubmed" in s:
        return "pubmed_central"
    if "pile_cc" in s or "pilecc" in s:
        return "pile_cc"
    if "github" in s:
        return "github"
    if "wikipedia" in s:
        return "wikipedia_(en)"
    if "arxiv" in s:
        return "arxiv"
    if "hackernews" in s or "hacker_news" in s:
        return "hackernews"
    if "dm_mathematics" in s or "dmmathematics" in s:
        return "dm_mathematics"
    return DOMAIN_ALIASES.get(s)


def choose_full_dataset_member(names: List[str]) -> Optional[str]:
    candidates = [n for n in names if n.endswith("full_dataset.jsonl")]
    if not candidates:
        return None

    # Prefer the exact SaMIA seed/run used throughout this project.
    seed7 = [n for n in candidates if "/7/full_dataset.jsonl" in n]
    if seed7:
        candidates = seed7

    # Prefer wikipedia_(en) over any unused wikipedia_en directory.
    preferred_wiki = [n for n in candidates if "wikipedia_(en)" in n.lower()]
    if preferred_wiki:
        candidates = preferred_wiki

    return sorted(candidates, key=lambda x: (len(x), x))[0]


def discover_sources(input_root: Path) -> Dict[str, Source]:
    found: Dict[str, Source] = {}

    # ZIPs: preferred because the existing 8 SaMIA archives all contain
    # the exact benchmark text and labels in full_dataset.jsonl.
    for path in sorted(input_root.rglob("*.zip")):
        try:
            with zipfile.ZipFile(path) as zf:
                inner = choose_full_dataset_member(zf.namelist())
                if inner is None:
                    continue
                domain = normalize_domain(inner) or normalize_domain(path.name)
                if domain and domain not in found:
                    found[domain] = Source(domain, "zip", path, inner)
        except zipfile.BadZipFile:
            continue

    # Direct JSONL fallback.
    for path in sorted(input_root.rglob("*.jsonl")):
        domain = normalize_domain(str(path))
        if domain and domain not in found:
            found[domain] = Source(domain, "jsonl", path, None)

    return found


def iter_jsonl(source: Source) -> Iterator[Dict[str, Any]]:
    if source.kind == "zip":
        assert source.inner_path is not None
        with zipfile.ZipFile(source.path) as zf:
            with zf.open(source.inner_path) as f:
                for raw in f:
                    raw = raw.strip()
                    if raw:
                        yield json.loads(raw.decode("utf-8"))
    else:
        with source.path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    yield json.loads(line)


def first_present(obj: Dict[str, Any], candidates: Iterable[str]) -> Tuple[Optional[str], Any]:
    for key in candidates:
        if key in obj:
            return key, obj[key]
    return None, None


def normalize_label(value: Any) -> int:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)):
        iv = int(value)
        if iv in (0, 1):
            return iv
    if isinstance(value, str):
        s = value.strip().lower()
        if s in {"1", "member", "m", "true", "yes"}:
            return 1
        if s in {"0", "nonmember", "non-member", "nm", "false", "no"}:
            return 0
    raise ValueError(f"Cannot normalize membership label: {value!r}")


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def choose_dtype(name: str):
    if name == "fp32":
        return torch.float32
    if name == "fp16":
        return torch.float16
    if name == "bf16":
        return torch.bfloat16
    if name == "auto":
        if torch.cuda.is_available():
            major, _ = torch.cuda.get_device_capability()
            return torch.bfloat16 if major >= 8 else torch.float16
        return torch.float32
    raise ValueError(name)


def model_input_device(model) -> torch.device:
    # Works with both ordinary .to(device) and Accelerate device_map models.
    try:
        return model.get_input_embeddings().weight.device
    except Exception:
        return next(model.parameters()).device


def tokenize_with_offsets(tokenizer, text: str):
    kwargs = dict(
        add_special_tokens=False,
        return_tensors="pt",
    )
    try:
        enc = tokenizer(text, return_offsets_mapping=True, **kwargs)
        offsets = enc.pop("offset_mapping")[0].tolist()
    except Exception:
        enc = tokenizer(text, **kwargs)
        offsets = None
    return enc["input_ids"][0], offsets


@torch.inference_mode()
def score_sequence(
    model,
    tokenizer,
    text: str,
    max_context: int,
    stride: int,
) -> Dict[str, Any]:
    ids_cpu, offsets = tokenize_with_offsets(tokenizer, text)
    seq_len = int(ids_cpu.numel())

    if seq_len < 2:
        return {
            "num_tokens": seq_len,
            "num_scored_tokens": 0,
            "total_nll": None,
            "mean_nll": None,
            "perplexity": None,
            "token_results": [],
        }

    device = model_input_device(model)
    token_rows: List[Dict[str, Any]] = []
    total_nll = 0.0
    total_scored = 0
    prev_end = 0

    # Each token index >= 1 is scored exactly once. Overlap supplies context;
    # only the fresh target portion contributes to the output/statistics.
    for begin in range(0, seq_len, stride):
        end = min(begin + max_context, seq_len)
        if end - begin < 2:
            break

        window = ids_cpu[begin:end].unsqueeze(0).to(device)
        outputs = model(input_ids=window, use_cache=False)
        logits = outputs.logits[0, :-1, :].float()
        labels = window[0, 1:]

        log_probs = torch.log_softmax(logits, dim=-1)
        target_logp = log_probs.gather(1, labels.unsqueeze(1)).squeeze(1)

        # target_logp[j] scores global token index begin + j + 1
        first_target_global = max(begin + 1, prev_end)
        first_j = first_target_global - begin - 1

        if first_j < target_logp.numel():
            fresh_logp = target_logp[first_j:]
            fresh_labels = labels[first_j:]
            fresh_start_global = begin + first_j + 1

            nlls = (-fresh_logp).detach().cpu().tolist()
            logps = fresh_logp.detach().cpu().tolist()
            label_ids = fresh_labels.detach().cpu().tolist()

            for local_k, (tok_id, lp, nll) in enumerate(zip(label_ids, logps, nlls)):
                global_idx = fresh_start_global + local_k
                prob = math.exp(lp) if lp > -745 else 0.0
                tok_ppl = math.exp(min(float(nll), 700.0))
                row = {
                    "token_index": int(global_idx),
                    "token_id": int(tok_id),
                    "token": tokenizer.convert_ids_to_tokens(int(tok_id)),
                    "decoded_token": tokenizer.decode([int(tok_id)], clean_up_tokenization_spaces=False),
                    "logprob": float(lp),
                    "nll": float(nll),
                    "probability": float(prob),
                    "token_perplexity": float(tok_ppl),
                }
                if offsets is not None and global_idx < len(offsets):
                    row["char_start"] = int(offsets[global_idx][0])
                    row["char_end"] = int(offsets[global_idx][1])
                token_rows.append(row)

            total_nll += float(sum(nlls))
            total_scored += len(nlls)

        prev_end = end
        if end >= seq_len:
            break

    mean_nll = total_nll / total_scored if total_scored else None
    ppl = math.exp(min(mean_nll, 700.0)) if mean_nll is not None else None

    return {
        "num_tokens": seq_len,
        "num_scored_tokens": total_scored,
        "total_nll": total_nll if total_scored else None,
        "mean_nll": mean_nll,
        "perplexity": ppl,
        "token_results": token_rows,
    }


def count_records(source: Source) -> int:
    return sum(1 for _ in iter_jsonl(source))


def inspect_schema(source: Source) -> Dict[str, Any]:
    first = next(iter_jsonl(source))
    text_key, _ = first_present(first, TEXT_FIELDS)
    label_key, _ = first_present(first, LABEL_FIELDS)
    id_key, _ = first_present(first, ID_FIELDS)
    return {
        "record_keys": list(first.keys()),
        "text_key": text_key,
        "label_key": label_key,
        "id_key": id_key,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--input-root",
        type=Path,
        required=True,
        help="Directory containing the existing benchmark/SaMIA ZIPs or JSONL files.",
    )
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--model", default="EleutherAI/pythia-6.9b")
    p.add_argument(
        "--revision",
        default=None,
        help="Optional HF revision/checkpoint. Omit for the final Pythia-6.9B checkpoint.",
    )
    p.add_argument("--dtype", choices=["auto", "fp16", "bf16", "fp32"], default="auto")
    p.add_argument(
        "--device-map",
        default="auto",
        help='HF device_map, normally "auto". Use --device-map none with --device cuda:0 for one GPU.',
    )
    p.add_argument("--device", default=None, help="e.g. cuda:0; used only with --device-map none.")
    p.add_argument(
        "--max-context",
        type=int,
        default=None,
        help="Override model context length. Default: model.config.max_position_embeddings.",
    )
    p.add_argument(
        "--stride",
        type=int,
        default=None,
        help="Sliding-window stride. Default: half the context length.",
    )
    p.add_argument(
        "--domains",
        nargs="*",
        default=None,
        help="Optional subset of canonical domain names.",
    )
    p.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Debug only: process at most N records per domain.",
    )
    p.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing per-domain outputs. Otherwise completed output is skipped.",
    )
    p.add_argument(
        "--resume",
        action="store_true",
        help="Resume an incomplete JSONL by skipping the number of already-written rows.",
    )
    args = p.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    sources = discover_sources(args.input_root)
    requested = set(args.domains or CANONICAL_DOMAINS)
    missing = [d for d in requested if d not in sources]
    if missing:
        print("ERROR: missing domains:", ", ".join(missing), file=sys.stderr)
        print("Discovered:", ", ".join(sorted(sources)), file=sys.stderr)
        sys.exit(2)

    selected = {d: sources[d] for d in CANONICAL_DOMAINS if d in requested}

    # Inspect before model load, so format mistakes fail fast.
    schema_report = {}
    for domain, source in selected.items():
        schema = inspect_schema(source)
        n = count_records(source)
        schema["num_records"] = n
        schema["source_path"] = str(source.path)
        schema["source_kind"] = source.kind
        schema["inner_path"] = source.inner_path
        schema_report[domain] = schema
        if schema["text_key"] is None or schema["label_key"] is None:
            raise RuntimeError(
                f"{domain}: could not detect text/label fields. Schema={schema}"
            )

    print("Discovered benchmark inputs:")
    for d, s in selected.items():
        sr = schema_report[d]
        print(
            f"  {d:18s} n={sr['num_records']:4d} "
            f"text={sr['text_key']!r} label={sr['label_key']!r} id={sr['id_key']!r}"
        )

    dtype = choose_dtype(args.dtype)
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)

    load_kwargs = dict(
        revision=args.revision,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
    )
    if args.device_map.lower() != "none":
        load_kwargs["device_map"] = args.device_map

    model = AutoModelForCausalLM.from_pretrained(args.model, **load_kwargs)
    if args.device_map.lower() == "none":
        device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        model = model.to(device)
    model.eval()

    config_ctx = getattr(model.config, "max_position_embeddings", None)
    if config_ctx is None:
        config_ctx = getattr(model.config, "n_positions", 2048)
    max_context = args.max_context or int(config_ctx)
    stride = args.stride or max(1, max_context // 2)
    if stride > max_context:
        raise ValueError("--stride must be <= --max-context/model context length")

    manifest = {
        "model": args.model,
        "revision": args.revision,
        "dtype": str(dtype),
        "max_context": max_context,
        "stride": stride,
        "label_semantics": {"0": "nonmember", "1": "member"},
        "domains": schema_report,
        "output_schema_version": 1,
        "notes": [
            "Teacher-forced true target-model likelihood; not a black-box attack score.",
            "The first token in each passage is unscored because there is no prior passage context.",
            "Long passages are scored with overlapping windows; each target token contributes once.",
            "If source records lack IDs, stable IDs are generated from domain and source row index.",
        ],
    }
    (args.output_dir / "ppl_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    combined_path = args.output_dir / "ALL_DOMAINS_true_ppl.jsonl"
    combined_mode = "a" if args.resume and combined_path.exists() else "w"

    with combined_path.open(combined_mode, encoding="utf-8") as combined_f:
        for domain, source in selected.items():
            out_path = args.output_dir / f"{domain}_true_ppl.jsonl"

            already = 0
            if out_path.exists():
                if args.resume:
                    with out_path.open("r", encoding="utf-8") as f:
                        already = sum(1 for line in f if line.strip())
                elif not args.overwrite:
                    print(f"SKIP {domain}: {out_path} already exists")
                    continue

            mode = "a" if args.resume and already else "w"
            total = schema_report[domain]["num_records"]
            if args.limit is not None:
                total = min(total, args.limit)

            with out_path.open(mode, encoding="utf-8") as out_f:
                iterator = iter_jsonl(source)
                for source_index, obj in enumerate(
                    tqdm(iterator, total=schema_report[domain]["num_records"], desc=domain)
                ):
                    if source_index < already:
                        continue
                    if args.limit is not None and source_index >= args.limit:
                        break

                    text_key, text = first_present(obj, TEXT_FIELDS)
                    label_key, label_raw = first_present(obj, LABEL_FIELDS)
                    id_key, original_id = first_present(obj, ID_FIELDS)

                    if not isinstance(text, str):
                        raise ValueError(f"{domain} row {source_index}: text is not a string")
                    label = normalize_label(label_raw)

                    if original_id is None:
                        sample_id = f"{domain}:{source_index:06d}"
                    else:
                        sample_id = str(original_id)

                    scored = score_sequence(
                        model=model,
                        tokenizer=tokenizer,
                        text=text,
                        max_context=max_context,
                        stride=stride,
                    )

                    output = {
                        "schema_version": 1,
                        "domain": domain,
                        "sample_id": sample_id,
                        "original_sample_id": original_id,
                        "source_record_index": source_index,
                        "label": label,
                        "text_sha256": text_hash(text),
                        "source_text_field": text_key,
                        "source_label_field": label_key,
                        "source_id_field": id_key,
                        "model": args.model,
                        "revision": args.revision,
                        "max_context": max_context,
                        "stride": stride,
                        **scored,
                    }

                    line = json.dumps(output, ensure_ascii=False, allow_nan=False)
                    out_f.write(line + "\n")
                    out_f.flush()
                    combined_f.write(line + "\n")
                    combined_f.flush()

            print(f"WROTE {out_path}")

    print(f"WROTE {combined_path}")
    print(f"WROTE {args.output_dir / 'ppl_manifest.json'}")


if __name__ == "__main__":
    main()
