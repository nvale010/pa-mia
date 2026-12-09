import argparse
import logging
import torch

from collections import Counter

import transformers

from pamia._internal import SAMPLING_METHODS, ASYNC_SAMPLING_METHODS
from pamia.utils import word_tokenize
from pamia.model import LazyHF, APILLM


logger = logging.getLogger(__name__)

_MAX_NEW_TOKENS = 3  # must match sample_kwargs["max_new_tokens"] below
_CTX_MARGIN = 4      # slack for re-tokenization at word boundaries


def model_context_len(model: LazyHF) -> int:
    """Positional limit of the target (2048 for Pythia)."""
    if model._model is None:
        model._load_model()
    n = getattr(model._model.config, "max_position_embeddings", None)
    if not n:
        tml = getattr(model.tokenizer, "model_max_length", None) or 0
        n = tml if 0 < tml < 1_000_000 else 2048
    return int(n)


def fit_to_context(tokenizer, words, prefix_text: str, ctx: int):
    """Guarantee every generate() call stays inside the model's context.

    Returns (max_words, prefix_text). When prefix + passage already fit this
    is a no-op (max_words=None, prefix unchanged), so results are identical to
    upstream SimMIA. Otherwise:
      * a passage that alone exceeds the window is cut to its longest word
        prefix that fits (applied to BOTH passes, so label_results align);
      * the non-member shot prefix is trimmed from the LEFT at a whitespace
        boundary, keeping the text adjacent to the target passage.
    """
    limit = ctx - _MAX_NEW_TOKENS - _CTX_MARGIN

    def n_tok(s: str) -> int:
        return len(tokenizer(s)["input_ids"])

    max_words = None
    if n_tok("".join(words)) > limit:
        lo, hi = 1, len(words)  # largest n with n_tok(words[:n]) <= limit
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if n_tok("".join(words[:mid])) <= limit:
                lo = mid
            else:
                hi = mid - 1
        max_words = lo
    doc = "".join(words[:max_words])

    if prefix_text and n_tok(prefix_text + doc) > limit:
        cuts = [i for i in range(1, len(prefix_text))
                if prefix_text[i - 1].isspace() and not prefix_text[i].isspace()]
        cuts.append(len(prefix_text))  # last resort: drop prefix entirely
        lo, hi = 0, len(cuts) - 1  # smallest cut that fits
        while lo < hi:
            mid = (lo + hi) // 2
            if n_tok(prefix_text[cuts[mid]:] + doc) <= limit:
                hi = mid
            else:
                lo = mid + 1
        prefix_text = prefix_text[cuts[lo]:]
    return max_words, prefix_text


@SAMPLING_METHODS.register("relative_word_by_word")
def relative_word_by_word_hf(
    rank: int,
    args: argparse.Namespace,
    model: LazyHF,
    instance: dict,
) -> dict:
    ctx = model_context_len(model)
    words = word_tokenize(instance["input"])
    orig_prefix = instance["prefix"]
    if getattr(args, "context_guard", False):
        max_words, prefix_text = fit_to_context(model.tokenizer, words, orig_prefix, ctx)
    else:  # default: byte-identical to upstream SimMIA (may run past ctx)
        max_words, prefix_text = None, orig_prefix
    trim = {
        "context_len": ctx,
        "passage_words_kept": len(words) if max_words is None else max_words,
        "passage_words_total": len(words),
        "prefix_chars_dropped": len(orig_prefix) - len(prefix_text),
    }
    if max_words is not None or prefix_text != orig_prefix:
        logger.warning(
            "[context guard] prefix+passage exceeded %d tokens; dropped %d prefix "
            "chars, kept %d/%d passage words",
            ctx, trim["prefix_chars_dropped"],
            trim["passage_words_kept"], trim["passage_words_total"],
        )

    results = word_by_word_hf(
        rank=rank,
        args=args,
        model=model,
        instance=instance,
        max_words=max_words,
    )
    prefix_results = word_by_word_hf(
        rank=rank,
        args=args,
        model=model,
        instance=instance,
        prefix_text=prefix_text,
        max_words=max_words,
    )

    return {
        **instance,
        "label_results": results["label_results"],
        "sample_results": results["sample_results"],
        "prefix_sample_results": prefix_results["sample_results"],
        "context_trim": trim,
    }


@SAMPLING_METHODS.register("word_by_word")
def word_by_word_hf(
    rank: int,
    args: argparse.Namespace,
    model: LazyHF,
    instance: dict,
    prefix_text: str = "",
    max_words: int = None,
) -> dict:
    device = f"cuda:{rank}"
    text = instance["input"]

    num_samples = args.num_samples

    sample_results = []
    label_results = []
    with torch.inference_mode():
        past_key_values = transformers.DynamicCache()
        sample_kwargs = {
            "max_new_tokens": _MAX_NEW_TOKENS,
            "pad_token_id": model.tokenizer.eos_token_id,
            "output_scores": True,
            "return_dict_in_generate": True,
            "do_sample": True,
            "top_k": args.top_k,
            "use_cache": True,
            "past_key_values": past_key_values,
        }

        words = word_tokenize(text)
        if max_words is not None:
            words = words[:max_words]
        prefix = prefix_text + words[0]
        prefix_tokens = model.tokenizer(prefix, return_tensors="pt")
        for word in words[1:]:
            batch_size = word_by_word_hf.__dict__.get("batch_size", num_samples)
            sample_texts = []
            while len(sample_texts) < num_samples:
                try:
                    sample_generation = model.lazy_generate(
                        input_ids=prefix_tokens["input_ids"].to(device),
                        attention_mask=prefix_tokens["attention_mask"].to(device),
                        num_return_sequences=batch_size,
                        **sample_kwargs,
                    )
                    _sample_texts = model.tokenizer.batch_decode(
                        sample_generation.sequences[
                            :, prefix_tokens["input_ids"].shape[1] :
                        ],
                        skip_special_tokens=True,
                    )
                    sample_texts.extend(_sample_texts)
                    past_key_values.crop(
                        max(prefix_tokens["input_ids"].shape[1] - 1, 0)
                    )
                except RuntimeError as e:
                    if "CUDA out of memory." in str(e):
                        logger.info(
                            f"[{device}] Reducing batch_size=[{batch_size} -> {batch_size // 2}]"
                        )
                        batch_size = batch_size // 2
                        if batch_size < 1:
                            raise RuntimeError(
                                "CUDA out of memory, while batch_size reaches 0."
                            )
                        past_key_values.crop(
                            max(prefix_tokens["input_ids"].shape[1] - 1, 0)
                        )
                        past_key_values.batch_select_indices([0])
                        past_key_values.batch_repeat_interleave(batch_size)
                        word_by_word_hf.__dict__["batch_size"] = batch_size
                    else:
                        # sometimes OOM may cause other exceptions, try lower `batch_size` manually in these cases
                        # e.g., "RuntimeError: Key and Value must have the same sequence length"
                        raise e
            sample_texts = sample_texts[:num_samples]

            # update prefix & cache
            prefix += word
            new_prefix_tokens = model.tokenizer(prefix, return_tensors="pt")

            valid_cache_len = 0
            for i in range(prefix_tokens["input_ids"].shape[1]):
                if (
                    prefix_tokens["input_ids"][0, i]
                    == new_prefix_tokens["input_ids"][0, i]
                ):
                    valid_cache_len += 1
                else:
                    break
            past_key_values.crop(max(valid_cache_len - 1, 0))

            prefix_tokens = new_prefix_tokens

            # save statistics
            label_results.append(word)
            sample_results.append(Counter(sample_texts).most_common())

    return {
        **instance,
        "label_results": label_results,
        "sample_results": sample_results,
    }


@ASYNC_SAMPLING_METHODS.register("relative_word_by_word")
async def relative_word_by_word_api(
    rank: int,
    args: argparse.Namespace,
    model: APILLM,
    instance: dict,
) -> dict:
    results = await word_by_word_api(
        rank=rank,
        args=args,
        model=model,
        instance=instance,
    )
    prefix_results = await word_by_word_api(
        rank=rank,
        args=args,
        model=model,
        instance=instance,
        prefix_text=instance["prefix"],
    )

    return {
        **instance,
        "label_results": results["label_results"],
        "sample_results": results["sample_results"],
        "prefix_sample_results": prefix_results["sample_results"],
    }


@ASYNC_SAMPLING_METHODS.register("word_by_word")
async def word_by_word_api(
    rank: int,
    args: argparse.Namespace,
    model: APILLM,
    instance: dict,
    prefix_text: str = "",
) -> dict:
    text = instance["input"]

    sample_results = []
    label_results = []
    words = word_tokenize(text)
    prefix = prefix_text + words[0]

    num_returns = 5
    num_samples = args.num_samples
    for word in words[1:]:
        sample_texts = []
        while len(sample_texts) < num_samples:
            results = await model.async_generate(
                system_prompt="Return ONLY the single next token from the text. It can be punctuation or one whole word. No spaces, no quotes, no extra text.",
                user_message=f'Text so far: "{prefix}"',
                num_returns=num_returns,
            )
            sample_texts.extend(results)
        prefix += word
        label_results.append(word)
        sample_results.append(Counter(sample_texts[:num_samples]).most_common())
    return {
        **instance,
        "label_results": label_results,
        "sample_results": sample_results,
    }
