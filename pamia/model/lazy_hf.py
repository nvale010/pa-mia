# import torch

# from transformers import AutoTokenizer, AutoModelForCausalLM

# from .base_model import BaseLLM


# class LazyHF(BaseLLM):
#     """
#     This Huggingface LLM wrapper allows one to load the model when it is actually called.
#     """

#     def __init__(self, model_name_or_path: str, rank: int, **kwargs):
#         super().__init__()
#         self.model_name_or_path = model_name_or_path
#         self.rank = rank

#         self._model = None
#         self._tokenizer = None

#     def lazy_generate(self, *args, **kwargs):
#         if self._model is None:
#             self._load_model()
#         return self._model.generate(*args, **kwargs)

#     def _load_model(self):
#         device = "cpu" if not torch.cuda.is_available() else f"cuda:{self.rank}"
#         if "pythia-160m" in self.model_name_or_path:
#             self._model = AutoModelForCausalLM.from_pretrained(
#                 self.model_name_or_path,
#                 return_dict=True,
#                 trust_remote_code=True,
#                 torch_dtype=torch.float32,
#                 device_map=device,
#             )
#         else:
#             self._model = AutoModelForCausalLM.from_pretrained(
#                 self.model_name_or_path,
#                 return_dict=True,
#                 torch_dtype=torch.bfloat16,
#                 device_map=device,
#             )

#         self._model.eval()

#     @property
#     def tokenizer(self):
#         if self._tokenizer is None:
#             self._tokenizer = AutoTokenizer.from_pretrained(self.model_name_or_path)
#         return self._tokenizer
import asyncio

import torch

from transformers import AutoTokenizer, AutoModelForCausalLM

from .base_model import BaseLLM


class LazyHF(BaseLLM):
    """
    This Huggingface LLM wrapper allows one to load the model when it is actually called.
    """

    def __init__(self, model_name_or_path: str, rank: int, **kwargs):
        super().__init__()
        self.model_name_or_path = model_name_or_path
        self.rank = rank

        self._model = None
        self._tokenizer = None

    def lazy_generate(self, *args, **kwargs):
        if self._model is None:
            self._load_model()
        return self._model.generate(*args, **kwargs)

    def _load_model(self):
        device = "cpu" if not torch.cuda.is_available() else f"cuda:{self.rank}"

        if "pythia-160m" in self.model_name_or_path:
            self._model = AutoModelForCausalLM.from_pretrained(
                self.model_name_or_path,
                return_dict=True,
                trust_remote_code=True,
                torch_dtype=torch.float32,
                device_map=device,
            )
        else:
            self._model = AutoModelForCausalLM.from_pretrained(
                self.model_name_or_path,
                return_dict=True,
                torch_dtype=torch.bfloat16,
                device_map=device,
            )

        self._model.eval()

    @property
    def tokenizer(self):
        if self._tokenizer is None:
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name_or_path)
            if self._tokenizer.pad_token is None:
                self._tokenizer.pad_token = self._tokenizer.eos_token
        return self._tokenizer

    # ------------------------------------------------------------------
    # API-compatible adapter for the adaptive MIA probes.
    # The probes expect model.async_generate(system_prompt, user_message,
    # num_returns, temperature, max_output_tokens) matching the API wrappers
    # used by API models. For a decoder-only base model like
    # Pythia we concatenate the system prompt and user message into one
    # text prompt, run PyTorch generation, and decode continuations only.
    # ------------------------------------------------------------------
    async def async_generate(
        self,
        system_prompt: str = "",
        user_message: str = "",
        num_returns: int = 1,
        temperature: float = 1.0,
        max_output_tokens: int = 64,
        **kwargs,
    ):
        """
        Returns a list of `num_returns` generated continuations (strings) for
        a single prompt built from system_prompt + user_message.
        """
        if self._model is None:
            self._load_model()

        # Format as a single prompt. For base decoder models with no chat
        # template, wrap the system instruction lightly.
        if system_prompt:
            prompt = f"{system_prompt}\n\n{user_message}"
        else:
            prompt = user_message

        tokenizer = self.tokenizer

        # Tokenize input, then LEFT-truncate to leave room for output. Right
        # truncation (the tokenizer default) would cut the end of the prompt,
        # i.e. the exact site the continuation is supposed to follow.
        ctx = getattr(self._model.config, "max_position_embeddings", None) or 2048
        max_context = int(ctx) - max_output_tokens - 1
        inputs = tokenizer(prompt, return_tensors="pt")
        if inputs["input_ids"].shape[1] > max_context:
            inputs = {k: v[:, -max_context:] for k, v in inputs.items()}
        device = next(self._model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}
        input_len = inputs["input_ids"].shape[1]

        # Sampling knobs — clamp temperature since HF requires > 0 for sampling
        do_sample = temperature > 0.0
        gen_kwargs = {
            "max_new_tokens": max_output_tokens,
            "num_return_sequences": num_returns,
            "do_sample": do_sample,
            "pad_token_id": tokenizer.pad_token_id,
        }
        if do_sample:
            gen_kwargs["temperature"] = max(temperature, 1e-3)
            gen_kwargs["top_k"] = kwargs.get("top_k", 50)

        # Run generation in a threadpool so we do not block the async loop
        loop = asyncio.get_event_loop()

        def _run():
            with torch.inference_mode():
                return self._model.generate(**inputs, **gen_kwargs)

        output_ids = await loop.run_in_executor(None, _run)

        # Decode only the newly generated tokens, not the prompt
        completions = []
        for row in output_ids:
            new_tokens = row[input_len:]
            text = tokenizer.decode(new_tokens, skip_special_tokens=True)
            completions.append(text)
        return completions