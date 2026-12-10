"""Language-model backends (API and local) for the synthesis stages."""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass


@dataclass
class LLMResponse:
    text: str
    model: str


class LLM:
    def complete(
        self,
        system: str | None,
        user: str,
        temperature: float,
        max_tokens: int
    ) -> LLMResponse:
        raise NotImplementedError

    @property
    def name(self) -> str:
        raise NotImplementedError


class OpenAICompatible(LLM):
    def __init__(
        self,
        model: str,
        base_url: str | None = None,
        api_key: str | None = None
    ):
        self.model = model
        self.base_url = (
            base_url or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1"
        ).rstrip("/")
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY")
        if not self.api_key:
            raise RuntimeError("No API key. Set OPENAI_API_KEY.")

    @property
    def name(self) -> str:
        return self.model

    def _reasoning_model(self) -> bool:
        """GPT-5 and later reject temperature and take a completion-token cap."""
        name = self.model.lower().split("/")[-1]
        return name.startswith(("gpt-5", "gpt-6", "o1", "o3", "o4"))

    def complete(
        self,
        system: str | None,
        user: str,
        temperature: float,
        max_tokens: int
    ) -> LLMResponse:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": user})
        payload = {"model": self.model, "messages": messages}
        if self._reasoning_model():
            payload["max_completion_tokens"] = max_tokens
            payload["reasoning_effort"] = "low"
        else:
            payload["temperature"] = temperature
            payload["max_tokens"] = max_tokens
        body = json.dumps(payload).encode()
        delay = 2.0
        last_error: Exception | None = None
        for _attempt in range(5):
            request = urllib.request.Request(
                self.base_url + "/chat/completions",
                data=body,
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                method="POST",
            )
            try:
                with urllib.request.urlopen(request, timeout=300) as response:
                    payload = json.loads(response.read().decode())
                message = payload["choices"][0]["message"]
                text = message.get("content") or ""
                if isinstance(text, list):
                    text = "".join(
                        part.get("text", "") if isinstance(part, dict) else str(part)
                        for part in text
                    )
                return LLMResponse(text=text, model=self.model)
            except urllib.error.HTTPError as error:
                detail = error.read().decode(errors="replace")[:500]
                last_error = RuntimeError(f"HTTP {error.code}: {detail}")
                if error.code not in (408, 409, 429, 500, 502, 503):
                    raise last_error from error
            except (urllib.error.URLError, TimeoutError) as error:
                last_error = error
            time.sleep(delay)
            delay = min(delay * 2, 30)
        raise RuntimeError(f"LLM request failed: {last_error}")


class TransformersLLM(LLM):
    def __init__(self, model: str):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_name = model
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        kwargs = {"device_map": "auto" if torch.cuda.is_available() else None}
        kwargs["dtype"] = "auto" if torch.cuda.is_available() else torch.float32
        if torch.cuda.is_available() and torch.cuda.device_count() > 1:
            reserve = 8 * 1024**3
            kwargs["max_memory"] = {
                index: max(torch.cuda.get_device_properties(index).total_memory - reserve, reserve)
                for index in range(torch.cuda.device_count())
            }
        self.model = AutoModelForCausalLM.from_pretrained(model, **kwargs)
        self.model.eval()
        device_map = getattr(self.model, "hf_device_map", None)
        if device_map:
            used = sorted({str(device) for device in device_map.values()})
            print(f"sharded across {used}", flush=True)
            if any(device in {"cpu", "disk"} for device in used):
                raise RuntimeError(f"weights spilled off GPU: {used}")

    @property
    def name(self) -> str:
        return self.model_name

    def complete(
        self,
        system: str | None,
        user: str,
        temperature: float,
        max_tokens: int
    ) -> LLMResponse:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": user})
        if hasattr(self.tokenizer, "apply_chat_template"):
            prompt = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        else:
            prompt = (system + "\n\n" if system else "") + user
        device = next(self.model.parameters()).device
        encoded = self.tokenizer(prompt, return_tensors="pt")
        encoded = {key: value.to(device) for key, value in encoded.items()}
        generate_kwargs = {
            "max_new_tokens": max_tokens,
            "do_sample": temperature > 0,
            "pad_token_id": self.tokenizer.pad_token_id,
        }
        if temperature > 0:
            generate_kwargs["temperature"] = temperature
            generate_kwargs["top_p"] = 1.0
        with self.torch.inference_mode():
            output = self.model.generate(**encoded, **generate_kwargs)
        new_tokens = output[0, encoded["input_ids"].shape[-1]:]
        text = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
        return LLMResponse(text=text, model=self.model_name)


def make_llm(backend: str, model: str) -> LLM:
    if backend == "openai":
        return OpenAICompatible(model)
    if backend == "transformers":
        return TransformersLLM(model)
    raise ValueError(f"unknown backend {backend!r} (expected openai or transformers)")
