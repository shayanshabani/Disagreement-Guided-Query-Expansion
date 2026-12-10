"""Autoregressive generator backed by a Hugging Face chat model.

Default is a small instruct model so the HyDE/query2doc baselines can be
smoke-tested on a laptop; for the real experiments use the AR model matched
to the diffusion model (e.g. Qwen2.5-7B-Instruct vs. Dream-7B, which is
initialised from Qwen2.5-7B) so the AR-vs-diffusion comparison is controlled.
"""

from __future__ import annotations

from dgqe.retrieval.dense import pick_device


class HFCausalGenerator:
    def __init__(self, model_name: str = "Qwen/Qwen2.5-0.5B-Instruct", device: str | None = None,
                 temperature: float = 0.7, seed: int = 13):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.name = model_name.split("/")[-1]
        self.device = pick_device(device)
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.tok.padding_side = "left"
        self.model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float16
                                                          if self.device != "cpu" else torch.float32)
        self.model.to(self.device).eval()
        self.temperature = temperature
        torch.manual_seed(seed)

    def generate(self, prompts: list[str], max_new_tokens: int = 128) -> list[str]:
        import torch

        chats = [self.tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                              add_generation_prompt=True) for p in prompts]
        enc = self.tok(chats, return_tensors="pt", padding=True).to(self.device)
        with torch.no_grad():
            out = self.model.generate(**enc, max_new_tokens=max_new_tokens,
                                      do_sample=self.temperature > 0, temperature=self.temperature,
                                      pad_token_id=self.tok.pad_token_id or self.tok.eos_token_id)
        new = out[:, enc["input_ids"].shape[1]:]
        return [t.strip() for t in self.tok.batch_decode(new, skip_special_tokens=True)]
