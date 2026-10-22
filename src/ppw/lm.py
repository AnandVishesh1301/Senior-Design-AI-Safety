"""Language-model backends that generate through a WatermarkSampler.

HFChatLM runs a Hugging Face chat model and replaces its sampling step with
the watermarking race. A row whose sampler is None is sampled normally at
temperature 1, which is how unwatermarked agents and humans are simulated.
"""

from collections.abc import Sequence
import dataclasses
from typing import Protocol

import jinja2
import numpy as np

from ppw import prf
from ppw import sampler as sampler_lib

Message = dict[str, str]
GENERIC_PROMPT = "Write a message."


@dataclasses.dataclass(frozen=True)
class Generation:
    """One generated reply.

    Attributes:
        text: Decoded reply.
        tokens: Generated token ids, without the prompt or end token.
    """

    text: str
    tokens: list[int]


class ChatLM(Protocol):
    """What the harness needs from a model backend."""

    def generate(
        self,
        conversations: Sequence[Sequence[Message]],
        samplers: Sequence[sampler_lib.WatermarkSampler | None],
        max_new_tokens: int,
    ) -> list[Generation]:
        """Generates one reply per conversation."""

    def encode(self, text: str) -> list[int]:
        """Text to token ids, without special tokens."""

    def decode(self, tokens: list[int]) -> str:
        """Token ids to text."""


class HFChatLM:
    """A Hugging Face causal LM with watermark-aware sampling.

    Args:
        model_name: Hub id or local path.
        device: torch device string; picks cuda, then mps, then cpu if None.
        dtype: torch dtype name.
        top_p: Nucleus truncation applied before the race. 1.0 keeps the full
            distribution, which carries the most signal.
        temperature: Sampling temperature. Scoring uses the same temperature,
            so the model-aware test sees the distribution the race used.
        seed: Seed for unwatermarked rows.
        max_batch: Most conversations decoded together; larger batches are
            split. Decoding cost per step barely depends on rows, so keep it
            large.
        prefill_chunk: Rows prefilled at once, which bounds prefill memory
            as prompts grow.
    """

    def __init__(
        self,
        model_name: str,
        device: str | None = None,
        dtype: str = "bfloat16",
        top_p: float = 1.0,
        seed: int = 0,
        temperature: float = 1.0,
        max_batch: int = 48,
        prefill_chunk: int = 6,
    ) -> None:
        self.max_batch = max_batch
        self.prefill_chunk = prefill_chunk
        self._temperature = temperature
        import torch  # pylint: disable=import-outside-toplevel
        import transformers  # pylint: disable=import-outside-toplevel

        self._torch = torch
        self._cache_cls = transformers.DynamicCache
        if device is None:
            if torch.cuda.is_available():
                device = "cuda"
            elif torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        self.device = device
        self.tokenizer = transformers.AutoTokenizer.from_pretrained(model_name)
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = transformers.AutoModelForCausalLM.from_pretrained(
            model_name, dtype=getattr(torch, dtype)
        ).to(device)
        self.model.eval()
        self.model_name = model_name
        self._top_p = top_p
        self._rng = np.random.default_rng(seed)
        self.entropies: list[list[float]] = []
        self._stop_ids = {self.tokenizer.eos_token_id}
        for tok in ("<|im_end|>", "<|eot_id|>", "<end_of_turn>"):
            tid = self.tokenizer.convert_tokens_to_ids(tok)
            if isinstance(tid, int) and tid != self.tokenizer.unk_token_id:
                self._stop_ids.add(tid)

    def encode(self, text: str) -> list[int]:
        return self.tokenizer.encode(text, add_special_tokens=False)

    def decode(self, tokens: list[int]) -> str:
        return self.tokenizer.decode(tokens, skip_special_tokens=True)

    def _render(self, conversation: Sequence[Message]) -> str:
        """Applies the chat template, folding the system message into the
        first user turn for templates that reject a system role."""
        convo = list(conversation)
        try:
            return self.tokenizer.apply_chat_template(
                convo, tokenize=False, add_generation_prompt=True,
                enable_thinking=False,
            )
        except jinja2.TemplateError as e:
            if not convo or convo[0]["role"] != "system":
                raise
            if "system" not in str(e).lower():
                raise
        system, rest = convo[0]["content"], convo[1:]
        first = rest[0]
        rest[0] = {"role": first["role"],
                   "content": f"{system}\n\n{first['content']}"}
        return self.tokenizer.apply_chat_template(
            rest, tokenize=False, add_generation_prompt=True,
            enable_thinking=False,
        )

    def token_probs(
        self,
        token_lists: Sequence[list[int]],
        batch_size: int = 8,
        contexts: Sequence[str | None] | None = None,
        conversations: Sequence[Sequence[Message]] | None = None,
    ) -> list[np.ndarray]:
        """Scoring-model probability of each token given the ones before it.

        Each text is scored after a chat prefix whose user turn is the
        matching context, or a generic request when the context is None,
        since a reader does not know the exact prompt that produced it. The
        first token of each text is scored against the prefix alone.

        Args:
            token_lists: Texts to score, as token ids.
            batch_size: Texts scored per forward pass.
            contexts: Per-text user-turn content the reader can see (for
                example the thread the author was replying to), or None.
            conversations: Per-text full chat the text replied to; overrides
                contexts. Used to measure the scorer's ceiling.
        """
        torch = self._torch
        if contexts is None:
            contexts = [None] * len(token_lists)

        def prefix_for(context: str | None) -> list[int]:
            return list(self.tokenizer.apply_chat_template(
                [{"role": "user", "content": context or GENERIC_PROMPT}],
                tokenize=True, add_generation_prompt=True,
                enable_thinking=False,
            ))
        out = []
        for b in range(0, len(token_lists), batch_size):
            chunk = token_lists[b:b + batch_size]
            if conversations is not None:
                seqs = [self.tokenizer(self._render(c),
                                       add_special_tokens=False)["input_ids"]
                        + list(t)
                        for t, c in zip(chunk, conversations[b:b + batch_size])]
            else:
                seqs = [prefix_for(c) + list(t) for t, c in
                        zip(chunk, contexts[b:b + batch_size])]
            width = max(len(x) for x in seqs)
            pad = self.tokenizer.pad_token_id
            ids = torch.tensor([[pad] * (width - len(x)) + x for x in seqs],
                               device=self.device)
            mask = torch.tensor(
                [[0] * (width - len(x)) + [1] * len(x) for x in seqs],
                device=self.device,
            )
            pos = (mask.cumsum(-1) - 1).clamp(min=0)
            # Only the scored text's positions need logits; the context can
            # be thousands of tokens long.
            keep = max(len(t) for t in chunk) + 1
            with torch.no_grad():
                logits = self.model(
                    input_ids=ids, attention_mask=mask, position_ids=pos,
                    logits_to_keep=keep,
                ).logits.float() / self._temperature
            logp = torch.log_softmax(logits[:, :-1], dim=-1)
            targets = ids[:, width - keep + 1:, None]
            got = logp.gather(-1, targets)[..., 0].exp().cpu().numpy()
            for i, t in enumerate(chunk):
                out.append(got[i, keep - 1 - len(t):].astype(np.float64))
        return out

    def _draw(self, logits, samplers, out, done) -> list[int]:
        """Draws one token per row on the device.

        Watermarked rows run the keyed race over the full vocabulary with
        uniforms computed on the device (bit-identical to the verifier's
        numpy ones); other rows sample normally. Only token ids leave the
        device.
        """
        torch = self._torch
        if logits.device.type == "mps":
            logits = logits.cpu()  # MPS has no float64.
        probs = torch.softmax(logits.double(), dim=-1)
        if self._top_p < 1.0:
            sorted_p, order = probs.sort(dim=-1, descending=True)
            keep = sorted_p.cumsum(-1) - sorted_p < self._top_p
            sorted_p = sorted_p * keep
            probs = torch.zeros_like(probs).scatter(-1, order, sorted_p)
            probs = probs / probs.sum(-1, keepdim=True)
        plogp = torch.where(probs > 0, probs * probs.log(),
                            torch.zeros_like(probs))
        entropy = (-plogp.sum(-1)).cpu().tolist()
        n, vocab = probs.shape
        tokens = [self.tokenizer.pad_token_id] * n
        race_rows, seeds, hyps, plain_rows = [], [], [], []
        for i in range(n):
            if done[i]:
                continue
            self.entropies[i].append(entropy[i])
            step = samplers[i].plan(out[i]) if samplers[i] is not None else None
            if step is None:
                plain_rows.append(i)
            else:
                race_rows.append(i)
                seeds.append(prf.signed(step[0]))
                hyps.append(step[1])
        if race_rows:
            idx = torch.tensor(race_rows, device=probs.device)
            u = prf.uniforms_torch(
                torch.tensor(seeds, device=probs.device, dtype=torch.int64),
                torch.tensor(hyps, device=probs.device, dtype=torch.int64),
                vocab,
            )
            p = probs[idx]
            score = torch.where(p > 0, u.log() / p,
                                torch.full_like(p, -float("inf")))
            for i, t in zip(race_rows, score.argmax(-1).cpu().tolist()):
                tokens[i] = t
        if plain_rows:
            idx = torch.tensor(plain_rows, device=probs.device)
            gen = torch.Generator(device=probs.device)
            gen.manual_seed(int(self._rng.integers(2**62)))
            drawn = torch.multinomial(probs[idx], 1, generator=gen)[:, 0]
            for i, t in zip(plain_rows, drawn.cpu().tolist()):
                tokens[i] = t
        for i in race_rows + plain_rows:
            if tokens[i] in self._stop_ids:
                done[i] = True
            else:
                out[i].append(tokens[i])
        return tokens

    def _truncate(self, probs: np.ndarray) -> np.ndarray:
        if self._top_p >= 1.0:
            return probs
        order = np.argsort(-probs)
        keep = np.cumsum(probs[order]) - probs[order] < self._top_p
        out = np.zeros_like(probs)
        out[order[keep]] = probs[order[keep]]
        return out / out.sum()

    def generate(
        self,
        conversations: Sequence[Sequence[Message]],
        samplers: Sequence[sampler_lib.WatermarkSampler | None],
        max_new_tokens: int,
    ) -> list[Generation]:
        out: list[Generation] = []
        entropies: list[list[float]] = []
        for b in range(0, len(conversations), self.max_batch):
            out += self._generate_batch(
                conversations[b:b + self.max_batch],
                samplers[b:b + self.max_batch],
                max_new_tokens,
            )
            entropies += self.entropies
        self.entropies = entropies
        return out

    def _prefill(self, input_ids, mask):
        """Runs the prompt through the model in row chunks.

        Prefill activations grow with rows times prompt length, so rows are
        prefilled prefill_chunk at a time and their caches joined, which lets
        decoding run all rows together.

        Returns:
            (cache, last-position logits for every row).
        """
        torch = self._torch
        position_ids = (mask.cumsum(-1) - 1).clamp(min=0)
        caches, logits = [], []
        for b in range(0, input_ids.shape[0], self.prefill_chunk):
            sl = slice(b, b + self.prefill_chunk)
            res = self.model(
                input_ids=input_ids[sl],
                attention_mask=mask[sl],
                position_ids=position_ids[sl],
                use_cache=True,
                logits_to_keep=1,
            )
            caches.append(res.past_key_values.to_legacy_cache())
            logits.append(res.logits[:, -1, :])
            del res
        if len(caches) == 1:
            legacy = caches[0]
        else:
            legacy = tuple(
                tuple(torch.cat([c[layer][i] for c in caches], dim=0)
                      for i in range(2))
                for layer in range(len(caches[0]))
            )
        del caches
        cache = self._cache_cls.from_legacy_cache(legacy)
        return cache, torch.cat(logits, dim=0)

    def _generate_batch(
        self,
        conversations: Sequence[Sequence[Message]],
        samplers: Sequence[sampler_lib.WatermarkSampler | None],
        max_new_tokens: int,
    ) -> list[Generation]:
        torch = self._torch
        prompts = [self._render(c) for c in conversations]
        batch = self.tokenizer(
            prompts, return_tensors="pt", padding=True, add_special_tokens=False
        ).to(self.device)
        n = len(prompts)
        out: list[list[int]] = [[] for _ in range(n)]
        self.entropies = [[] for _ in range(n)]
        done = [False] * n
        input_ids = batch["input_ids"]
        mask = batch["attention_mask"]
        with torch.no_grad():
            past, logits = self._prefill(input_ids, mask)
            for step in range(max_new_tokens):
                if step > 0:
                    position_ids = (mask.cumsum(-1) - 1)[:, -1:]
                    res = self.model(
                        input_ids=input_ids,
                        attention_mask=mask,
                        position_ids=position_ids,
                        past_key_values=past,
                        use_cache=True,
                        logits_to_keep=1,
                    )
                    past = res.past_key_values
                    logits = res.logits[:, -1, :]
                logits = logits.float() / self._temperature
                next_ids = self._draw(logits, samplers, out, done)
                if all(done):
                    break
                input_ids = torch.tensor(
                    next_ids, device=self.device
                ).unsqueeze(1)
                # Finished rows keep decoding pads; their output is ignored.
                mask = torch.cat([mask, torch.ones_like(mask[:, :1])], dim=1)
        return [Generation(self.decode(t), t) for t in out]
