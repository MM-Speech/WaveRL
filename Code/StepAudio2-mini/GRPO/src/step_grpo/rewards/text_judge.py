"""Frozen local Qwen3.8 judge in its own package environment and Ray GPU actor."""
from collections import OrderedDict
import hashlib
import json
import time

from step_grpo.rewards.text_reward import (RUBRIC_SHA256, SCORE_VALUES, METHOD, grading_messages,
                          resolve_judgment, validate_text_reward_config)


class QwenTextJudge:
    def __init__(self, config):
        validate_text_reward_config(config)
        self.cfg = config["text_reward"]
        import torch
        import transformers
        from transformers import AutoModelForImageTextToText, AutoTokenizer

        self.torch = torch
        if transformers.__version__ != self.cfg["transformers_version"]:
            raise RuntimeError("Qwen3.8 judge package version differs from the pinned configuration")
        torch.set_num_threads(1)
        torch.cuda.set_device(0)
        torch.cuda.set_per_process_memory_fraction(self.cfg.get("memory_fraction", .90), 0)
        self.tokenizer = AutoTokenizer.from_pretrained(self.cfg["model"], local_files_only=True)
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        self.model = AutoModelForImageTextToText.from_pretrained(
            self.cfg["model"], dtype=torch.bfloat16, device_map="cuda:0",
            attn_implementation="sdpa", local_files_only=True,
        ).eval().requires_grad_(False)
        self.cache = OrderedDict()
        self.calls = 0
        self.cache_hits = 0
        self.runtime = dict(model=self.cfg["model"], revision=self.cfg["revision"],
                            transformers=transformers.__version__, torch=torch.__version__,
                            torch_file=torch.__file__, numpy_version=__import__("numpy").__version__,
                            rubric_sha256=RUBRIC_SHA256,
                            dtype="bfloat16", method=METHOD, score_values=list(SCORE_VALUES),
                            max_output_tokens=self.cfg["max_output_tokens"],
                            failure_policy=self.cfg["failure_policy"],
                            enable_thinking=False, device_total_gib=torch.cuda.get_device_properties(0).total_memory / 1024**3,
                            allocated_gib=torch.cuda.memory_allocated() / 1024**3)

    def _key(self, question, answer):
        return hashlib.sha256(json.dumps([self.cfg["revision"], RUBRIC_SHA256, question, answer], ensure_ascii=False).encode()).hexdigest()

    def _score_batch(self, items):
        torch = self.torch
        prompts = [self.tokenizer.apply_chat_template(
            grading_messages(question, answer), tokenize=False, add_generation_prompt=True,
            enable_thinking=False, preserve_thinking=False,
        ) for question, answer in items]
        encoded = self.tokenizer(prompts, return_tensors="pt", padding=True, truncation=False)
        if encoded.input_ids.shape[1] + self.cfg["max_output_tokens"] > self.cfg["max_input_tokens"]:
            raise ValueError("Text-judge context limit exceeded; refusing silent truncation")
        encoded = {k: v.to("cuda:0") for k, v in encoded.items()}
        with torch.inference_mode():
            output = self.model.generate(**encoded, do_sample=False, use_cache=True,
                max_new_tokens=self.cfg["max_output_tokens"], pad_token_id=self.tokenizer.pad_token_id)
        continuations = output[:, encoded['input_ids'].shape[1]:].cpu()
        eos = self.model.generation_config.eos_token_id
        eos_ids = set(eos if isinstance(eos, list) else [eos])
        responses = self.tokenizer.batch_decode(continuations, skip_special_tokens=True)
        results = []
        for i, (response, tokens) in enumerate(zip(responses, continuations)):
            ids = tokens.tolist()
            endings = [j for j, token in enumerate(ids) if token in eos_ids]
            parsed = resolve_judgment(response, output_truncated=not endings)
            results.append(dict(**parsed,
                                input_tokens=int(encoded['attention_mask'][i].sum()),
                                output_tokens=endings[0] + 1 if endings else len(ids)))
        self.calls += len(items)
        return results

    def score_many(self, candidates):
        started = time.monotonic()
        identities = [(r["rank"], r["candidate"]) for r in candidates]
        if len(set(identities)) != len(identities):
            raise ValueError("Duplicate candidates passed to text judge")
        pending = OrderedDict()
        keys = {}
        hits = {}
        for identity, row in zip(identities, candidates):
            if not row["valid"]:
                continue
            question, answer = row["instruction_text"], row["text"]
            grading_messages(question, answer)  # Validate without silently replacing data.
            key = self._key(question, answer)
            keys[identity] = key
            hits[identity] = key in self.cache or key in pending
            if key in self.cache:
                self.cache.move_to_end(key);self.cache_hits += 1
            else:
                pending.setdefault(key, (question, answer))
        pending_items = list(pending.items())
        current = {}
        for start in range(0, len(pending_items), self.cfg["batch_size"]):
            batch = pending_items[start:start+self.cfg["batch_size"]]
            results = self._score_batch([item for key, item in batch])
            for (key, _), result in zip(batch, results):
                current[key] = result;self.cache[key] = result
        # Retain the current microbatch even if cache eviction occurs.
        current.update({key: self.cache[key] for key in keys.values() if key in self.cache})
        while len(self.cache) > self.cfg.get("cache_size", 4096):
            self.cache.popitem(last=False)
        elapsed = time.monotonic() - started
        output = []
        for identity, row in zip(identities, candidates):
            base = dict(rank=identity[0], candidate=identity[1])
            if not row["valid"]:
                output.append(dict(base, status="skipped_invalid"));continue
            result = current[keys[identity]]
            output.append(dict(base, **result, cache_hit=hits[identity],
                               seconds=elapsed / max(1, len(candidates))))
        return output

    def begin_speculative(self, candidates):
        """Start on generated text while acoustic validity is still being computed.

        Preserve the original ordering/batch composition and cache. If acoustic
        validity differs, discard speculation and rerun the exact old input.
        In particular, errors from acoustically invalid samples cannot abort a run.
        """
        if getattr(self, '_speculation', None) is not None:
            raise RuntimeError('A text scoring microbatch is still pending')
        rows = [dict(r, valid=bool(r['text'].strip()) and r['duration'] >= .3) for r in candidates]
        pending = dict(cache=self.cache.copy(), calls=self.calls, cache_hits=self.cache_hits,
                       identities=[(r['rank'],r['candidate']) for r in rows],
                       validity=[r['valid'] for r in rows])
        self._speculation = pending
        started = time.monotonic()
        try:
            pending['judgments'] = self.score_many(rows)
        except Exception as exc:
            pending['error'] = f'{type(exc).__name__}: {exc}'
        pending['seconds'] = time.monotonic()-started
        return dict(prepared=True)

    def finish_speculative(self, candidates):
        pending = getattr(self, '_speculation', None)
        if pending is None:
            raise RuntimeError('No speculative text scoring is pending')
        try:
            if [(r['rank'],r['candidate']) for r in candidates] != pending['identities']:
                raise ValueError('Speculative text candidate order or identity changed')
            reused = [bool(r['valid']) for r in candidates] == pending['validity']
            if reused:
                if 'error' in pending:
                    raise RuntimeError(pending['error'])
                judgments = pending['judgments']
                seconds = pending['seconds']
            else:
                self.cache = pending['cache']
                self.calls, self.cache_hits = pending['calls'], pending['cache_hits']
                started = time.monotonic()
                judgments = self.score_many(candidates)
                seconds = pending['seconds'] + time.monotonic()-started
            return dict(judgments=judgments, compute_seconds=seconds,
                        speculation_reused=reused, speculative_seconds=pending['seconds'])
        finally:
            self._speculation = None
