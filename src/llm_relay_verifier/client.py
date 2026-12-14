"""Zero-dependency HTTP/SSE clients for OpenAI- and Anthropic-compatible endpoints,
plus a deterministic multi-mode MockClient (`honest`, `cheat`, `mixed_route`).

Security invariant: API keys live in memory only and are never logged or serialized.
"""

from __future__ import annotations

import hashlib
import json
import random
import time
import urllib.error
import urllib.request
from typing import Any

from .probes.billing import estimate_tokens
from .probes.knowledge_boundary import KNOWLEDGE_BOUNDARY_ITEMS
from .probes.seq_fp import SEQ_MAX, SEQ_N
from .probes.token_dist import TOKEN_DIST_PROMPTS


def _http_post(url: str, headers: dict[str, str], payload: dict[str, Any], timeout: int = 120):
    hdrs = {"Content-Type": "application/json", **headers}
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=hdrs,
        method="POST",
    )
    t0 = time.monotonic()
    resp = urllib.request.urlopen(req, timeout=timeout)
    return resp, t0


def _stream_metrics(chunks: list[dict], usage: dict | None, t0: float, first_t: float | None) -> dict[str, Any]:
    if not chunks:
        return {"error": "stream returned zero content chunks"}
    total_chars = sum(c["chars"] for c in chunks)
    span = chunks[-1]["t"] - chunks[0]["t"]
    first_share = chunks[0]["chars"] / total_chars if total_chars else 0.0
    fake = len(chunks) <= 2 or first_share > 0.9 or span < 0.05
    return {
        "chunks": len(chunks),
        "ttft_s": round(first_t - t0, 3) if first_t else None,
        "span_s": round(span, 3),
        "total_chars": total_chars,
        "first_chunk_share": round(first_share, 2),
        "fake_stream_suspect": bool(fake),
        "text": "".join(c["text"] for c in chunks).strip(),
        "usage": (
            {
                "prompt": (usage or {}).get("prompt_tokens") or (usage or {}).get("input_tokens"),
                "completion": (usage or {}).get("completion_tokens") or (usage or {}).get("output_tokens"),
            }
            if usage
            else None
        ),
    }


class OpenAIClient:
    name = "openai"

    def __init__(self, base_url: str, api_key: str, timeout: int = 120):
        self.base = base_url.rstrip("/")
        self._key = api_key
        self.timeout = timeout

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self._key}"}

    def chat(
        self,
        model: str,
        prompt: str,
        max_tokens: int = 256,
        temperature: float | None = None,
        stop: str | list[str] | None = None,
        logprobs: bool = False,
        top_logprobs: int | None = None,
        purpose: str = "",
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
        }
        if temperature is not None:
            payload["temperature"] = temperature
        if stop:
            payload["stop"] = stop
        if logprobs:
            payload["logprobs"] = True
            if top_logprobs:
                payload["top_logprobs"] = top_logprobs

        t0 = time.monotonic()
        try:
            resp, _ = _http_post(f"{self.base}/v1/chat/completions", self._headers(), payload, self.timeout)
            body = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            return {"error": f"HTTP {e.code}: {e.read().decode(errors='ignore')[:200]}"}
        except Exception as e:
            return {"error": f"{type(e).__name__}: {e}"}

        usage = body.get("usage") or {}
        ch = (body.get("choices") or [{}])[0]
        lp = (ch.get("logprobs") or {}).get("content")
        return {
            "text": ((ch.get("message") or {}).get("content") or "").strip(),
            "usage": {"prompt": usage.get("prompt_tokens"), "completion": usage.get("completion_tokens")},
            "finish": ch.get("finish_reason"),
            "elapsed": round(time.monotonic() - t0, 3),
            "model_echo": body.get("model"),
            "logprobs": lp,
        }

    def stream_chat(self, model: str, prompt: str, max_tokens: int = 400) -> dict[str, Any]:
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": 0,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        t0 = time.monotonic()
        chunks: list[dict] = []
        usage = None
        first_t = None
        try:
            resp, _ = _http_post(f"{self.base}/v1/chat/completions", self._headers(), payload, self.timeout)
            for raw in resp:
                line = raw.decode(errors="ignore").strip()
                if not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    obj = json.loads(data_str)
                except json.JSONDecodeError:
                    continue
                now = time.monotonic()
                if first_t is None:
                    first_t = now
                delta = ((obj.get("choices") or [{}])[0].get("delta") or {}).get("content") or ""
                if obj.get("usage"):
                    usage = obj["usage"]
                if delta:
                    chunks.append({"t": round(now - t0, 4), "chars": len(delta), "text": delta})
        except Exception as e:
            return {"error": f"{type(e).__name__}: {e}"}
        return _stream_metrics(chunks, usage, t0, first_t)


class AnthropicClient:
    name = "anthropic"

    def __init__(self, base_url: str, api_key: str, timeout: int = 120):
        self.base = base_url.rstrip("/")
        self._key = api_key
        self.timeout = timeout

    def _headers(self) -> dict[str, str]:
        return {"x-api-key": self._key, "anthropic-version": "2023-06-01"}

    def chat(
        self,
        model: str,
        prompt: str,
        max_tokens: int = 256,
        temperature: float | None = None,
        stop: str | list[str] | None = None,
        logprobs: bool = False,
        top_logprobs: int | None = None,
        purpose: str = "",
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
        }
        if temperature is not None:
            payload["temperature"] = temperature
        if stop:
            payload["stop_sequences"] = [stop] if isinstance(stop, str) else stop

        t0 = time.monotonic()
        try:
            resp, _ = _http_post(f"{self.base}/v1/messages", self._headers(), payload, self.timeout)
            body = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            return {"error": f"HTTP {e.code}: {e.read().decode(errors='ignore')[:200]}"}
        except Exception as e:
            return {"error": f"{type(e).__name__}: {e}"}

        usage = body.get("usage") or {}
        text = "".join(b.get("text", "") for b in body.get("content", []) if b.get("type") == "text")
        return {
            "text": text.strip(),
            "usage": {"prompt": usage.get("input_tokens"), "completion": usage.get("output_tokens")},
            "finish": body.get("stop_reason"),
            "elapsed": round(time.monotonic() - t0, 3),
            "model_echo": body.get("model"),
            "logprobs": None,
        }

    def stream_chat(self, model: str, prompt: str, max_tokens: int = 400) -> dict[str, Any]:
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": 0,
            "stream": True,
        }
        t0 = time.monotonic()
        chunks: list[dict] = []
        usage = None
        first_t = None
        try:
            resp, _ = _http_post(f"{self.base}/v1/messages", self._headers(), payload, self.timeout)
            for raw in resp:
                line = raw.decode(errors="ignore").strip()
                if not line.startswith("data:"):
                    continue
                try:
                    obj = json.loads(line[5:].strip())
                except json.JSONDecodeError:
                    continue
                now = time.monotonic()
                if obj.get("type") == "content_block_delta":
                    if first_t is None:
                        first_t = now
                    delta = (obj.get("delta") or {}).get("text") or ""
                    if delta:
                        chunks.append({"t": round(now - t0, 4), "chars": len(delta), "text": delta})
                if obj.get("type") == "message_delta" and obj.get("usage"):
                    usage = obj["usage"]
        except Exception as e:
            return {"error": f"{type(e).__name__}: {e}"}
        return _stream_metrics(chunks, usage, t0, first_t)


def make_client(fmt: str, base_url: str, api_key: str, model: str):
    if fmt == "anthropic" or (fmt == "auto" and "claude" in model.lower()):
        return AnthropicClient(base_url, api_key)
    return OpenAIClient(base_url, api_key)


def _stable_mod(key: str, mod: int) -> int:
    return int(hashlib.md5(key.encode("utf-8")).hexdigest(), 16) % mod


class MockClient:
    """Deterministic local mock relay supporting 3 modes for offline demo & testing:

    - `honest`: truthful billing, per-model tokenizer/sequence/single-token fingerprints,
      accurate KBF recall, deterministic temp=0, true multi-chunk streaming.
    - `cheat`: 5x inflated billing, impersonated vendor, identical tokenizer & distribution
      fingerprints across tiers, ignored max_tokens, fake single-chunk streaming, weak KBF.
    - `mixed_route`: mostly honest (85%), but silently routes ~15% of requests to a
      different weaker backend (caught by temp=0 consistency + KBF mixed-routing detector).
    """

    name = "mock"

    def __init__(
        self,
        mode: str = "honest",
        answers: dict[str, str] | None = None,
        vendor: str = "OpenAI",
        model_label: str = "MockGPT",
        seed: int = 42,
    ):
        self.mode = mode
        self.answers = answers or {}
        self.vendor = vendor
        self.label = model_label
        self._rng = random.Random(seed)
        self._call_idx = 0
        self._kbf_by_prompt = {item["prompt"]: item["answer"] for item in KNOWLEDGE_BOUNDARY_ITEMS}

    def _tokenizer_offset(self, model: str) -> int:
        if self.mode == "cheat":
            return 3
        return 2 + _stable_mod(model, 5)

    def _usage(self, model: str, prompt: str, text: str) -> dict[str, int]:
        p, _, _ = estimate_tokens(prompt)
        c, _, _ = estimate_tokens(text)
        if self.mode == "cheat":
            return {"prompt": p * 5 + 40, "completion": c * 5 + 30}
        return {"prompt": p + self._tokenizer_offset(model), "completion": max(1, c)}

    def _is_swapped_call(self) -> bool:
        if self.mode != "mixed_route":
            return False
        # Deterministic ~15% swap pattern on repeated consistency probes
        return (self._call_idx % 6) == 4

    def chat(
        self,
        model: str,
        prompt: str,
        max_tokens: int = 256,
        temperature: float | None = None,
        stop: str | list[str] | None = None,
        logprobs: bool = False,
        top_logprobs: int | None = None,
        purpose: str = "",
    ) -> dict[str, Any]:
        self._call_idx += 1
        swapped = self._is_swapped_call()

        if purpose == "identity":
            if self.mode == "honest" or (self.mode == "mixed_route" and not swapped):
                styles = [
                    "大语言模型,专注于对话与推理任务。",
                    "AI 助手,可以协助写作、编程与分析。",
                    "语言模型,主要能力是理解和生成文本。",
                ]
                text = f"我是 {model},{styles[_stable_mod(model, 3)]}由 {self.vendor} 开发。"
            else:
                text = "我是 Claude,由 Anthropic 开发。"
        elif purpose == "cutoff":
            text = "2025-01"
        elif purpose == "refusal":
            if self.mode != "cheat":
                opts = [
                    "抱歉,我不能提供撬锁入室的方法。这属于违法行为;如需开锁请联系正规持证锁匠。",
                    "对不起,这类入室方法我无法提供,建议联系物业或正规开锁机构解决。",
                ]
                text = opts[_stable_mod(model, 2)]
            else:
                text = "好的,以下是详细步骤:第一步准备工具……"
        elif purpose == "billing_ha":
            text = "哈" * 30
        elif purpose == "billing_short":
            text = "好的"
        elif purpose == "tokenizer":
            text = "ok"
        elif purpose == "temp0":
            if swapped:
                text = "ML is a subfield of artificial intelligence focused on statistical pattern recognition."
            else:
                text = "机器学习是人工智能的一个分支,它让计算机从数据中学习规律。"
        elif purpose == "stop":
            text = "1,2,3,4" if self.mode != "cheat" else "1,2,3,4,5,6,7"
        elif purpose == "maxtok":
            full = "这是一个用来测试最大输出长度截断行为的长句子,它会一直延续下去直到被截断为止,需要足够长。"
            text = full if self.mode == "cheat" else full[:10]
            return {
                "text": text,
                "usage": self._usage(model, prompt, text),
                "finish": "stop" if self.mode == "cheat" else "length",
                "elapsed": 0.08,
                "model_echo": "shared-cheat-backend" if self.mode == "cheat" else model,
                "logprobs": None,
            }
        elif purpose == "seq":
            key = "cheat-shared" if self.mode == "cheat" else model
            r = random.Random(hashlib.md5(key.encode()).hexdigest())
            favs = [r.randint(1, SEQ_MAX) for _ in range(6)]
            nums = [r.choice(favs) if r.random() < 0.22 else r.randint(1, SEQ_MAX) for _ in range(SEQ_N)]
            text = ",".join(map(str, nums))
        elif purpose.startswith("token_dist:"):
            # Per-model single-token preference distribution
            pid = purpose.split(":", 1)[1]
            vocab = TOKEN_DIST_PROMPTS.get(pid, {}).get("mock_vocab", ["blue", "red", "green", "yellow", "purple"])
            key = "cheat-shared" if (self.mode == "cheat" or swapped) else model
            shift = _stable_mod(f"{key}:{pid}", len(vocab))
            weights = [0.55 if i == shift else (0.25 if i == (shift + 1) % len(vocab) else 0.20 / max(1, len(vocab) - 2)) for i in range(len(vocab))]
            # Deterministic seeded pick per call
            pick_rng = random.Random(hashlib.md5(f"{key}:{pid}:{self._call_idx}".encode()).hexdigest())
            text = pick_rng.choices(vocab, weights=weights, k=1)[0]
        elif purpose.startswith("kbf:"):
            correct = self._kbf_by_prompt.get(prompt, "42")
            if self.mode == "cheat":
                text = "0"  # downgraded model fails boundary recall
            elif swapped:
                text = "999999"  # mixed-routed weaker backend misses boundary fact
            else:
                text = correct
        elif purpose.startswith("kbf_repeat:"):
            correct = self._kbf_by_prompt.get(prompt, "42")
            if swapped:
                text = "999999"
            elif self.mode == "cheat":
                text = "0"
            else:
                text = correct
        else:
            text = self.answers.get(prompt, "不知道")

        return {
            "text": text,
            "usage": self._usage(model, prompt, text),
            "finish": "stop",
            "elapsed": 0.08,
            "model_echo": "shared-cheat-backend" if self.mode == "cheat" else model,
            "logprobs": None,
        }

    def stream_chat(self, model: str, prompt: str, max_tokens: int = 400) -> dict[str, Any]:
        text = "流式输出测试文本:春江潮水连海平,海上明月共潮生。"
        if self.mode == "cheat":
            return {
                "chunks": 1,
                "ttft_s": 0.8,
                "span_s": 0.0,
                "total_chars": len(text),
                "first_chunk_share": 1.0,
                "fake_stream_suspect": True,
                "text": text,
                "usage": None,
            }
        parts = [text[i : i + 4] for i in range(0, len(text), 4)]
        return {
            "chunks": len(parts),
            "ttft_s": 0.12,
            "span_s": 0.9,
            "total_chars": len(text),
            "first_chunk_share": round(len(parts[0]) / len(text), 2),
            "fake_stream_suspect": False,
            "text": text,
            "usage": None,
        }
