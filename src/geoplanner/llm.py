from __future__ import annotations

import http.client
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, TypeVar

from pydantic import BaseModel


T = TypeVar("T", bound=BaseModel)


@dataclass(frozen=True)
class ModelSpec:
    model: str
    reasoning_effort: str


class AgentClient(Protocol):
    def call_json(
        self,
        role: str,
        system_prompt: str,
        payload: dict,
        output_model: type[T],
    ) -> tuple[T, dict]: ...


def normalize_llm_protocol(value: str | None) -> str:
    raw = str(value or "chat_completions").strip().lower().replace("-", "_")
    if raw in {"responses", "responses_api", "response"}:
        return "responses"
    if raw in {"chat", "chat_completion", "chat_completions"}:
        return "chat_completions"
    raise ValueError(f"Unsupported LLM protocol: {value}")


def llm_api_url(base_url: str, protocol: str = "chat_completions") -> str:
    protocol = normalize_llm_protocol(protocol)
    base = str(base_url or "").strip().rstrip("/")
    if not base:
        raise ValueError("LLM API base URL is required")
    if "://" not in base:
        base = "https://" + base
    if base.endswith("/chat/completions"):
        if protocol != "chat_completions":
            raise ValueError("当前协议是 Responses API，但 API URL 填的是 /chat/completions。")
        return base
    if base.endswith("/responses"):
        if protocol != "responses":
            raise ValueError("当前协议是 Chat Completions，但 API URL 填的是 /responses。")
        return base
    parsed = urllib.parse.urlsplit(base)
    path = parsed.path.rstrip("/")
    if not path.endswith("/v1"):
        path += "/v1"
    endpoint = "/responses" if protocol == "responses" else "/chat/completions"
    return urllib.parse.urlunsplit((parsed.scheme, parsed.netloc, path + endpoint, "", ""))


def _extract_json(text: str) -> dict:
    decoder = json.JSONDecoder()
    for index, char in enumerate(str(text)):
        if char != "{":
            continue
        try:
            value, _ = decoder.raw_decode(str(text)[index:])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    raise ValueError("agent response did not contain a JSON object")


def _text_value(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "".join(_text_value(item) for item in value)
    if isinstance(value, dict):
        if isinstance(value.get("text"), str):
            return value["text"]
        if isinstance(value.get("value"), str):
            return value["value"]
        if isinstance(value.get("content"), (str, list, dict)):
            return _text_value(value["content"])
        return _text_value(value.get("content"))
    return str(value)


def _sse_events(raw: str):
    data_lines: list[str] = []

    def flush():
        nonlocal data_lines
        if data_lines:
            value = "\n".join(data_lines)
            data_lines = []
            return value
        return None

    for line in str(raw).splitlines():
        line = line.lstrip("\ufeff")
        if line.startswith(":"):
            continue
        if not line.strip():
            value = flush()
            if value is not None:
                yield value
            continue
        if line.startswith("data:"):
            # A few gateways omit the blank line between JSON SSE events.
            # Flush a complete one-line event before starting the next one.
            if data_lines:
                previous = "\n".join(data_lines)
                try:
                    json.loads(previous)
                except json.JSONDecodeError:
                    pass
                else:
                    yield flush()
            data_lines.append(line[5:].lstrip())
    value = flush()
    if value is not None:
        yield value


def _choice_text(choice: Any) -> str:
    """Extract visible text from the common OpenAI-compatible chunk shapes."""
    if not isinstance(choice, dict):
        return ""
    delta = choice.get("delta") or {}
    message = choice.get("message") or {}
    for source in (delta, message, choice):
        if not isinstance(source, dict):
            continue
        for key in ("content", "text", "reasoning_content", "reasoning"):
            value = source.get(key)
            if value is not None:
                text = _text_value(value)
                if text:
                    return text
    return ""


def llm_response_text(body: Any) -> str:
    if isinstance(body, str):
        return body
    if not isinstance(body, dict):
        return ""
    if body.get("output_text") is not None:
        return _text_value(body["output_text"])
    choices = body.get("choices") or []
    if choices:
        text = "".join(_choice_text(choice) for choice in choices)
        if text:
            return text
    output = body.get("output") or []
    for item in output:
        if not isinstance(item, dict):
            continue
        text = _text_value(item.get("content"))
        if text:
            return text
    return _text_value(body.get("content"))


def parse_llm_http_response(raw: str, protocol: str = "chat_completions") -> dict:
    protocol = normalize_llm_protocol(protocol)
    text = str(raw or "")
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        parsed = None
    if isinstance(parsed, dict):
        return parsed

    pieces: list[str] = []
    model = None
    completed_response = None
    saw_event = False
    for data in _sse_events(text):
        if data == "[DONE]":
            continue
        try:
            event = json.loads(data)
        except json.JSONDecodeError:
            continue
        if not isinstance(event, dict):
            continue
        saw_event = True
        if isinstance(event.get("error"), dict):
            error = event["error"]
            raise ValueError(
                str(error.get("message") or error.get("code") or "upstream SSE error")
            )
        model = model or event.get("model")
        event_type = str(event.get("type") or "")
        if protocol == "responses":
            if event_type.endswith("output_text.delta") or event_type == "response.output_text.delta":
                pieces.append(_text_value(event.get("delta")))
            elif event.get("output_text") is not None:
                pieces.append(_text_value(event.get("output_text")))
            elif event_type == "response.completed":
                completed_response = event.get("response")
                if isinstance(completed_response, dict):
                    model = model or completed_response.get("model")
        else:
            choices = event.get("choices") or []
            if choices:
                pieces.extend(_choice_text(choice) for choice in choices)
            elif event.get("output_text") is not None:
                pieces.append(_text_value(event.get("output_text")))
            elif event.get("text") is not None:
                pieces.append(_text_value(event.get("text")))

    output_text = "".join(pieces)
    if not output_text and isinstance(completed_response, dict):
        output_text = llm_response_text(completed_response)
    if not saw_event and text.strip():
        output_text = text.strip()
    response = {"output_text": output_text, **({"model": model} if model else {})}
    if not output_text and saw_event:
        response["parse_warning"] = "SSE events were received but contained no text content"
    return response


def llm_http_error_detail(body: str) -> str:
    try:
        parsed = json.loads(body)
    except json.JSONDecodeError:
        return str(body).strip()[:500]
    if isinstance(parsed, dict):
        error = parsed.get("error")
        if isinstance(error, dict):
            return str(error.get("message") or error.get("code") or "").strip()[:500]
        return str(parsed.get("message") or parsed.get("detail") or "").strip()[:500]
    return str(body).strip()[:500]


def llm_http_error_message(status: int, detail: str, url: str) -> str:
    if status == 403 and "1010" in detail:
        return f"HTTP 403：Cloudflare 1010 拒绝了当前请求（不等同于 API key 无效），请检查上游 WAF、来源 IP 和 {url} 的 /v1 路径。"
    return f"HTTP {status} from {url}: {detail or '未提供上游说明'}"


class ChatAgentClient:
    def __init__(
        self,
        local_config_path: Path,
        model_policy_path: Path,
        trace_dir: Path,
        runtime_config: dict | None = None,
    ):
        self.local_config = json.loads(local_config_path.read_text(encoding="utf-8"))
        self.policy = json.loads(model_policy_path.read_text(encoding="utf-8"))
        self.runtime_config = runtime_config or {}
        self.trace_dir = trace_dir
        self.trace_dir.mkdir(parents=True, exist_ok=True)
        self.call_count = 0
        self.parsed_outputs: dict[str, list[dict]] = {}

    def _credentials(self) -> tuple[str, str, str]:
        api_key = (
            self.runtime_config.get("api_key")
            or os.environ.get("GEOPLANNER_LLM_API_KEY")
            or os.environ.get("OPENAI_API_KEY")
            or self.local_config.get("api_key")
        )
        if not api_key:
            raise ValueError("Set GEOPLANNER_LLM_API_KEY or provide an API key")
        base_url = (
            self.runtime_config.get("api_base")
            or os.environ.get("GEOPLANNER_LLM_API_BASE")
            or os.environ.get("OPENAI_BASE_URL")
            or self.local_config.get("api_base")
            or "https://api.openai.com/v1"
        )
        protocol = normalize_llm_protocol(
            self.runtime_config.get("api_protocol")
            or os.environ.get("GEOPLANNER_LLM_API_PROTOCOL")
            or self.local_config.get("api_protocol")
            or "chat_completions"
        )
        return str(api_key), str(base_url), protocol

    def _role_specs(self, role: str) -> list[ModelSpec]:
        runtime_model = (
            self.runtime_config.get("model")
            or os.environ.get("GEOPLANNER_LLM_MODEL")
        )
        if runtime_model:
            runtime_reasoning = (
                self.runtime_config.get("reasoning_effort")
                or os.environ.get("GEOPLANNER_LLM_REASONING_EFFORT")
                or "xhigh"
            )
            return [ModelSpec(str(runtime_model), str(runtime_reasoning))]
        role_config = self.policy["roles"][role]
        primary = ModelSpec(role_config["model"], role_config["reasoning_effort"])
        fallback_config = self.policy["fallback"]
        fallback = ModelSpec(fallback_config["model"], fallback_config["reasoning_effort"])
        return [primary] if primary == fallback else [primary, fallback]

    def call_json(
        self,
        role: str,
        system_prompt: str,
        payload: dict,
        output_model: type[T],
    ) -> tuple[T, dict]:
        self.call_count += 1
        prefix = f"{self.call_count:02d}_{role}"
        errors: list[str] = []
        for fallback_index, spec in enumerate(self._role_specs(role)):
            try:
                parsed, metadata = self._request(
                    prefix,
                    role,
                    spec,
                    system_prompt,
                    payload,
                    output_model,
                    fallback_used=bool(fallback_index),
                )
                self.parsed_outputs.setdefault(role, []).append(parsed.model_dump(mode="json"))
                return parsed, metadata
            except (RuntimeError, ValueError) as error:
                errors.append(f"{spec.model}/{spec.reasoning_effort}: {error}")
        raise RuntimeError(f"{role} failed for all configured models: {' | '.join(errors)}")

    def _metadata(
        self,
        role: str,
        spec: ModelSpec,
        response_body: dict,
        fallback_used: bool,
        request_path: Path,
        response_path: Path,
        parsed_path: Path,
        protocol: str,
        resumed_from_trace: bool = False,
    ) -> dict:
        return {
            "role": role,
            "requested_model": spec.model,
            "reasoning_effort": spec.reasoning_effort,
            "response_model": response_body.get("model", spec.model),
            "protocol": protocol,
            "stream": True,
            "fallback_used": fallback_used,
            "resumed_from_trace": resumed_from_trace,
            "request_artifact": str(request_path),
            "raw_response_artifact": str(response_path),
            "parsed_artifact": str(parsed_path),
        }

    def _request(
        self,
        prefix: str,
        role: str,
        spec: ModelSpec,
        system_prompt: str,
        payload: dict,
        output_model: type[T],
        fallback_used: bool,
    ) -> tuple[T, dict]:
        api_key, base_url, protocol = self._credentials()
        schema = output_model.model_json_schema()
        messages = [
            {"role": "system", "content": system_prompt},
            {
                "role": "system",
                "content": "Return one JSON object matching this schema exactly:\n"
                + json.dumps(schema, ensure_ascii=False),
            },
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ]
        request_payload = {
            "model": spec.model,
            "stream": True,
            **(
                # Many OpenAI-compatible Responses gateways accept `input`
                # but reject the Chat Completions-only `reasoning_effort` key.
                {"input": messages}
                if protocol == "responses"
                else {
                    "messages": messages,
                    # JSON mode keeps OpenAI-compatible streaming gateways
                    # from returning prose around the object we validate.
                    "response_format": {"type": "json_object"},
                }
            ),
        }
        request_path = self.trace_dir / f"{prefix}_input.json"
        response_path = self.trace_dir / f"{prefix}_raw_response.json"
        parsed_path = self.trace_dir / f"{prefix}_parsed.json"
        if parsed_path.exists():
            parsed = output_model.model_validate_json(parsed_path.read_text(encoding="utf-8"))
            return parsed, self._metadata(
                role, spec, {}, fallback_used, request_path, response_path, parsed_path, protocol, True
            )
        if response_path.exists():
            try:
                raw = response_path.read_text(encoding="utf-8")
                response_body = parse_llm_http_response(raw, protocol)
                parsed = output_model.model_validate(_extract_json(llm_response_text(response_body)))
                parsed_path.write_text(
                    json.dumps(parsed.model_dump(mode="json"), indent=2, ensure_ascii=False),
                    encoding="utf-8",
                )
                return parsed, self._metadata(
                    role, spec, response_body, fallback_used, request_path, response_path, parsed_path, protocol, True
                )
            except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                pass

        request_body = json.dumps(request_payload, ensure_ascii=False)
        request_path.write_text(request_body, encoding="utf-8")
        request = urllib.request.Request(
            llm_api_url(base_url, protocol),
            data=request_body.encode("utf-8"),
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "Accept": "text/event-stream, application/json",
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
            },
            method="POST",
        )
        timeout = float(
            self.runtime_config.get("timeout")
            or os.environ.get("GEOPLANNER_LLM_TIMEOUT")
            or self.policy.get("timeout_seconds", self.local_config.get("timeout", 120))
        )
        retries = int(
            self.runtime_config.get("retries")
            if self.runtime_config.get("retries") is not None
            else os.environ.get("GEOPLANNER_LLM_RETRIES", self.policy.get("retries", 1))
        )
        last_error: Exception | None = None
        for attempt in range(retries + 1):
            try:
                with urllib.request.urlopen(request, timeout=timeout) as response:
                    raw = response.read().decode("utf-8")
                response_path.write_text(raw, encoding="utf-8")
                response_body = parse_llm_http_response(raw, protocol)
                parsed = output_model.model_validate(_extract_json(llm_response_text(response_body)))
                parsed_path.write_text(
                    json.dumps(parsed.model_dump(mode="json"), indent=2, ensure_ascii=False),
                    encoding="utf-8",
                )
                return parsed, self._metadata(
                    role, spec, response_body, fallback_used, request_path, response_path, parsed_path, protocol
                )
            except urllib.error.HTTPError as error:
                body = error.read().decode("utf-8", errors="replace")
                response_path.write_text(body, encoding="utf-8")
                detail = llm_http_error_detail(body)
                last_error = RuntimeError(llm_http_error_message(error.code, detail, request.full_url))
                if error.code not in {429, 500, 502, 503, 504}:
                    break
            except (
                urllib.error.URLError,
                TimeoutError,
                http.client.RemoteDisconnected,
                ConnectionResetError,
                json.JSONDecodeError,
                KeyError,
                TypeError,
                ValueError,
            ) as error:
                last_error = error
            if attempt < retries:
                time.sleep(2**attempt)
        raise RuntimeError(str(last_error or "request returned no response"))

    def write_replay_bundle(self, path: Path) -> None:
        path.write_text(
            json.dumps(self.parsed_outputs, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )


class ReplayAgentClient:
    def __init__(self, replay_path: Path, trace_dir: Path | None = None):
        self.replay_path = replay_path
        self.responses = json.loads(replay_path.read_text(encoding="utf-8"))
        self.indices: dict[str, int] = {}
        self.trace_dir = trace_dir
        if self.trace_dir:
            self.trace_dir.mkdir(parents=True, exist_ok=True)

    def call_json(
        self,
        role: str,
        system_prompt: str,
        payload: dict,
        output_model: type[T],
    ) -> tuple[T, dict]:
        index = self.indices.get(role, 0)
        role_responses = self.responses.get(role, [])
        if index >= len(role_responses):
            raise ValueError(f"replay bundle has no {role} response at index {index}")
        self.indices[role] = index + 1
        request_path = response_path = None
        if self.trace_dir:
            prefix = f"{role}_{index + 1:02d}"
            request_path = self.trace_dir / f"{prefix}_input.json"
            response_path = self.trace_dir / f"{prefix}_replay_response.json"
            request_path.write_text(
                json.dumps(
                    {
                        "role": role,
                        "system_prompt": system_prompt,
                        "payload": payload,
                        "replay_source": str(self.replay_path),
                    },
                    indent=2,
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            response_path.write_text(
                json.dumps(role_responses[index], indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
        return output_model.model_validate(role_responses[index]), {
            "role": role,
            "requested_model": "replay",
            "reasoning_effort": "replay",
            "response_model": "replay",
            "protocol": "replay",
            "stream": False,
            "fallback_used": False,
            "request_artifact": str(request_path) if request_path else None,
            "raw_response_artifact": str(response_path) if response_path else None,
            "parsed_artifact": str(role_responses[index]),
        }
