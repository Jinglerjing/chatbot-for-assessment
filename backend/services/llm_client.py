# llm_client.py
import os, time, json, requests
from typing import List, Dict, Optional, Tuple


try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass


class LLMError(RuntimeError):
    pass


# -------- Common defaults --------
DEFAULT_PROVIDER = os.getenv("LLM_PROVIDER", "hf").lower()  # "hf" or "openai"
DEFAULT_TEMP     = float(os.getenv("LLM_TEMPERATURE", "0.6"))
DEFAULT_MAX_NEW  = int(os.getenv("LLM_MAX_NEW_TOKENS", "512"))

# -------- Hugging Face config  --------
HF_TOKEN          = os.getenv("HF_TOKEN") 
HF_MODEL_DEFAULT  = os.getenv("HF_MODEL") 
HF_WAIT_FOR_MODEL = os.getenv("HF_WAIT_FOR_MODEL", "false").lower() == "true"

# -------- xAI (Grok) config --------
XAI_API_KEY   = os.getenv("XAI_API_KEY")
XAI_API_BASE  = os.getenv("XAI_API_BASE", "https://api.x.ai/v1")
XAI_MODEL_DEF = os.getenv("XAI_MODEL", "grok-3-mini")

# -------- Ollama (local) config --------
OLLAMA_URL        = os.getenv("OLLAMA_URL", "http://localhost:11434").rstrip("/")
OLLAMA_MODEL_DEF  = os.getenv("OLLAMA_MODEL", "qwen2.5:1.5b")


LLM_DEBUG = os.getenv("LLM_DEBUG", "0") == "1"



def _messages_to_prompt(messages: List[Dict[str, str]]) -> str:
    """Flatten chat messages for HF text-generation endpoints."""
    sys = [m["content"] for m in messages if m.get("role") == "system"]
    sys_block = f"System: {sys[-1]}\n\n" if sys else ""
    convo = []
    for m in messages:
        if m["role"] == "user":
            convo.append(f"User: {m['content']}")
        elif m["role"] == "assistant":
            convo.append(f"Assistant: {m['content']}")
    return sys_block + "\n".join(convo) + "\nAssistant:"


def _backoff_delays():
    return [0, 1, 2, 5]


# -------------------- Providers --------------------
def _hf_chat(
    messages: List[Dict[str, str]],
    *,
    model: Optional[str],
    temperature: float,
    max_new_tokens: int,
    timeout_s: int
) -> Tuple[str, Dict]:
    if not HF_TOKEN:
        raise LLMError("HF token missing: set HF_TOKEN or FREE_HF_KEY in your environment.")

    _model = model or HF_MODEL_DEFAULT
    url = f"https://api-inference.huggingface.co/models/{_model}"
    if not HF_WAIT_FOR_MODEL:
        url += "?wait_for_model=false"

    headers = {"Authorization": f"Bearer {HF_TOKEN}", "Content-Type": "application/json"}
    payload = {
        "inputs": _messages_to_prompt(messages),
        "parameters": {
            "max_new_tokens": max_new_tokens,
            "temperature": temperature,
            "return_full_text": False
        }
    }

    attempts = 0
    started = time.time()
    last_err = None
    status = None

    for delay in _backoff_delays():
        if delay:
            time.sleep(delay)
        attempts += 1
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=timeout_s)
            status = resp.status_code
            if status == 503 and "loading" in (resp.text or "").lower():
                continue
            resp.raise_for_status()
            data = resp.json()
            if isinstance(data, list) and data and "generated_text" in data[0]:
                text = data[0]["generated_text"].strip()
            elif isinstance(data, dict) and "generated_text" in data:
                text = data["generated_text"].strip()
            else:
                raise LLMError(f"Unexpected HF response schema: {data}")
            latency_ms = int((time.time() - started) * 1000)
            meta = {
                "provider": "hf",
                "model": _model,
                "endpoint": url,
                "attempts": attempts,
                "http_status": status,
                "latency_ms": latency_ms,
                "usage": None,
            }
            return text, meta

        except requests.HTTPError as e:
            body = ""
            try:
                body = e.response.text
            except Exception:
                pass
            last_err = LLMError(f"HF HTTP {getattr(e.response, 'status_code', None)}: {body or e}")
            code = getattr(e.response, "status_code", None)
            if code in (429, 500, 502, 503, 504) and attempts < len(_backoff_delays()):
                continue
            break

        except Exception as e:
            last_err = e
            break

def _xai_chat(
    messages: List[Dict[str, str]],
    *,
    model: Optional[str],
    temperature: float,
    max_new_tokens: int,
    timeout_s: int
) -> Tuple[str, Dict]:
    if not XAI_API_KEY:
        raise LLMError("XAI_API_KEY missing in environment.")

    _model = model or XAI_MODEL_DEF
    url = f"{XAI_API_BASE}/chat/completions"
    headers = {
        "Authorization": f"Bearer {XAI_API_KEY}",
        "Content-Type": "application/json"
    }
    payload = {
        "model": _model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_new_tokens,
        "stream": False
    }

    attempts = 0
    started = time.time()
    last_err = None
    status = None

    for delay in _backoff_delays():
        if delay:
            time.sleep(delay)
        attempts += 1
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=timeout_s)
            status = resp.status_code
            # transient / retryable
            if status in (429, 500, 502, 503, 504) and attempts < len(_backoff_delays()):
                continue
            resp.raise_for_status()

            data = resp.json()
            choice0 = data["choices"][0]
            text = choice0["message"]["content"].strip()
            usage = data.get("usage")

            latency_ms = int((time.time() - started) * 1000)
            meta = {
                "provider": "xai",
                "model": _model,
                "endpoint": url,
                "attempts": attempts,
                "http_status": status,
                "latency_ms": latency_ms,
                "usage": usage
            }
            return text, meta

        except requests.HTTPError as e:
            # show server body (tells you why a 400 happened)
            try:
                body = e.response.text
            except Exception:
                body = str(e)
            last_err = LLMError(f"xAI HTTP {getattr(e.response,'status_code',None)}: {body}")
            code = getattr(e.response, "status_code", None)
            if code in (429, 500, 502, 503, 504) and attempts < len(_backoff_delays()):
                continue
            break
        except Exception as e:
            last_err = e
            break

    # IMPORTANT: never fall through. Always raise if we didn’t return.
    raise LLMError(f"xAI chat failed after {attempts} attempts (last status={status}): {last_err}")

def _ollama_chat(
    
    messages: List[Dict[str, str]],
    *,
    model: Optional[str],
    temperature: float,
    max_new_tokens: int,
    timeout_s: int,
    json_mode=False) -> Tuple[str, Dict]:
    """
    Uses Ollama /api/generate for more reliable sync output.
    Works around 'done_reason: load' issue with /api/chat.
    """
    _model = model or OLLAMA_MODEL_DEF
    url = f"{OLLAMA_URL}/api/generate"

    # Flatten chat messages into a single prompt string
    prompt = "\n".join(f"{m['role']}: {m['content']}" for m in messages)

    payload = {
        "model": _model,
        "prompt": prompt,
        "options": {
            "temperature": float(temperature),
            "num_predict": int(max_new_tokens)
        },
        "stream": False
    }
    
    if json_mode:
        payload["format"] = "json"   # <-- forces JSON-only output from Ollama models

    print(f"[debug] sending to Ollama: num_predict={int(max_new_tokens)} temperature={temperature}")
    print(f"[debug] payload snippet: {payload.get('model')} | format={payload.get('format', 'none')}")


    attempts = 0
    started = time.time()
    last_err = None
    status = None

    for delay in _backoff_delays():
        if delay:
            time.sleep(delay)
        attempts += 1
        try:
            resp = requests.post(url, json=payload, timeout=timeout_s)
            status = resp.status_code

            # Retry on typical transient errors
            if status in (429, 500, 502, 503, 504) and attempts < len(_backoff_delays()):
                continue
            resp.raise_for_status()

            data = resp.json()
            text = (data.get("response") or "").strip()

            if not text and data.get("done_reason") == "load":
                print("[llm_client] Ollama warm-up detected, retrying in 2s...")
                time.sleep(2)
                continue

            if not text:
                raise LLMError(f"Ollama empty or invalid response (schema={data})")


            latency_ms = int((time.time() - started) * 1000)
            meta = {
                "provider": "ollama",
                "model": _model,
                "endpoint": url,
                "attempts": attempts,
                "http_status": status,
                "latency_ms": latency_ms,
                "usage": None,  # Ollama doesn’t return token usage yet
            }
            return text, meta

        except requests.HTTPError as e:
            try:
                body = e.response.text
            except Exception:
                body = str(e)
            last_err = LLMError(f"Ollama HTTP {getattr(e.response, 'status_code', None)}: {body}")
            code = getattr(e.response, "status_code", None)
            if code in (429, 500, 502, 503, 504) and attempts < len(_backoff_delays()):
                continue
            break

        except Exception as e:
            last_err = e
            break

    raise LLMError(f"Ollama chat failed after {attempts} attempts (last status={status}): {last_err}")

# -------------------- Public API --------------------
def chat(
    messages: List[Dict[str, str]],
    *,
    provider: Optional[str] = None,
    model: Optional[str] = None,
    temperature: Optional[float] = None,
    max_new_tokens: Optional[int] = None,
    timeout_s: int = 30,
    json_mode: bool = False,
) -> Tuple[str, Dict]:
    """
    Unified chat call. Returns (text, meta).
    - messages: list of {"role": "system"|"user"|"assistant", "content": "..."}
    - provider: "xai" | "hf" | "openai" (defaults to LLM_PROVIDER env)
    - model: override model name for chosen provider
    """
    prov = (provider or DEFAULT_PROVIDER).lower()
    temp = DEFAULT_TEMP if temperature is None else float(temperature)
    maxn = DEFAULT_MAX_NEW if max_new_tokens is None else int(max_new_tokens)

    if LLM_DEBUG:
        def _m_for(p):
            return (HF_MODEL_DEFAULT if p == "hf"
                    else XAI_MODEL_DEF if p == "xai"
                    #else OPENAI_MODEL_DEF if p == "openai"
                    else model)
        print(f"[llm_client] provider={prov} model={model or _m_for(prov)}")

    def _call(p: str):
        if p == "xai":
            return _xai_chat(messages, model=model, temperature=temp, max_new_tokens=maxn, timeout_s=timeout_s)
        if p == "hf":
            return _hf_chat(messages, model=model, temperature=temp, max_new_tokens=maxn, timeout_s=timeout_s)
        if p == "ollama":
            return _ollama_chat(messages, model=model, temperature=temp, max_new_tokens=maxn, timeout_s=timeout_s, json_mode=json_mode)
        if p == "openai":
            return _openai_chat(messages, model=model, temperature=temp, max_new_tokens=maxn, timeout_s=timeout_s)
        raise LLMError(f"Unknown provider: {p}")

    

    # Primary attempt
    try:
        return _call(prov)
    except LLMError as e:
        # Optional fallback chain: xai -> hf -> openai (skip the one we just tried)
        fallbacks = [p for p in ["xai", "hf", "openai"] if p != prov]
        if LLM_DEBUG:
            print(f"[llm_client] primary provider '{prov}' failed: {e}. Trying fallbacks: {fallbacks}")
        last_err = e
        for p in fallbacks:
            try:
                return _call(p)
            except LLMError as e2:
                last_err = e2
                if LLM_DEBUG:
                    print(f"[llm_client] fallback '{p}' failed: {e2}")
        # If all fail, bubble up the last error
        raise last_err



#smoke test block
if __name__ == "__main__":
    # Minimal connectivity check that costs almost nothing
    import os, json
    prov = os.getenv("LLM_PROVIDER", "xai")  # try Grok by default
    model = None  # let your provider defaults pick the model

    messages = [
        {"role": "system", "content": "Be brief. If possible, answer with a tiny JSON."},
        {"role": "user", "content": "ping"}
    ]

    try:
        text, meta = chat(
            messages,
            provider=prov,
            model=model,
            temperature=0.0,
            max_new_tokens=16,
            timeout_s=30
        )
        print("LLM META:", json.dumps(meta, indent=2))
        print("LLM RAW RESPONSE:", text)
    except Exception as e:
        print("LLM ERROR:", e)
        raise
