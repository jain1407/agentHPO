import os, sys, json, hashlib, pathlib, random, time, urllib.request, urllib.error

PROVIDER = os.environ.get("LLM_PROVIDER", "ollama")          # ollama | anthropic | gemini | mock
MODEL = os.environ.get("LLM_MODEL", "llama3.1:8b")
OLLAMA_URL = "http://localhost:11434/api/chat"
NUM_CTX = int(os.environ.get("NUM_CTX", 16384))              # was 8192, full-mode history can get long
CACHE_DIR = pathlib.Path("llm_cache")
CACHE_DIR.mkdir(exist_ok=True)


def _mock(prompt, json_mode, seed):
    if json_mode:
        from space import sample_random
        rng = random.Random(seed)
        return json.dumps({"rationale": "MOCK: random proposal for pipeline testing.",
                           "hyperparameters": sample_random(rng)})
    if "LoadHistoricalTrainingLogs" in prompt:                  # paper creator, ReAct style
        from space import sample_random
        if prompt.count("Observation:") < 2:                   # template itself has one
            return "I should look at past trials first.\nAction: LoadHistoricalTrainingLogs\nAction Input: all"
        return "Final Answer: " + json.dumps(sample_random(random.Random(seed)))
    if "ExecutePythonFile" in prompt:                           # paper executor
        n = prompt.count("Observation:") - 1                    # template itself has one
        steps = ["Action: LoadConfigs\nAction Input: none",
                 "Action: ExecutePythonFile\nAction Input: train.py",
                 "Action: LoadTrainingLogs\nAction Input: logs.json"]
        return steps[n] if n < 3 else "I now know the final answer\nFinal Answer: MOCK analysis."
    return "MOCK SUMMARY: pipeline test, no real analysis."


def _ollama(prompt, system, json_mode, temperature, seed, stop=None):
    body = {
        "model": MODEL,
        "messages": [{"role": "system", "content": system},
                     {"role": "user", "content": prompt}],
        "stream": False,
        "options": {"temperature": temperature, "seed": seed, "num_ctx": NUM_CTX},
    }
    if stop:
        body["options"]["stop"] = stop
    if json_mode:
        body["format"] = "json"
    req = urllib.request.Request(OLLAMA_URL, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            out = json.load(r)
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"Ollama HTTP {e.code} | model={MODEL!r} | {e.read().decode()[:300]}") from None
    # ollama silently cuts the start of the prompt when it is longer than num_ctx
    if out.get("prompt_eval_count", 0) >= NUM_CTX - 50:
        print(f"WARNING: prompt hit num_ctx={NUM_CTX}, ollama probably truncated it", file=sys.stderr)
    return out["message"]["content"]


def _anthropic(prompt, system, json_mode, temperature, stop=None):
    # no seed option in this API, the disk cache is what makes reruns repeatable
    key = os.environ["ANTHROPIC_API_KEY"]
    body = {"model": MODEL, "max_tokens": 2048, "temperature": temperature,
            "messages": [{"role": "user", "content": prompt}]}
    if system:
        body["system"] = system
    if stop:
        body["stop_sequences"] = stop
    req = urllib.request.Request("https://api.anthropic.com/v1/messages",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json",
                                          "x-api-key": key,
                                          "anthropic-version": "2023-06-01"})
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            out = json.load(r)
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"Anthropic HTTP {e.code} | model={MODEL!r} | {e.read().decode()[:300]}") from None
    return "".join(b.get("text", "") for b in out["content"])


_RETRY_HTTP_CODES = {429, 500, 502, 503, 504}   # transient: rate limit / server overload


def _gemini(prompt, system, json_mode, temperature, stop=None):
    # no seed option in this API, the disk cache is what makes reruns repeatable
    key = os.environ["GEMINI_API_KEY"]
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent?key={key}"
    body = {"contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": temperature}}
    if system:
        body["systemInstruction"] = {"parts": [{"text": system}]}
    if json_mode:
        body["generationConfig"]["responseMimeType"] = "application/json"
    if stop:
        body["generationConfig"]["stopSequences"] = stop
    req_body = json.dumps(body).encode()

    max_attempts = 6
    for attempt in range(max_attempts):
        try:
            req = urllib.request.Request(url, data=req_body, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=600) as r:
                out = json.load(r)
            return "".join(p.get("text", "") for p in out["candidates"][0]["content"]["parts"])
        except urllib.error.HTTPError as e:
            body_text = e.read().decode()[:300]
            if e.code in _RETRY_HTTP_CODES and attempt < max_attempts - 1:
                wait = min(60, 5 * (2 ** attempt))
                print(f"Gemini HTTP {e.code} (attempt {attempt + 1}/{max_attempts}), "
                     f"retrying in {wait}s: {body_text}", file=sys.stderr)
                time.sleep(wait)
                continue
            raise RuntimeError(f"Gemini HTTP {e.code} | model={MODEL!r} | {body_text}") from None


def llm(prompt, system="", json_mode=False, temperature=1.0, seed=0, stop=None):
    """The ONLY function that talks to a model. Cached on disk."""
    key = [PROVIDER, MODEL, system, prompt, json_mode, temperature, seed]
    if stop:
        key.append(stop)            # old cache entries (no stop) keep working
    path = CACHE_DIR / (hashlib.sha256(json.dumps(key).encode()).hexdigest() + ".json")
    if path.exists():
        return json.load(open(path))["text"]

    if PROVIDER == "mock":
        text = _mock(prompt, json_mode, seed)
    elif PROVIDER == "ollama":
        text = _ollama(prompt, system, json_mode, temperature, seed, stop)
    elif PROVIDER == "anthropic":
        text = _anthropic(prompt, system, json_mode, temperature, stop)
    elif PROVIDER == "gemini":
        text = _gemini(prompt, system, json_mode, temperature, stop)
    else:
        raise ValueError(f"unknown provider {PROVIDER!r}")

    json.dump({"provider": PROVIDER, "model": MODEL, "text": text}, open(path, "w"))
    return text
