"""Health checks that both Gem AI backends run on themselves.

Keep this file the same in gamified_quiz_backend and KrishBackend. The main
backend also asks the chatbot backend for its report and shows both on the
health dashboard (health_dashboard.py, main backend only).

Nothing here may return a key, a password or an error's own text: error texts
from other services can repeat what was sent to them.
"""
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

OK, WARNING, CRITICAL, OFF = "ok", "warning", "critical", "off"

APP_DIR = Path(__file__).resolve().parent
MODEL_NAME = re.compile(
    r"^(gpt|o\d|chatgpt|text-embedding|tts|whisper|omni|dall-e)[\w.\-]*$")
# "model=", "ANSWER_MODEL =", "OPENAI_MODELS = [", but not "model ==".
MODEL_SET_HERE = re.compile(r"\b(\w*models?)\s*=(?!=)(.*)", re.I)
MODEL_VARIABLE = re.compile(r"(?:getenv|environ\.get)\(\s*[\"']([A-Z_]*MODEL)[\"']")
BACKUP_NAMES = re.compile(r"BACKUP|FALLBACK|^OLD_", re.I)


def finding(status, detail, action=None):
    return {"status": status, "detail": detail, "action": action}


def running_sources():
    """The code files of this backend that are loaded, as (name, text)."""
    for module in list(sys.modules.values()):
        path = getattr(module, "__file__", None)
        if not path or not path.endswith(".py"):
            continue
        path = Path(path).resolve()
        if path.parent == APP_DIR:
            yield path.name, path.read_text(encoding="utf-8", errors="ignore")


def models_in_use(sources=None, environ=os.environ):
    """The AI models this backend calls, read from the code that is running and
    its Railway variables, so a model added anywhere shows up by itself.

    Returns [{"name": ..., "backup": True if it only steps in for another}].
    """
    found = {}

    def add(name, backup):
        found[name] = found.get(name, True) and backup

    for _, text in (sources if sources is not None else running_sources()):
        for line in text.splitlines():
            if line.lstrip().startswith("#"):
                continue
            for variable in MODEL_VARIABLE.findall(line):
                if environ.get(variable):
                    add(environ[variable].strip(), False)
            match = MODEL_SET_HERE.search(line)
            if match:
                for value in re.findall(r"[\"']([^\"']+)[\"']", match.group(2)):
                    if MODEL_NAME.match(value):
                        add(value, bool(BACKUP_NAMES.search(match.group(1))))
    return [{"name": name, "backup": backup} for name, backup in sorted(found.items())]


def is_answer_model(name):
    """A model that writes text, not one for search, speech or pictures."""
    return not re.search(r"embedding|tts|whisper|audio|transcribe|realtime|image|dall-e", name)


def openai_problem(error):
    """What an OpenAI error means for Gem AI."""
    code = str(getattr(error, "code", "") or "")
    kind = type(error).__name__
    if "insufficient_quota" in code or "billing" in code:
        return finding(CRITICAL, "The OpenAI account has run out of credit.",
                       "Add credit or raise the monthly limit in OpenAI's billing page.")
    if kind in ("AuthenticationError", "PermissionDeniedError"):
        return finding(CRITICAL, "OpenAI refused Gem AI's key.",
                       "Check OPENAI_API_KEY in Railway.")
    if kind == "RateLimitError":
        return finding(WARNING, "OpenAI says Gem AI is sending too many requests.",
                       "Usually passes by itself. Check again in a few minutes.")
    if kind in ("NotFoundError", "BadRequestError"):
        return finding(CRITICAL, "OpenAI refused the AI model Gem AI asked for.",
                       "The model needs to be changed in the code.")
    return finding(CRITICAL, f"OpenAI didn't answer ({kind}).",
                   "Check status.openai.com, then check again.")


def check_openai(client, models):
    """One very short question to the model that writes the answers."""
    names = [m["name"] for m in models if is_answer_model(m["name"]) and not m["backup"]]
    if not names:
        return finding(OFF, "This backend has no AI model for answers.")
    try:
        client.with_options(timeout=20, max_retries=1).chat.completions.create(
            model=names[0], max_completion_tokens=200,
            messages=[{"role": "user", "content": "Reply with the word OK."}],
        )
    except Exception as error:
        return openai_problem(error)
    return finding(OK, f"{names[0]} answered a test question.")


def models_offered(client):
    """Every model OpenAI offers this account, or None if it can't be read."""
    try:
        return sorted(m.id for m in client.with_options(timeout=20, max_retries=1).models.list())
    except Exception:
        return None


def check_storage(client, bucket_name):
    try:
        list(client.list_blobs(bucket_name, max_results=1, timeout=15, retry=None))
    except Exception as error:
        return finding(CRITICAL, f"Google storage couldn't be opened ({type(error).__name__}).",
                       "Check the Google key in Railway, and that the Google account is active.")
    return finding(OK, "Files can be opened.")


def run_together(jobs):
    """Runs {key: function} side by side. A check that breaks is a finding too."""
    def safely(job):
        try:
            return job()
        except Exception as error:
            print(f"[HEALTH] a check broke: {type(error).__name__}")
            return finding(WARNING, f"This check couldn't finish ({type(error).__name__}).",
                           "Check again. If it stays, the check itself needs fixing.")

    with ThreadPoolExecutor(max_workers=12) as pool:
        waiting = {key: pool.submit(safely, job) for key, job in jobs.items()}
        return {key: future.result() for key, future in waiting.items()}


def version_in_use(package):
    """None when the package is installed but nothing loads it."""
    if package not in sys.modules:
        return None
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version(package)
    except PackageNotFoundError:
        return None


def software():
    return {
        "python": ".".join(str(part) for part in sys.version_info[:3]),
        "langchain": version_in_use("langchain_core"),
    }


def backend_report(openai_client, storage_client, bucket_name):
    """What a backend says about itself. Holds no keys or personal data."""
    models = models_in_use()
    results = run_together({
        "openai": lambda: check_openai(openai_client, models),
        "storage": lambda: check_storage(storage_client, bucket_name),
        "offered": lambda: models_offered(openai_client),
    })
    offered = results["offered"]
    for model in models:
        model["offered"] = None if not isinstance(offered, list) else model["name"] in offered
    return {
        "models": models, "openai": results["openai"], "storage": results["storage"],
        "software": software(),
    }
