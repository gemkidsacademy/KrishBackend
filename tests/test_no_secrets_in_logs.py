"""Passwords and keys must not be written to the server logs."""
import ast
from pathlib import Path

MAIN = Path(__file__).resolve().parents[1] / "main.py"
SECRETS = {
    "DATABASE_URL", "PGPASSWORD", "SENDGRID_API_KEY", "OPENAI_API_KEY",
    "TWILIO_AUTH_TOKEN", "AUTH_TOKEN_SECRET", "GCP_SERVICE_ACCOUNT_JSON",
    "GOOGLE_APPLICATION_CREDENTIALS_JSON", "WP_APP_PASSWORD",
    "META_SYSTEM_USER_TOKEN", "SOCIAL_AGENT_KEY",
}
# These say whether a secret is there or well formed, not what it is.
SAFE_CALLS = {"bool", "len"}
SAFE_METHODS = {"startswith"}


def shown_secrets(node):
    """Names of the secrets whose value this expression would show."""
    if isinstance(node, ast.Compare):
        return set()
    if isinstance(node, ast.IfExp):
        return shown_secrets(node.body) | shown_secrets(node.orelse)
    if isinstance(node, ast.Call):
        func = node.func
        if isinstance(func, ast.Name) and func.id in SAFE_CALLS:
            return set()
        if isinstance(func, ast.Attribute):
            if func.attr in SAFE_METHODS:
                return set()
            # os.getenv("X") and os.environ.get("X")
            if func.attr in {"getenv", "get"} and node.args:
                name = node.args[0]
                if isinstance(name, ast.Constant) and name.value in SECRETS:
                    return {name.value}
    if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant):
        if node.slice.value in SECRETS:
            return {node.slice.value}
    if isinstance(node, ast.Name) and node.id in SECRETS:
        return {node.id}
    found = set()
    for child in ast.iter_child_nodes(node):
        found |= shown_secrets(child)
    return found


def logged_secrets(source):
    problems = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        is_print = isinstance(func, ast.Name) and func.id == "print"
        is_log = (
            isinstance(func, ast.Attribute)
            and isinstance(func.value, ast.Name)
            and func.value.id in {"logger", "logging"}
        )
        if is_print or is_log:
            for value in [*node.args, *(k.value for k in node.keywords)]:
                problems += [(node.lineno, name) for name in shown_secrets(value)]
    return sorted(problems)


def test_the_check_itself():
    assert logged_secrets('print("url", DATABASE_URL)')
    assert logged_secrets('print(os.getenv("OPENAI_API_KEY", "")[:12])')
    assert logged_secrets('print(f"key {SENDGRID_API_KEY[:15]}")')
    assert not logged_secrets('print(bool(os.getenv("OPENAI_API_KEY")))')
    assert not logged_secrets('print(len(SENDGRID_API_KEY) if SENDGRID_API_KEY else 0)')
    assert not logged_secrets('print(SENDGRID_API_KEY is not None)')


def test_main_does_not_log_secrets():
    assert logged_secrets(MAIN.read_text(encoding="utf-8")) == []
