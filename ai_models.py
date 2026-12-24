"""Which OpenAI model Gem AI uses, and the settings that model accepts.

Every text call goes through here, so the next model change is one line (or
the Railway variable AI_TEXT_MODEL) instead of an edit to every call.

OpenAI's list of models it is switching off, and when:
https://developers.openai.com/api/docs/deprecations
"""
import os
import re

import openai

DEFAULT_MODEL = "gpt-6-luna"
TEXT_MODEL = os.getenv("AI_TEXT_MODEL") or DEFAULT_MODEL

# Last resort if OpenAI refuses the models above. It is sent no temperature,
# because OpenAI doesn't say that it accepts one and it must not be refused too.
BACKUP_MODEL = "gpt-5.6-luna"

# OpenAI refuses the model or its settings. Outages and rate limits are not
# here: the OpenAI client already retries those.
REFUSED = (openai.BadRequestError, openai.NotFoundError, openai.PermissionDeniedError)


def model_settings(model, temperature=None, effort="none"):
    """Newer models think before answering unless told not to, and accept a
    temperature only when they don't. The gpt-4 models know nothing of effort."""
    settings = {"model": model}
    older = model.startswith("gpt-4")
    if not older:
        settings["reasoning_effort"] = effort
    takes_temperature = model != BACKUP_MODEL and (older or effort == "none")
    if temperature is not None and takes_temperature:
        settings["temperature"] = temperature
    return settings


def _for_responses_api(settings):
    if "reasoning_effort" in settings:
        settings["reasoning"] = {"effort": settings.pop("reasoning_effort")}
    return settings


def _models_to_try(model):
    """The chosen model first. A retired name left in a Railway variable falls
    through to the current model instead of failing."""
    return list(dict.fromkeys(
        [model or TEXT_MODEL, TEXT_MODEL, DEFAULT_MODEL, BACKUP_MODEL]))


def _warn(model, error):
    print(f"[AI MODEL] {model} was refused ({type(error).__name__})")


def _call(create, model, temperature, effort, extra, convert=lambda settings: settings):
    first_error = None
    for name in _models_to_try(model):
        try:
            return create(**convert(model_settings(name, temperature, effort)), **extra)
        except REFUSED as error:
            _warn(name, error)
            first_error = first_error or error
    raise first_error


def chat(client, *, model=None, temperature=None, effort="none", **extra):
    """client.chat.completions.create with the current model."""
    return _call(client.chat.completions.create, model, temperature, effort, extra)


def respond(client, *, model=None, temperature=None, effort="none", **extra):
    """client.responses.create with the current model."""
    return _call(client.responses.create, model, temperature, effort, extra,
                 _for_responses_api)


async def chat_async(client, *, model=None, temperature=None, effort="none", **extra):
    """chat() for an AsyncOpenAI client."""
    first_error = None
    for name in _models_to_try(model):
        try:
            return await client.chat.completions.create(
                **model_settings(name, temperature, effort), **extra)
        except REFUSED as error:
            _warn(name, error)
            first_error = first_error or error
    raise first_error


def model_used(response):
    """The model that answered, without the date OpenAI adds to its name."""
    return re.sub(r"-\d{4}-\d{2}-\d{2}$", "", response.model)


def strip_code_fence(text):
    """Models sometimes wrap JSON in ``` marks even when told not to."""
    text = (text or "").strip()
    fenced = re.fullmatch(r"```[a-zA-Z]*\s*(.*?)\s*```", text, flags=re.S)
    return fenced.group(1) if fenced else text


def json_text(response):
    """A chat reply that should be JSON, ready for json.loads."""
    return strip_code_fence(response.choices[0].message.content)
