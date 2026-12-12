"""Resolve credentials from the script, local configuration or the environment."""

import os
import tomllib

from Python.thesis_paths import ROOT

LOCAL_CONFIG = ROOT / ".env.downloads"


def load_api_key(name: str, inline_key: str = "") -> str:
    """Read a key from the script, local TOML file or environment in that order.

    A blank value falls through to the next source. An unreadable or malformed
    local file raises ValueError with a message that omits its contents.
    """
    filename = LOCAL_CONFIG.name
    key = inline_key.strip()
    if key:
        return validate_api_key(name, key)

    try:
        with LOCAL_CONFIG.open("rb") as source:
            config = tomllib.load(source)
    except FileNotFoundError:
        config = {}
    except (OSError, UnicodeError, tomllib.TOMLDecodeError):
        raise ValueError(f"Cannot read {filename}. Use one quoted TOML string per key.") from None

    local_key = config.get(name, "")
    if not isinstance(local_key, str):
        raise ValueError(f"{name} in {filename} must be a quoted string.")

    key = local_key.strip() or os.environ.get(name, "").strip()
    return validate_api_key(name, key)


def validate_api_key(name: str, key: str) -> str:
    """Require a nonempty, single-line key and return the supplied string."""
    if not key:
        raise ValueError(f"Fill in API_KEY in this script, enter {name} in {LOCAL_CONFIG.name}, or set it in the environment.")
    if "\n" in key or "\r" in key:
        raise ValueError(f"{name} must be on one line.")
    return key
