"""HACS and integration manifest validation tests for NeuralBridge.

Validates ``hacs.json``, the integration ``manifest.json`` and the brand images
before push, catching errors that would otherwise only surface in the HACS and
hassfest GitHub Actions (or in the HACS default-list review).

References:
- https://hacs.xyz/docs/publish/include#check-hacs-manifest
- https://developers.home-assistant.io/docs/creating_integration_manifest
- The ``brand/`` folder that custom integrations can ship from HA 2026.3 (programme P1.2)
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

_REPO_ROOT: Path = Path(__file__).parent.parent.parent
_HACS_MANIFEST: Path = _REPO_ROOT / "hacs.json"
_INTEGRATION_DIR: Path = _REPO_ROOT / "custom_components" / "neuralbridge"
_MANIFEST: Path = _INTEGRATION_DIR / "manifest.json"
_BRAND_DIR: Path = _INTEGRATION_DIR / "brand"

_REPO_URL = "https://github.com/fregster/NeuralBridge"
_MIN_HA_VERSION = "2026.3.0"  # decision D1
_MAX_IMAGE_BYTES = 500 * 1024  # pre-commit check-added-large-files default

# Keys permitted by the HACS manifest schema.
# Any key outside this set causes an "extra keys not allowed" validation failure.
# Reference: https://hacs.xyz/docs/publish/include#check-hacs-manifest
_ALLOWED_KEYS: frozenset[str] = frozenset(
    {
        "name",
        "content_in_root",
        "zip_release",
        "filename",
        "render_readme",
        "hide_default_branch",
        "homeassistant",
        "country",
        "category",
    }
)

_REQUIRED_KEYS: frozenset[str] = frozenset({"name"})

_BOOL_KEYS: frozenset[str] = frozenset(
    {"content_in_root", "zip_release", "render_readme", "hide_default_branch"}
)

_STR_KEYS: frozenset[str] = frozenset({"name", "filename", "homeassistant", "category"})

_LIST_KEYS: frozenset[str] = frozenset({"country"})


# ── Helpers ────────────────────────────────────────────────────────────────────


def _load_json(path: Path) -> dict[str, Any]:
    """Load and parse a JSON object from ``path``.

    Args:
        path: File to read.

    Returns:
        Parsed JSON content as a dictionary.
    """
    with path.open(encoding="utf-8") as fh:
        data = json.load(fh)
    return data  # type: ignore[no-any-return]


def _load_hacs_manifest() -> dict[str, Any]:
    """Load and parse ``hacs.json`` from the repository root.

    Returns:
        Parsed JSON content as a dictionary.
    """
    return _load_json(_HACS_MANIFEST)


def _load_manifest() -> dict[str, Any]:
    """Load and parse the integration ``manifest.json``.

    Returns:
        Parsed JSON content as a dictionary.
    """
    return _load_json(_MANIFEST)


# ── Tests ──────────────────────────────────────────────────────────────────────


def test_hacs_manifest_exists() -> None:
    """hacs.json must exist at the repository root."""
    assert _HACS_MANIFEST.is_file(), f"hacs.json not found at: {_HACS_MANIFEST}"


def test_hacs_manifest_is_valid_json() -> None:
    """hacs.json must be parseable as a valid JSON object."""
    data = _load_hacs_manifest()
    assert isinstance(data, dict), "hacs.json root must be a JSON object, not a list or scalar"


def test_hacs_manifest_required_keys() -> None:
    """hacs.json must contain all required keys."""
    data = _load_hacs_manifest()
    missing = _REQUIRED_KEYS - data.keys()
    assert not missing, f"hacs.json is missing required key(s): {sorted(missing)}"


def test_hacs_manifest_no_extra_keys() -> None:
    """hacs.json must not contain keys outside the HACS manifest schema.

    Extra keys produce an ``extra keys not allowed`` validation error in HACS CI.
    Common mistake: adding ``domains`` (a Home Assistant manifest field) to hacs.json.

    See: https://hacs.xyz/docs/publish/include#check-hacs-manifest
    """
    data = _load_hacs_manifest()
    extra = data.keys() - _ALLOWED_KEYS
    assert not extra, (
        f"hacs.json contains key(s) not allowed by the HACS schema: {sorted(extra)}\n"
        f"Allowed keys are: {sorted(_ALLOWED_KEYS)}"
    )


@pytest.mark.parametrize("key", sorted(_BOOL_KEYS))
def test_hacs_manifest_bool_fields(key: str) -> None:
    """Boolean fields in hacs.json must have ``bool`` values when present.

    Args:
        key: The boolean field name to validate.
    """
    data = _load_hacs_manifest()
    if key not in data:
        pytest.skip(f"Optional field '{key}' not present in hacs.json")
    assert isinstance(data[key], bool), (
        f"hacs.json field '{key}' must be a boolean, got {type(data[key]).__name__!r}"
    )


@pytest.mark.parametrize("key", sorted(_STR_KEYS))
def test_hacs_manifest_string_fields(key: str) -> None:
    """String fields in hacs.json must have non-empty string values when present.

    Args:
        key: The string field name to validate.
    """
    data = _load_hacs_manifest()
    if key not in data:
        pytest.skip(f"Optional field '{key}' not present in hacs.json")
    assert isinstance(data[key], str) and data[key].strip(), (
        f"hacs.json field '{key}' must be a non-empty string"
    )


@pytest.mark.parametrize("key", sorted(_LIST_KEYS))
def test_hacs_manifest_list_fields(key: str) -> None:
    """List fields in hacs.json must be non-empty lists of strings when present.

    Args:
        key: The list field name to validate.
    """
    data = _load_hacs_manifest()
    if key not in data:
        pytest.skip(f"Optional field '{key}' not present in hacs.json")
    value = data[key]
    assert isinstance(value, list) and value, f"hacs.json field '{key}' must be a non-empty list"
    assert all(isinstance(item, str) for item in value), (
        f"hacs.json field '{key}' must contain only strings"
    )


def test_hacs_manifest_no_filename_without_zip_release() -> None:
    """``filename`` is only used with ``zip_release``; HACS downloads the tagged source."""
    data = _load_hacs_manifest()
    if not data.get("zip_release", False):
        assert "filename" not in data, "hacs.json has 'filename' but not 'zip_release'"


def test_hacs_manifest_values() -> None:
    """hacs.json names the integration, its folder layout and the minimum HA version."""
    data = _load_hacs_manifest()
    assert data["name"] == "NeuralBridge"
    assert data["content_in_root"] is False
    assert data["render_readme"] is True
    assert data["homeassistant"] == _MIN_HA_VERSION


# ── Integration manifest.json ─────────────────────────────────────────────────


def test_manifest_key_order() -> None:
    """hassfest requires ``domain``, ``name``, then the remaining keys sorted."""
    keys = list(_load_manifest())
    assert keys[:2] == ["domain", "name"]
    assert keys[2:] == sorted(keys[2:])


def test_manifest_values() -> None:
    """manifest.json carries the correct owner, links, type and loggers."""
    data = _load_manifest()
    assert data["domain"] == "neuralbridge"
    assert data["codeowners"] == ["@fregster"]
    assert data["documentation"] == _REPO_URL
    assert data["issue_tracker"] == f"{_REPO_URL}/issues"
    assert data["integration_type"] == "service"
    assert data["config_flow"] is True
    assert data["single_config_entry"] is True
    assert data["dependencies"] == ["conversation"]
    assert data["loggers"] == ["custom_components.neuralbridge"]
    assert re.fullmatch(r"\d+\.\d+\.\d+((a|b|rc)\d+)?", data["version"])


def test_manifest_has_no_hacs_only_keys() -> None:
    """hassfest rejects ``homeassistant`` in manifest.json; the minimum lives in hacs.json."""
    assert "homeassistant" not in _load_manifest()


def test_manifest_requirements_pinned() -> None:
    """Requirements are pinned exactly and never re-declare packages HA core ships."""
    requirements = _load_manifest()["requirements"]
    for requirement in requirements:
        assert re.fullmatch(r"[A-Za-z0-9_.\-]+==[\w.]+", requirement), requirement
        assert not requirement.lower().startswith("aiohttp"), "HA core provides aiohttp"


# ── Brand images ──────────────────────────────────────────────────────────────

_BRAND_FILES: dict[str, tuple[int, int] | None] = {
    # Square icons have exact sizes; logos (None) are checked by their shortest side.
    "icon.png": (256, 256),
    "icon@2x.png": (512, 512),
    "dark_icon.png": (256, 256),
    "dark_icon@2x.png": (512, 512),
    "logo.png": None,
    "logo@2x.png": None,
    "dark_logo.png": None,
    "dark_logo@2x.png": None,
}


@pytest.mark.parametrize("name", sorted(_BRAND_FILES))
def test_brand_image(name: str) -> None:
    """Brand images exist, are small, transparent PNGs of the size HA expects.

    Args:
        name: Brand file name inside ``brand/``.
    """
    path = _BRAND_DIR / name
    assert path.is_file(), f"missing brand image: {path}"
    assert path.stat().st_size < _MAX_IMAGE_BYTES
    with Image.open(path) as img:
        assert img.format == "PNG"
        assert img.mode == "RGBA" or "transparency" in img.info, "needs a transparent background"
        expected = _BRAND_FILES[name]
        if expected is not None:
            assert img.size == expected
        else:
            shortest = 256 if "@2x" in name else 128
            assert min(img.size) == shortest
            assert img.width > img.height, "logos are landscape"


@pytest.mark.parametrize("stem", ["logo", "dark_logo"])
def test_brand_logo_2x_is_double(stem: str) -> None:
    """The @2x logo is exactly twice the size of the standard one.

    Args:
        stem: Logo file name without extension.
    """
    with (
        Image.open(_BRAND_DIR / f"{stem}.png") as small,
        Image.open(_BRAND_DIR / f"{stem}@2x.png") as large,
    ):
        assert large.size == (small.width * 2, small.height * 2)
