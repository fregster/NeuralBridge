"""Hypothesis settings profiles for the NeuralBridge test suite.

Two profiles are registered and one is loaded, chosen by the ``HYPOTHESIS_PROFILE``
environment variable:

* ``default`` (used when the variable is unset): few examples and no deadline, so the
  property tests stay fast enough for every local run and CI.
* ``nightly``: thousands of examples per property, for the scheduled deep run
  (``HYPOTHESIS_PROFILE=nightly uv run pytest -m hypothesis --timeout=0``).

Property tests are marked ``@pytest.mark.hypothesis`` so they can be selected or
deselected with ``-m hypothesis``.
"""

from __future__ import annotations

import os

from hypothesis import HealthCheck, settings

DEFAULT_PROFILE = "default"
NIGHTLY_PROFILE = "nightly"

settings.register_profile(
    DEFAULT_PROFILE,
    max_examples=50,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)
settings.register_profile(
    NIGHTLY_PROFILE,
    max_examples=5_000,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large],
)


def load_profile() -> str:
    """Load the profile named by ``HYPOTHESIS_PROFILE`` and return its name.

    Unknown names fall back to ``default`` rather than failing the whole run.
    """
    name = os.environ.get("HYPOTHESIS_PROFILE", DEFAULT_PROFILE)
    if name not in (DEFAULT_PROFILE, NIGHTLY_PROFILE):
        name = DEFAULT_PROFILE
    settings.load_profile(name)
    return name


load_profile()
