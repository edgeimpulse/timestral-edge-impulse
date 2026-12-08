import subprocess
from pathlib import Path

import pytest

from timestral_encoder.revisions import UPSTREAM_COMMIT


def test_upstream_checkout_is_the_pinned_commit():
    clone = Path(__file__).parents[1] / "timestral"
    try:
        head = subprocess.run(["git", "-C", str(clone), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("./timestral is not a git checkout")
    assert head == UPSTREAM_COMMIT, f"./timestral is at {head[:7]}; run: git -C timestral checkout {UPSTREAM_COMMIT}"
