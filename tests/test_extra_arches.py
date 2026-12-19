from unittest.mock import patch

import pytest

from easyupscaler.extra_arches import ensure_extra_arches


def test_installs_extra_arches_once_ignoring_duplicates() -> None:
    with patch("spandrel_extra_arches.install") as install_mock:
        assert ensure_extra_arches() is True
        assert ensure_extra_arches() is True
    install_mock.assert_called_once_with(ignore_duplicates=True)


def test_broken_extra_arches_warn_once_and_let_core_models_load(
    capsys: pytest.CaptureFixture[str],
) -> None:
    error = AttributeError("module 'torch.jit' has no attribute 'script'")
    with patch("spandrel_extra_arches.install", side_effect=error) as install_mock:
        assert ensure_extra_arches() is False
        assert ensure_extra_arches() is False
    install_mock.assert_called_once()
    err = capsys.readouterr().err
    assert err.count("extra model architectures are unavailable") == 1
    assert "torch.jit" in err
