"""Register spandrel-extra-arches with Spandrel once, tolerating a broken install."""

import sys

EXTRA_ARCHES_UNAVAILABLE_WARNING = (
    "Warning: extra model architectures are unavailable ({reason}). "
    "Core Spandrel models (ESRGAN, SwinIR, HAT, ...) still load."
)

_installed: bool | None = None


def ensure_extra_arches() -> bool:
    """Install the extra architectures into Spandrel's registry; return whether they loaded.

    spandrel-extra-arches can fail to import on newer torch (it uses torch.jit.script).
    Core architectures do not need it, so a failure warns once instead of stopping the job.
    """
    global _installed
    if _installed is not None:
        return _installed
    try:
        import spandrel_extra_arches

        spandrel_extra_arches.install(ignore_duplicates=True)
        _installed = True
    except Exception as exc:  # noqa: BLE001 - any import/registration failure is non-fatal
        print(EXTRA_ARCHES_UNAVAILABLE_WARNING.format(reason=exc), file=sys.stderr)
        _installed = False
    return _installed


def reset_extra_arches() -> None:
    """Forget the cached result (tests)."""
    global _installed
    _installed = None
