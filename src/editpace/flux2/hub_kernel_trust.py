from __future__ import annotations

import os
from collections.abc import Callable
from typing import Any


TRUST_ENV = "FLUX_HUB_KERNEL_TRUST_REMOTE_CODE"
ALLOWED_REPOSITORIES = {
    "kernels-community/flash-attn2",
    "kernels-community/flash-attn3",
}


def install_from_environment() -> bool:
    if os.environ.get(TRUST_ENV) != "1":
        return False

    import kernels

    original: Callable[..., Any] = kernels.get_kernel
    if getattr(original, "_flux_hub_trust_patched", False):
        return True

    def trusted_get_kernel(repo_id: str, *args: Any, **kwargs: Any) -> Any:
        if repo_id in ALLOWED_REPOSITORIES:
            kwargs["trust_remote_code"] = True
        return original(repo_id, *args, **kwargs)

    trusted_get_kernel._flux_hub_trust_patched = True  # type: ignore[attr-defined]
    kernels.get_kernel = trusted_get_kernel
    return True
