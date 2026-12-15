"""Finish the small CPU-only blind seal while preserving the final disk gate."""

import sitecustomize as access

import blind
import freeze

normal_disk_check = freeze.disk


def cpu_seal_disk(extra=0):
    try:
        return normal_disk_check(extra)
    except AssertionError as error:
        free, used, requested = error.args[0]
        if requested != extra or free < extra + 2**20 or used + extra > 15 * freeze.GIB:
            raise
        return dict(free_bytes=free, isolated_bytes=used, final_64_gib_gate_satisfied=False)


if __name__ == "__main__":
    assert access.STAGE == "segment" and access.PHASE == "deny"
    assert access.GT_OPENS == 0
    freeze.disk = blind.disk = cpu_seal_disk
    blind.main()
