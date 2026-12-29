"""Fetch what the runs need from Hugging Face: the datasets' mirror
(qweiw/cdg-abc-data, folder mirror/: about 120 GB) and the base checkpoint's
parameters (qweiw/cdg-checkpoints, abc_yam_v3/99999/params/: 11.6 GB).

    python scripts/fetch.py --root ../data          # everything (resumable)
    python scripts/fetch.py --root ../data --check  # what is still missing
    python scripts/fetch.py --root ../data --only pour   # one domain's datasets, with the mix
    python scripts/fetch.py --root ../data --only both_stats   # the 2026-12-01 sets, with the mix
    python scripts/fetch.py --root ../data --only droid   # the real-robot runs: their sets, DROID, pi05_droid
    python scripts/fetch.py --root ../data --only real_base   # abc_yam_real_v1: the 8 real parts and pi05_base

Lays out ``<root>/mirror/abc_sim_224/<name>/``, ``<root>/mirror/abc_130k/part_0k/``
and ``<root>/checkpoints/abc_yam_v3/99999/params/``. Needs ``huggingface_hub``
(``uv run --with huggingface_hub python scripts/fetch.py ...``). The data repo
is public; the checkpoints repo is gated, so the base parameters need
``HF_TOKEN=...`` (a read token whose account has accepted its terms).
"""

import argparse
from pathlib import Path

from huggingface_hub import snapshot_download

DATA_REPO = "qweiw/cdg-abc-data"
CHECKPOINT_REPO = "qweiw/cdg-checkpoints"
BASE = "abc_yam_v3/99999"
MIX = [  # the base's training mix, half of every batch
    "ball_tray_balancing", "conveyor_pick", "count_into_opaque_box", "grab_clutter",
    "lego_blocks_sorting", "multi_drawer_search", "nuts_bolts_sorting", "put_relative",
    "sim_inhand_transfer_the_item_to_other_side", "sim_set_up_chess_pieces_on_the_board",
    "sim_spell_abc", "sim_spell_agi", "sim_spell_cat", "sim_spell_fish", "sim_spell_xdof",
    "sim_spell_yam", "sim_throw_plastic_bottles_in_bin",
]  # fmt: skip
PARTS = [f"part_0{k}" for k in range(8)]
SETS = {  # the fine-tune datasets, by domain
    "pour": ["pour_gt_diverse100", "pour_gt_diverse_style100"],
    "hang_mug": [
        "hang_mug_mug6_gt_diverse1000", "hang_mug_mug6_gt_diverse_style1000",
        "hang_mug_mug6_gt1000", "hang_mug_mug6_gt_style1000",
    ],
    "sweep_only": ["sweep_only_gt_diverse150", "sweep_only_gt_diverse_style150"],
    # 2026-12-01: the programs made with the time + shape style ruler
    "both_stats": [
        "pour_both_stats100", "turn_mug_mug8_both_stats60", "sweep_only_both_stats150",
    ],
}  # fmt: skip
# Sets kept in another folder of the data repo than mirror/abc_sim_224/: fetched
# there and linked into <root>/mirror/abc_sim_224/ beside the rest.
ELSEWHERE = {name: "both_stats_v1/mirror/abc_sim_224" for name in SETS["both_stats"]}
# The real-robot (DROID, Franka) runs: their program data (both_stats_v1/mirror/qweiw/ in the
# data repo, linked into <root>/mirror/qweiw/), DROID 1.0.1 itself from its own public repo
# (lerobot/droid_1.0.1, about 386 GiB, into <root>/mirror/lerobot/droid_1.0.1) and openpi's
# pi05_droid base (qweiw/cdg-checkpoints pi05_droid/, into <root>/checkpoints/pi05_droid).
DROID_SETS = [
    "cdg-hook_toys_v2_program",
    "cdg-pack_toys_datafarm_program",
    # the time + shape ruler program's episodes (2026-12-02; whether to run them is decided later)
    "cdg-pack_toys_datafarm_program_aligned_v2_15hz",  # the aligned-v2 pack toys program at 15 Hz (2026-12-04)
    "cdg-pack_toys_datafarm_program_aligned_modify_15hz",  # the aligned-modify pack toys program at 15 Hz (2026-12-03)
    "cdg-hook_toys_v2_program_both_stats_15hz",  # re-collected at a true 15 Hz (2026-12-03)
    "cdg-hook_toys_v2_program_both_stats",
    "cdg-pack_toys_datafarm_program_both_stats",
]
DROID_REPO, DROID_BASE = "lerobot/droid_1.0.1", "pi05_droid"
# The real-data-only base abc_yam_real_v1 (2026-12-28): the eight real parts alone (no abc_sim_224 set)
# and openpi's pi05_base parameters (copied unchanged from gs://openpi-assets/checkpoints/pi05_base/params
# to qweiw/cdg-checkpoints pi05_base/params, into <root>/checkpoints/pi05_base/params).
REAL_BASE = "pi05_base"


def patterns(only: str | None) -> list[str]:
    """The mirror's folders to fetch, as allow patterns."""
    sets = [s for domain, names in SETS.items() if only in (None, domain) for s in names]
    return (
        [f"{ELSEWHERE.get(name, 'mirror/abc_sim_224')}/{name}/*" for name in MIX + sets]
        + [f"mirror/abc_130k/{part}/*" for part in PARTS]
    )


def link(root: Path) -> None:
    """Link the sets fetched into another folder into mirror/abc_sim_224/."""
    for name, folder in ELSEWHERE.items():
        target, place = root / folder / name, root / "mirror" / "abc_sim_224" / name
        if target.is_dir() and not place.exists():
            place.parent.mkdir(parents=True, exist_ok=True)
            place.symlink_to(target)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("../data"))
    parser.add_argument(
        "--only",
        choices=sorted([*SETS, "droid", "real_base"]),
        help="one domain's datasets (droid: the real-robot runs'; real_base: abc_yam_real_v1's parts and base)",
    )
    parser.add_argument("--check", action="store_true", help="list what is missing")
    args = parser.parse_args()
    root = args.root.resolve()
    if args.only == "droid":
        fetch_droid(root, args.check)
        return
    if args.only == "real_base":
        fetch_real_base(root, args.check)
        return
    if args.check:
        link(root)
        missing = []
        for name in MIX + [s for names in SETS.values() for s in names]:
            if not (root / "mirror" / "abc_sim_224" / name / "meta" / "info.json").is_file():
                missing.append(f"mirror/abc_sim_224/{name}")
        for part in PARTS:
            if not (root / "mirror" / "abc_130k" / part / "meta" / "info.json").is_file():
                missing.append(f"mirror/abc_130k/{part}")
        if not (root / "checkpoints" / BASE / "params").is_dir():
            missing.append(f"checkpoints/{BASE}/params")
        print("\n".join(missing) if missing else "everything is here")
        return
    snapshot_download(
        DATA_REPO,
        repo_type="dataset",
        allow_patterns=patterns(args.only),
        local_dir=root,
        max_workers=8,
    )
    link(root)
    snapshot_download(
        CHECKPOINT_REPO,
        repo_type="model",
        allow_patterns=[f"{BASE}/params/*"],
        local_dir=root / "checkpoints",
        max_workers=8,
    )
    print(f"fetched into {root}")


def fetch_droid(root: Path, check: bool) -> None:
    """The real-robot runs' data and base: their sets, DROID 1.0.1, pi05_droid."""
    places = [root / "mirror" / "qweiw" / n / "meta" / "info.json" for n in DROID_SETS]
    places += [root / "mirror" / DROID_REPO / "meta" / "info.json"]
    places += [root / "checkpoints" / DROID_BASE / "assets" / "droid" / "norm_stats.json"]
    if not check:
        snapshot_download(DATA_REPO, repo_type="dataset", local_dir=root, max_workers=8,
                          allow_patterns=[f"both_stats_v1/mirror/qweiw/{n}/*" for n in DROID_SETS])
        for name in DROID_SETS:
            target, place = root / "both_stats_v1" / "mirror" / "qweiw" / name, root / "mirror" / "qweiw" / name
            if target.is_dir() and not place.exists():
                place.parent.mkdir(parents=True, exist_ok=True)
                place.symlink_to(target)
        snapshot_download(CHECKPOINT_REPO, repo_type="model", local_dir=root / "checkpoints",
                          allow_patterns=[f"{DROID_BASE}/*"], max_workers=8)
        snapshot_download(DROID_REPO, repo_type="dataset", local_dir=root / "mirror" / DROID_REPO, max_workers=16)
    missing = [str(p.relative_to(root)) for p in places if not p.is_file()]
    print("\n".join(missing) if missing else f"the real-robot runs' data is all in {root}")


def fetch_real_base(root: Path, check: bool) -> None:
    """The real-data-only base's data: the eight abc_130k parts and pi05_base's parameters."""
    places = [root / "mirror" / "abc_130k" / part / "meta" / "info.json" for part in PARTS]
    places += [root / "checkpoints" / REAL_BASE / "params" / "_METADATA"]
    if not check:
        snapshot_download(DATA_REPO, repo_type="dataset", local_dir=root, max_workers=8,
                          allow_patterns=[f"mirror/abc_130k/{part}/*" for part in PARTS])
        snapshot_download(CHECKPOINT_REPO, repo_type="model", local_dir=root / "checkpoints",
                          allow_patterns=[f"{REAL_BASE}/params/*"], max_workers=8)
    missing = [str(p.relative_to(root)) for p in places if not p.is_file()]
    print("\n".join(missing) if missing else f"abc_yam_real_v1's data is all in {root}")


if __name__ == "__main__":
    main()
