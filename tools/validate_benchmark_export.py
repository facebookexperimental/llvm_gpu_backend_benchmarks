# (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

"""Validate exported benchmark corpus integrity using only the standard library.

Require complete, nonempty manifest coverage, matching architecture and case
identities, agreement with compile.json, and hashes matching artifact contents.
Reject missing kernels, ready-export failures, location remnants, and LLVM
modules missing required structure. Schema version 2 cases also have to
carry provenance that agrees with the case, the compiler's target and the
LLIR (``case_schema`` owns that contract); legacy cases without a schema
version are listed rather than failed, unless ``--require-current-schema``
says the selected scope has finished regenerating, and legacy cases still
carrying raw pointer values are listed under ``legacy_unsafe`` for the same
ratchet. This does not parse LLVM IR; verify_llir
provides deeper checks. The corpus stores only ``kernel.llir`` per case (the
LLVM-stage input); reference outputs are never stored.

Optional changed-file input checks benchmark scope and kernel/config pairing::

    fbpython validate_benchmark_export.py --arch gfx942 --out ../fbexperimental_triton_tlx_ops
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import re
import sys

try:
    from triton.benchmarks.tools.case_schema import (
        case_schema_problems,
        is_legacy_case,
        normalized_target_arch,
        raw_pointer_problems,
    )
except ImportError:
    # Plain python3: sibling file in the same directory.
    from case_schema import (  # pyrefly: ignore [missing-import]
        case_schema_problems,
        is_legacy_case,
        normalized_target_arch,
        raw_pointer_problems,
    )

BENCHMARKS_PREFIX = "fbcode/triton/benchmarks/fbexperimental_triton_tlx_ops"

_DBG_ATTACH_RE = re.compile(r"!dbg\s+!\d+")
_DI_DEF_RE = re.compile(r"^!\d+\s*=\s*(distinct\s+)?!DI")

_KERNEL_RE = re.compile(r"define amdgpu_kernel void @([a-zA-Z_][a-zA-Z0-9_]*)")
_PTX_KERNEL_RE = re.compile(r"define ptx_kernel void @([a-zA-Z_][a-zA-Z0-9_]*)")

# Assembled from pieces so this hand-written file does not carry the
# token and get classified as generated itself.
_GENERATED_TOKEN = "@" + "generated"
_KERNEL_FILES = ("kernel.llir",)


def _repo_rel(path: str) -> str:
    """Normalize a path to repo-relative form for scope checks."""
    path = path.replace(os.sep, "/")
    idx = path.find(BENCHMARKS_PREFIX)
    return path[idx:] if idx >= 0 else path


def check_benchmark_only(files: list[str], arch: str, scope: str = "") -> list[str]:
    """Return error strings for files outside the allowed benchmark subtree."""
    allowed = f"{BENCHMARKS_PREFIX}/{arch}/"
    if scope:
        allowed += scope.strip("/") + "/"
    problems = []
    for f in files:
        rel = _repo_rel(f)
        if not rel.startswith(allowed):
            problems.append(f"out of scope: {f} (must be under {allowed})")
    return problems


def _llir_loc_problems(filename: str, text: str) -> list[str]:
    """LLVM debug attachments and metadata in llir."""
    problems = []
    for i, line in enumerate(text.splitlines(), 1):
        if _DBG_ATTACH_RE.search(line):
            problems.append(f"{filename}:{i}: LLVM !dbg attachment")
        elif (
            _DI_DEF_RE.match(line)
            or line.startswith("!llvm.dbg.cu")
            or "@llvm.dbg." in line
        ):
            problems.append(f"{filename}:{i}: LLVM debug metadata")
    return problems


def find_generated_problems(filename: str, text: str) -> list[str]:
    """Return a problem when an exported kernel file lacks the marker."""
    if filename in _KERNEL_FILES and _GENERATED_TOKEN not in text:
        return [f"{filename}: missing generated-file marker"]
    return []


def find_loc_problems(filename: str, text: str) -> list[str]:
    """Return loc/debug remnants in one artifact (empty when clean)."""
    if filename == "kernel.llir":
        return _llir_loc_problems(filename, text)
    return []


def check_llir_structure(text: str, arch: str = "gfx950") -> list[str]:
    """Well-formed LLVM IR module for the arch; returns problem strings."""
    problems = []
    if "; ModuleID" not in text[:500] and "source_filename" not in text[:500]:
        problems.append("missing LLVM module header")
    if arch.startswith("sm"):
        # NVPTX LLIR from the MLIR LLVM dialect carries no target-triple
        # line; the ptx_kernel definitions are the arch marker.
        if not _PTX_KERNEL_RE.search(text):
            problems.append("no ptx_kernel definition")
    else:
        if not re.search(r'target triple = "amdgpu[\d.]*-amd-amdhsa"', text) and (
            'target triple = "amdgcn-amd-amdhsa"' not in text
        ):
            problems.append("missing amdgcn triple")
        if not _KERNEL_RE.search(text):
            problems.append("no amdgpu_kernel definition")
    if "target datalayout" not in text:
        problems.append("missing datalayout")
    for marker in ("tt.func", "#ttg", "ttg.", "// -----//"):
        if marker in text:
            problems.append(f"contains MLIR marker {marker!r}")
    return problems


def check_hashes(cdir: str) -> list[str]:
    """Verify compile.json sha256 entries match the files on disk."""
    problems = []
    path = os.path.join(cdir, "compile.json")
    if not os.path.isfile(path):
        return ["missing compile.json"]
    try:
        info = _load_json(path)
    except (OSError, ValueError) as error:
        return [f"invalid compile.json: {error}"]
    files = info.get("files")
    if not isinstance(files, dict) or "llir" not in files:
        return ["compile.json must record the llir file and its hash"]
    for stage, entry in files.items():
        if not isinstance(entry, dict):
            problems.append(f"invalid file record for {stage}")
            continue
        filename = entry.get("file")
        if (
            not isinstance(filename, str)
            or not filename
            or os.path.basename(filename) != filename
        ):
            problems.append(f"invalid filename for {stage}: {filename!r}")
            continue
        fpath = os.path.join(cdir, filename)
        if not os.path.isfile(fpath):
            problems.append(f"{entry.get('file')}: listed in compile.json but missing")
            continue
        with open(fpath, "rb") as f:
            digest = hashlib.sha256(f.read()).hexdigest()
        if digest != entry.get("sha256"):
            problems.append(f"{entry.get('file')}: sha256 mismatch (stage {stage})")
    return problems


def _load_json(path: str) -> dict:
    with open(path) as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"{path}: expected a JSON object")
    return value


def _winner_config_recoverable(raw) -> bool:
    """True when a stored winner_config parses to a config dict.

    Mirrors ``tuning_replay.parse_winner_config`` (this tool is stdlib-only
    and must not import the replay machinery): canonical JSON first, then
    a Python dict literal. Opaque ``"<...Config object at 0x...>"`` strings
    carry no config data and are unrecoverable.
    """
    if raw is None:
        return True
    if isinstance(raw, dict):
        return True
    if not isinstance(raw, str) or not raw.strip():
        return False
    for parse in (json.loads, ast.literal_eval):
        try:
            config = parse(raw)
        except (ValueError, SyntaxError, TypeError):
            continue
        return isinstance(config, dict)
    return False


def find_object_id_problems(record: dict) -> list[str]:
    """Fields that would store a Python object id instead of a descriptor."""
    problems = []
    launch, extra = record.get("launch"), record.get("extra")
    if isinstance(launch, dict) and "grid_repr" in launch:
        problems.append("launch.grid_repr stores an object repr; record launch.grid")
    winner = extra.get("winner_config") if isinstance(extra, dict) else None
    if not _winner_config_recoverable(winner):
        problems.append(
            "winner_config is not a recoverable tuning selection; "
            "retune this target to establish one before publishing"
        )
    return problems


def _manifest_entry(entry: dict, cases: dict, arch: str) -> tuple[tuple, list[str]]:
    key = tuple(entry.get(field) for field in ("source", "target", "case"))
    if not all(isinstance(part, str) and part for part in key):
        return (), ["manifest artifact has an invalid source, target, or case"]
    key = tuple(str(part) for part in key)
    name = "/".join(key)
    if key not in cases:
        return key, [f"{name}: manifest case is missing from the output"]
    info = cases[key]
    problems = []
    if entry.get("arch", arch) != arch or info.get("arch", arch) != arch:
        problems.append(f"{name}: architecture mismatch")
    # `arch` is what the exporter was asked for; `target_arch` is what the
    # compiler actually targeted. Only the second catches a corpus compiled
    # for the build host and filed under another architecture.
    for record in (entry, info):
        # Legacy records may not carry a target at all; case_schema is what
        # makes it required, and only for version 2.
        target_arch = normalized_target_arch(record.get("target_arch"))
        if target_arch is not None and target_arch != arch:
            problems.append(
                f"{name}: compiled for {target_arch!r}, filed under {arch!r}"
            )
            break
    problems.extend(
        f"{name}: manifest {problem}"
        for problem in case_schema_problems(entry, expected_arch=arch)
    )
    if (entry.get("schema_version"), entry.get("provenance")) != (
        info.get("schema_version"),
        info.get("provenance"),
    ):
        problems.append(
            f"{name}: manifest schema_version/provenance disagree with compile.json"
        )
    if not entry.get("files") or entry.get("files") != info.get("files"):
        problems.append(f"{name}: manifest file records disagree with compile.json")
    problems.extend(f"{name}: {problem}" for problem in find_object_id_problems(entry))
    return key, problems


def _manifest_coverage(
    artifacts: list, cases: dict, arch: str, source: str, target: str
) -> list[str]:
    problems = []
    seen = set()
    for entry in artifacts:
        if not isinstance(entry, dict):
            problems.append("invalid manifest artifact")
            continue
        if source and entry.get("source") != source:
            continue
        if target and entry.get("target") != target:
            continue
        key, errors = _manifest_entry(entry, cases, arch)
        problems.extend(errors)
        if key in seen:
            problems.append(f"duplicate manifest artifact: {key}")
        if key:
            seen.add(key)
    for key in cases.keys() - seen:
        problems.append(f"output case is absent from manifest: {'/'.join(key)}")
    if not cases:
        problems.append("output contains no kernel cases")
    return problems


def manifest_compile_only_targets(manifest: dict) -> set[tuple[str, str]]:
    """(source, target) pairs the manifest says compiled compile-only.

    The per-recipe profile-hash map is the manifest-aware per-case kind
    read path: once `kind` leaves the records, this map is what still
    says which recipes compiled without a device. It is per
    (source, target), not per case -- mixed trees (a live re-export over
    part of a compile-only tree, or the reverse) are a supported state,
    so the map can never be a per-case default. The record's own
    `reported_arch_id` nullability (see case_schema) stays the per-case
    ground truth; this set only says which recipes the manifest claims.
    Malformed maps yield the empty set instead of raising: shape
    problems belong to `_profile_hash_problems`.
    """
    hashes = manifest.get("compile_only_profile_hashes")
    if not isinstance(hashes, dict):
        return set()
    return {
        (source, target)
        for source, targets in hashes.items()
        if isinstance(source, str) and isinstance(targets, dict)
        for target in targets
        if isinstance(target, str)
    }


def _profile_hash_problems(manifest: dict, artifacts: list) -> list[str]:
    """Per-recipe compile-only profile hashes have to name recipes that exist."""
    hashes = manifest.get("compile_only_profile_hashes")
    if hashes is None:
        return []
    if not isinstance(hashes, dict):
        return ["compile_only_profile_hashes must be an object by source"]
    recipes = {
        (a.get("source"), a.get("target")) for a in artifacts if isinstance(a, dict)
    }
    problems = []
    for source, targets in hashes.items():
        if not isinstance(targets, dict) or not targets:
            problems.append(
                f"compile_only_profile_hashes.{source} must name at least one recipe"
            )
            continue
        for target, digest in targets.items():
            if (
                not isinstance(digest, str)
                or re.fullmatch(r"[0-9a-f]{64}", digest) is None
            ):
                problems.append(
                    f"compile_only_profile_hashes {source}/{target} isn't a SHA-256"
                )
            if (source, target) not in recipes:
                problems.append(
                    f"compile_only_profile_hashes names {source}/{target}, "
                    "which the manifest doesn't carry"
                )
    # A hash with no compile-only-dispatching case filed under it is
    # stale: the writer sets the hash exactly when a run files a
    # non-failed compile-only entry, and clears it when a live run
    # covers the recipe. Mixed targets pass with a single
    # compile-only record, so partial live re-exports don't trip this.
    by_recipe: dict[tuple, list] = {}
    for artifact in artifacts:
        if isinstance(artifact, dict):
            by_recipe.setdefault(
                (artifact.get("source"), artifact.get("target")), []
            ).append(artifact)
    for source, target in sorted(manifest_compile_only_targets(manifest)):
        if (source, target) not in recipes:
            continue  # Already reported as a dangling name above.
        if not any(
            isinstance(entry.get("provenance"), dict)
            and entry["provenance"].get("reported_arch_id") is None
            for entry in by_recipe.get((source, target), [])
        ):
            problems.append(
                f"compile_only_profile_hashes names {source}/{target}, "
                "but no filed case dispatches compile-only (stale hash?)"
            )
    return problems


def _manifest_problems(
    out_root: str, arch: str, cases: dict, source: str, target: str
) -> list[str]:
    try:
        manifest = _load_json(os.path.join(out_root, arch, "manifest.json"))
    except (OSError, ValueError) as error:
        return [f"invalid manifest.json: {error}"]
    problems = []
    if manifest.get("arch") != arch:
        problems.append(
            "manifest architecture does not match the requested architecture"
        )
    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, list) or not artifacts:
        return problems + ["manifest must contain exported artifacts"]
    problems.extend(_manifest_coverage(artifacts, cases, arch, source, target))
    problems.extend(_profile_hash_problems(manifest, artifacts))
    for failure in manifest.get("failures", []):
        if failure.get("status") not in ("provisional", "skipped"):
            problems.append(f"ready target failed: {failure.get('target')}")
    return problems


def _iter_case_dirs(out_root: str, arch: str, source: str, target: str):
    """Yield (source, target, case, casedir) under <out>/<arch>[/source[/target]]."""
    walk_root = os.path.join(out_root, arch)
    if not os.path.isdir(walk_root):
        return
    for dirpath, _dirnames, filenames in os.walk(walk_root):
        if not (
            "compile.json" in filenames
            or any(name.startswith("kernel.") for name in filenames)
        ):
            continue
        rel = os.path.relpath(dirpath, os.path.join(out_root, arch))
        parts = rel.split(os.sep)
        if len(parts) != 3:
            continue
        if source and parts[0] != source:
            continue
        if target and parts[1] != target:
            continue
        yield parts[0], parts[1], parts[2], dirpath


def _list_legacy(report: dict, name: str, info: dict) -> None:
    if info and is_legacy_case(info):
        report["legacy"].append(name)
        if raw_pointer_problems(info.get("launch")):
            report["legacy_unsafe"].append(name)


def validate_tree(
    out_root: str,
    arch: str,
    source: str = "",
    target: str = "",
    *,
    require_current_schema: bool = False,
) -> dict:
    """Run checks 2+3 over an export tree. Returns a JSON-serializable report.

    ``legacy`` names the cases that predate schema version 2, and
    ``legacy_unsafe`` the subset still carrying raw pointer values. Neither
    fails an ordinary run -- a partial regeneration leaves most of a tree
    legacy, and breaking unrelated scopes wouldn't scrub a single address --
    while ``require_current_schema`` is how a finished scope stops accepting
    them. Replay never waits for the ratchet: it refuses raw or undeclared
    pointer tables unconditionally.
    """
    report: dict = {
        "cases": 0,
        "ok": 0,
        "failures": {},
        "legacy": [],
        "legacy_unsafe": [],
    }
    cases = {}
    for s, t, case, cdir in _iter_case_dirs(out_root, arch, source, target):
        name = f"{s}/{t}/{case}"
        problems = []
        llir = None
        for filename in _KERNEL_FILES:
            fpath = os.path.join(cdir, filename)
            if not os.path.isfile(fpath):
                continue
            with open(fpath) as f:
                text = f.read()
            if filename == "kernel.llir":
                llir = text
            problems.extend(find_loc_problems(filename, text))
            problems.extend(find_generated_problems(filename, text))
        llir_path = os.path.join(cdir, "kernel.llir")
        if llir is not None:
            problems.extend(check_llir_structure(llir, arch))
        problems.extend(check_hashes(cdir))
        if not os.path.isfile(llir_path):
            problems.append("missing kernel.llir")
        try:
            info = _load_json(os.path.join(cdir, "compile.json"))
        except (OSError, ValueError):
            info = {}
        key = (info.get("source", s), info.get("target", t), info.get("case", case))
        problems.extend(find_object_id_problems(info))
        _list_legacy(report, name, info)
        if info:
            problems.extend(
                case_schema_problems(
                    info,
                    expected_arch=arch,
                    llir=llir,
                    require_current=require_current_schema,
                )
            )
        if not all(isinstance(part, str) and part for part in key):
            problems.append("invalid compile.json case identity")
        elif key in cases:
            problems.append("duplicate output case identity")
        else:
            cases[key] = info
        report["cases"] += 1
        if problems:
            report["failures"][name] = problems
        else:
            report["ok"] += 1
    report["legacy"].sort()
    report["legacy_unsafe"].sort()
    manifest_problems = _manifest_problems(out_root, arch, cases, source, target)
    if manifest_problems:
        report["failures"]["manifest.json"] = manifest_problems
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Validate a benchmark export.")
    parser.add_argument(
        "--arch",
        required=True,
        choices=["gfx950", "gfx942", "gfx1250", "sm90", "sm100"],
    )
    parser.add_argument("--out", required=True, help="export root (parent of <arch>)")
    parser.add_argument(
        "--source", default="", help="limit to one source (e.g. tlx_ops)"
    )
    parser.add_argument("--target", default="", help="limit to one op (e.g. mm)")
    parser.add_argument(
        "--require-current-schema",
        action="store_true",
        help="fail legacy cases without schema_version 2 provenance in the "
        "selected scope, instead of listing them",
    )
    parser.add_argument(
        "--changed-files",
        default="",
        help="file with repo-relative changed paths (one per line) for the benchmark-only gate",
    )
    args = parser.parse_args(argv)

    failed = False
    if args.changed_files:
        with open(args.changed_files) as f:
            files = [line.strip() for line in f if line.strip()]
        scope = f"{args.source}/{args.target}".strip("/") if args.source else ""
        scope_problems = check_benchmark_only(files, args.arch, scope)
        if scope_problems:
            print(f"[validate] BENCHMARK-ONLY FAIL ({len(scope_problems)} files):")
            for p in scope_problems[:20]:
                print(f"  {p}")
            failed = True
        else:
            print(f"[validate] benchmark-only OK ({len(files)} files)")
        # Kernel + config pairing: each touched case dir needs both.
        dirs: dict[str, set[str]] = {}
        for f in files:
            rel = _repo_rel(f)
            prefix = f"{BENCHMARKS_PREFIX}/{args.arch}/"
            if rel.startswith(prefix):
                parts = rel.removeprefix(prefix).split("/")
                if len(parts) == 4:
                    key = "/".join(parts[:-1])
                    dirs.setdefault(key, set()).add(parts[-1])
        for key in sorted(dirs):
            names = dirs[key]
            has_kernel = any(n.startswith("kernel.") for n in names)
            has_config = "compile.json" in names
            status = "OK" if has_kernel and has_config else "INCOMPLETE"
            if status != "OK":
                failed = True
            print(f"[validate] {status} {key}: {sorted(names)}")

    report = validate_tree(
        args.out,
        args.arch,
        args.source,
        args.target,
        require_current_schema=args.require_current_schema,
    )
    n_failed = len(report["failures"])
    print(
        f"[validate] cases={report['cases']} ok={report['ok']} failed={n_failed} "
        f"legacy={len(report['legacy'])}",
        flush=True,
    )
    if report["legacy"] and not args.require_current_schema:
        print(
            "[validate] WARNING legacy cases without schema_version 2 "
            f"provenance: {len(report['legacy'])} "
            f"(e.g. {', '.join(report['legacy'][:5])}); "
            "--require-current-schema fails them"
        )
    if report["legacy_unsafe"] and not args.require_current_schema:
        print(
            "[validate] WARNING legacy cases carrying raw pointer values, "
            f"which replay refuses: {len(report['legacy_unsafe'])} "
            f"({', '.join(report['legacy_unsafe'][:5])}); re-export them "
            "with declared buffers"
        )
    for name in sorted(report["failures"])[:20]:
        print(f"[validate] FAIL {name}:")
        for p in report["failures"][name][:10]:
            print(f"    {p}")
    return 1 if (failed or n_failed) else 0


if __name__ == "__main__":
    sys.exit(main())
