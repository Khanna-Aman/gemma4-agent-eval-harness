"""Pre-submission static validator for Gemma 4 ADK agent bundles and archives.

Runs 9 deterministic hygiene and scorer-safety checks on a bundle directory or zip:
  1. Single root agent.yaml; no other YAML declares a `model:` field.
  2. Exactly one allowed Gemma 4 base model across all declarations.
  3. Allowed file extensions only; no dotfiles, __pycache__, .pyc, symlinks, or zip dirs; < 3 GiB.
  4. Lowercase kebab-case skill folder names and SKILL.md names.
  5. No `{` or `}` braces in prompts outside `{problem_description}` and `{hints?}`.
  6. Every declared tool is on the verified scalar-argument allowlist (blocks array-arg tools
     like `get_code_subgraph` and `run_skill_script` that can trigger vLLM parser freezes).
  7. Adapter names never contain the model identifier or `gemma4` / `gemma-4`.
  8. `eval_config.yaml` sets all four budget keys to finite positive numbers (ints for counts/timeouts).
  9. `generate_content_config` sets `max_output_tokens` in (0, 8192] and `thinking_budget >= 0`.
"""

from __future__ import annotations

import io
import json
import math
import re
import zipfile
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

import yaml

ALLOWED_EXT: frozenset[str] = frozenset({".yaml", ".yml", ".md", ".txt", ".py", ".json", ".safetensors"})
ALLOWED_MODELS: frozenset[str] = frozenset(
    {
        "gemma-4-31b-it-qat-w4a16-ct",
        "gemma-4-12b-it-qat-w4a16-ct",
        "gemma-4-e4b-it-qat-w4a16-ct",
        "gemma-4-e2b-it-qat-w4a16-ct",
    }
)
ARRAY_ARG_TOOLS: frozenset[str] = frozenset({"get_code_subgraph", "run_skill_script"})
SCALAR_TOOLS: frozenset[str] = frozenset(
    {
        "run_command",
        "read_file",
        "edit_file",
        "write_file",
        "get_status",
        "submit_patch",
        "get_code_neighbors",
        "search_similar_code",
    }
)
PROMPT_KEYS: tuple[str, ...] = ("instruction", "global_instruction", "static_instruction", "description")
BUDGET_KEYS: tuple[str, ...] = ("timeout_seconds", "max_tool_calls", "max_time_minutes", "max_turns")
ALLOWED_PLACEHOLDERS: frozenset[str] = frozenset({"{problem_description}", "{hints?}"})
KEBAB_RE = re.compile(r"[a-z0-9]+(-[a-z0-9]+)*")
MAX_BYTES = 3 * 1024**3


class _Include(str):
    """YAML `!include` scalar marker."""


class _BundleLoader(yaml.SafeLoader):
    pass


def _construct_include(loader: yaml.SafeLoader, node: yaml.ScalarNode) -> _Include:
    return _Include(loader.construct_scalar(node))


_BundleLoader.add_constructor("!include", _construct_include)


@dataclass(frozen=True)
class CheckResult:
    """Result of one named static check."""

    name: str
    passed: bool
    detail: dict[str, Any]


@dataclass(frozen=True)
class ValidationReport:
    """Complete 9-check validation report for one bundle directory or zip."""

    target: str
    passed: bool
    checks: dict[str, CheckResult]
    notes: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "target": self.target,
            "pass": self.passed,
            "checks": {k: {"pass": v.passed, "detail": v.detail} for k, v in self.checks.items()},
            "notes": list(self.notes),
        }


def _read_tree(target: Path) -> tuple[dict[str, bytes], list[str], list[str]]:
    files: dict[str, bytes] = {}
    problems: list[str] = []
    notes: list[str] = []
    if target.is_dir():
        for p in sorted(target.rglob("*")):
            rel = p.relative_to(target).as_posix()
            if p.is_symlink():
                problems.append(f"symlink: {rel}")
            elif p.is_file():
                files[rel] = p.read_bytes()
    elif zipfile.is_zipfile(target):
        with zipfile.ZipFile(target) as z:
            for info in z.infolist():
                if info.is_dir():
                    problems.append(f"directory entry in zip: {info.filename}")
                    continue
                mode = (info.external_attr >> 16) & 0o170000
                if mode == 0o120000:
                    problems.append(f"symlink in zip: {info.filename}")
                files[info.filename] = z.read(info)
            notes.append(f"zip entries: {[i.filename for i in z.infolist()]}")
    else:
        problems.append(f"not a folder or zip: {target}")
    return files, problems, notes


def _walk_keys(d: Any, keys: tuple[str, ...], path: str = "") -> Iterator[tuple[str, Any]]:
    if isinstance(d, dict):
        for k, v in d.items():
            p = f"{path}.{k}" if path else str(k)
            if k in keys:
                yield p, v
            if isinstance(v, (dict, list)):
                yield from _walk_keys(v, keys, p)
    elif isinstance(d, list):
        for i, v in enumerate(d):
            yield from _walk_keys(v, keys, f"{path}[{i}]")


def _prompt_texts(files: dict[str, bytes], parsed: dict[str, Any]) -> dict[str, str]:
    out = {
        k: v.decode("utf-8", "replace")
        for k, v in files.items()
        if PurePosixPath(k).suffix in (".md", ".txt")
    }
    for k, d in parsed.items():
        for p, v in _walk_keys(d, PROMPT_KEYS):
            if isinstance(v, _Include):
                inc = (PurePosixPath(k).parent / v).as_posix()
                if inc in files and inc not in out:
                    out[inc] = files[inc].decode("utf-8", "replace")
            elif isinstance(v, str):
                out[f"{k}#{p}"] = v
    return out


def validate_bundle(target: str | Path) -> ValidationReport:
    """Validate an agent bundle directory or zip against all 9 scorer-safety checks."""
    path = Path(target)
    files, problems, notes = _read_tree(path)
    checks: dict[str, CheckResult] = {}

    def record(name: str, ok: bool, detail: dict[str, Any]) -> None:
        checks[name] = CheckResult(name=name, passed=bool(ok), detail=detail)

    # Check 3: file hygiene
    bad_ext = [k for k in files if PurePosixPath(k).suffix not in ALLOWED_EXT]
    dot = [k for k in files if any(part.startswith(".") for part in PurePosixPath(k).parts)]
    cache = [k for k in files if "__pycache__" in k or k.endswith(".pyc")]
    total = sum(len(v) for v in files.values())
    record(
        "3_files",
        not (bad_ext or dot or cache or problems) and total < MAX_BYTES,
        {
            "n_files": len(files),
            "total_bytes": total,
            "bad_extension": bad_ext,
            "dotfiles": dot,
            "pycache": cache,
            "tree_problems": problems,
        },
    )

    # Parse YAML files
    parsed: dict[str, Any] = {}
    yaml_errors: dict[str, str] = {}
    for k, v in files.items():
        if PurePosixPath(k).suffix in (".yaml", ".yml"):
            try:
                parsed[k] = yaml.load(io.StringIO(v.decode("utf-8")), Loader=_BundleLoader)
            except Exception as exc:
                yaml_errors[k] = str(exc)

    # Check 1: single root agent.yaml
    roots = [k for k in files if k in ("agent.yaml", "root_agent.yaml")]
    declaring = sorted(k for k, d in parsed.items() if isinstance(d, dict) and "model" in d)
    record(
        "1_root_config",
        roots == ["agent.yaml"] and declaring == ["agent.yaml"] and not yaml_errors,
        {"root_configs": roots, "yaml_declaring_model": declaring, "yaml_errors": yaml_errors},
    )

    # Check 2: allowed base model
    models = sorted({str(d["model"]) for d in parsed.values() if isinstance(d, dict) and "model" in d})
    record("2_model", len(models) == 1 and models[0] in ALLOWED_MODELS, {"models": models})
    model = models[0] if len(models) == 1 else ""

    # Check 4: kebab-case skills
    skill_dirs = sorted(
        {
            PurePosixPath(k).parts[1]
            for k in files
            if PurePosixPath(k).parts[:1] == ("skills",) and len(PurePosixPath(k).parts) > 2
        }
    )
    bad_skills = [s for s in skill_dirs if not KEBAB_RE.fullmatch(s)]
    for k, v in files.items():
        if PurePosixPath(k).name == "SKILL.md":
            m = re.search(r"^name:\s*(\S+)", v.decode("utf-8", "replace"), re.M)
            if m and not KEBAB_RE.fullmatch(m.group(1).strip("'\"")):
                bad_skills.append(f"{k}: name {m.group(1)}")
    record("4_skill_names", not bad_skills, {"skills": skill_dirs, "bad": bad_skills})

    # Check 5: prompt braces
    texts = _prompt_texts(files, parsed)
    brace_hits: dict[str, list[str]] = {}
    for k, t in texts.items():
        hits = [m.group(0) for m in re.finditer(r"\{[^{}\n]*\}|[{}]", t)]
        bad = [h for h in hits if h not in ALLOWED_PLACEHOLDERS]
        if bad:
            brace_hits[k] = bad
    record("5_prompt_braces", not brace_hits, {"files_checked": sorted(texts), "bad": brace_hits})

    # Check 6: scalar tools only
    tools: dict[str, list[str]] = {}
    for k, d in parsed.items():
        for p, v in _walk_keys(d, ("tools",)):
            if isinstance(v, list):
                tools[f"{k}#{p}"] = [t if isinstance(t, str) else json.dumps(t, default=str) for t in v]
    array_tools = {k: [t for t in v if t in ARRAY_ARG_TOOLS] for k, v in tools.items()}
    array_tools = {k: v for k, v in array_tools.items() if v}
    unverified = {
        k: [t for t in v if t not in ARRAY_ARG_TOOLS and t not in SCALAR_TOOLS] for k, v in tools.items()
    }
    unverified = {k: v for k, v in unverified.items() if v}
    has_skills = bool(skill_dirs) or any(
        True for d in parsed.values() for _p, v in _walk_keys(d, ("skills",)) if v
    )
    record(
        "6_no_array_arg_tools",
        not array_tools and not unverified and not has_skills,
        {
            "tools": tools,
            "array_arg_tools": array_tools,
            "not_verified_scalar": unverified,
            "skills_declared": has_skills,
        },
    )

    # Check 7: adapter naming
    adapter_names = sorted(
        {
            PurePosixPath(k).parts[1]
            for k in files
            if PurePosixPath(k).parts[:1] == ("adapters",) and len(PurePosixPath(k).parts) > 2
        }
    )
    adapter_refs = sorted(
        {str(d["adapter"]) for d in parsed.values() if isinstance(d, dict) and d.get("adapter")}
    )
    bad_adapters = [
        a
        for a in set(adapter_names) | set(adapter_refs)
        if "gemma4" in a.lower() or "gemma-4" in a.lower() or (model and model.lower() in a.lower())
    ]
    record(
        "7_adapter_names",
        not bad_adapters,
        {"adapter_dirs": adapter_names, "adapter_refs": adapter_refs, "bad": bad_adapters},
    )

    # Check 8: eval_config budgets
    ec = parsed.get("eval_config.yaml") or parsed.get("eval_config.yml")
    section = ec.get("evaluation", ec) if isinstance(ec, dict) else None
    vals = {k: (section or {}).get(k) for k in BUDGET_KEYS}
    ok8 = isinstance(section, dict) and all(
        isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v > 0
        for v in vals.values()
    )
    if ok8:
        ok8 = all(
            isinstance(v, (int, float)) and float(v) == int(v)
            for v in (vals["timeout_seconds"], vals["max_tool_calls"], vals["max_turns"])
        )
    record("8_eval_config", ok8, vals)

    # Check 9: generation config
    gens: dict[str, Any] = {}
    for k, d in parsed.items():
        if not (isinstance(d, dict) and "model" in d):
            continue
        g = d.get("generate_content_config")
        if isinstance(g, _Include):
            inc = (PurePosixPath(k).parent / g).as_posix()
            g = parsed.get(inc)
        gens[k] = g
    ok9 = bool(gens)
    for g in gens.values():
        if not isinstance(g, dict):
            ok9 = False
            continue
        mo = g.get("max_output_tokens")
        tb = (g.get("thinking_config") or {}).get("thinking_budget")
        if (
            not isinstance(mo, int)
            or isinstance(mo, bool)
            or not (0 < mo <= 8192)
            or not isinstance(tb, int)
            or isinstance(tb, bool)
            or tb < 0
        ):
            ok9 = False
    record("9_generation", ok9, gens)

    return ValidationReport(
        target=str(path),
        passed=all(c.passed for c in checks.values()),
        checks=checks,
        notes=tuple(notes),
    )
