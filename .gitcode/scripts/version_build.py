"""Prepare one immutable wheel build plan per selected torch target."""

from functools import lru_cache

import argparse
import json
import os
import platform
import re
import shutil
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path


SOURCE_REPOSITORY = "https://gitcode.com/Ascend/pytorch.git"
CONFIG = Path(__file__).resolve().parents[1] / "config" / "wheel_build_targets.json"
BUILD_CONFIG = json.loads(CONFIG.read_text(encoding="utf-8"))
TORCH_WHEELS = BUILD_CONFIG["torch_wheel_versions"]
STAGING_ROOT = "pypi/packages/ascend/repos/pypi"
NUMBER = r"(?:0|[1-9][0-9]*)"


def resolve_ref(ref):
    """Accept a short branch or tag name, preferring the peeled commit for tags."""
    branch = f"refs/heads/{ref}"
    tag = f"refs/tags/{ref}"
    subprocess.run(["git", "check-ref-format", branch], check=True)
    peeled = tag + "^{}"
    result = subprocess.check_output(
        ["git", "ls-remote", "--exit-code", SOURCE_REPOSITORY, branch, tag, peeled],
        text=True,
    )
    refs = dict(line.split("\t")[::-1] for line in result.splitlines())
    if branch in refs and tag in refs:
        raise ValueError(f"Ambiguous branch and tag: {ref}")
    sha = refs.get(branch) or refs.get(peeled) or refs.get(tag, "")
    if not re.fullmatch(r"[0-9a-f]{40}", sha):
        raise ValueError(f"No source commit found for {ref}")
    return sha


def dispatch_plan(inputs, groups, day, resolve=resolve_ref):
    scheduled = inputs.get("TRIGGER_EVENT", "").lower() in {"schedule", "scheduler"}
    mode = "nightly" if scheduled else inputs.get("WHEEL_MODE") or "nightly"
    if mode not in {"nightly", "version"}:
        raise ValueError(f"Unknown build mode: {mode}")
    nightly = mode == "nightly"
    build_tag = "" if nightly else inputs.get("REQUESTED_WHEEL_BUILD_NUMBER", "").strip()
    if build_tag and not re.fullmatch(NUMBER, build_tag):
        raise ValueError("Build number must be zero or a positive integer")
    name = "master" if scheduled else inputs.get("GROUP") or "master"
    requested = "" if scheduled else inputs.get("TARGET", "").strip()
    plans = {}
    pinned = lru_cache(None)(resolve)
    if name not in groups:
        raise ValueError(f"Unknown group: {name}")
    configured = groups[name]
    targets = ["v" + item.strip().removeprefix("v") for item in requested.split(",")] if requested else list(configured)
    allowed = {**BUILD_CONFIG["manual_targets"].get(name, {}), **configured}
    for target in dict.fromkeys(targets):
        if target not in TORCH_WHEELS or target not in allowed:
            raise ValueError(f"Unsupported target or missing source ref: {name}/{target}")
        ref = allowed[target]
        base = target[1:]
        if nightly:
            prefix = f"{STAGING_ROOT}/nightly/torch-npu/"
            if name != "master":
                prefix += name + "/"
        else:
            prefix = f"{STAGING_ROOT}/torch-npu/{base}/"
        plan = {
            "group": name, "source_ref": ref, "sha": pinned(ref),
            "version": base + (f".dev{day}" if nightly else ""),
            "torch_wheel_version": TORCH_WHEELS[target], "prefix": prefix,
            "build_tag": "" if build_tag == "0" else build_tag,
            "generate_metadata": "false" if nightly else "true",
        }
        print(f"{target}: {ref} @ {plan['sha']}")
        plans[target] = plan
    return plans


def write_plans():
    day = datetime.now(timezone(timedelta(hours=8))).strftime("%Y%m%d")
    plans = dispatch_plan(os.environ, BUILD_CONFIG["groups"], day)
    Path("wheel-plan.json").write_text(json.dumps(plans), encoding="utf-8")
    with open(os.environ["ATOMGIT_OUTPUT"], "a", encoding="utf-8") as output:
        print("targets=" + ",".join(plans), file=output)


def package_version(plan, target, source):
    version = plan["version"]
    if plan["group"] == "master":
        return version
    base = target[1:]
    entries = (source / "version.txt").read_text(encoding="utf-8").splitlines()
    matches = [entry.strip() for entry in entries
               if re.fullmatch(re.escape(base) + rf"(?:\.post{NUMBER})?", entry.strip())]
    if len(matches) != 1:
        raise ValueError(f"Expected one entry for {base} in {plan['source_ref']}/version.txt: {matches}")
    source_version = matches[0]
    suffix = version[len(base):]
    return source_version + suffix


def prepare_source(plan, target, python_version):
    sha = plan["sha"]
    if not re.fullmatch(r"[0-9a-f]{40}", sha):
        raise ValueError("Missing or invalid pinned source SHA")
    print(f"Building {target} from {plan['source_ref']} at {sha}", flush=True)
    exists = subprocess.run(["git", "cat-file", "-e", f"{sha}^{{commit}}"], stderr=subprocess.DEVNULL)
    if exists.returncode:
        subprocess.run(["git", "fetch", "--no-tags", "--depth=1", SOURCE_REPOSITORY, sha], check=True)
    source = Path("wheel-source")
    subprocess.run(["git", "worktree", "add", "--detach", str(source), sha], check=True)
    helper = Path("tools/setup_helpers/version.py")
    if (source / helper).is_file():
        shutil.copyfile(helper, source / helper)
    abi = "cp" + python_version.replace(".", "")
    return {
        **plan,
        "version": package_version(plan, target, source),
        "wheel_tag": f"{abi}-{abi}-manylinux_2_28_{platform.machine()}",
    }


def prepare_wheel_source():
    target = os.environ["BUILD_TARGET"]
    plan = json.loads(Path("wheel-plan.json").read_text(encoding="utf-8"))[target]
    outputs = prepare_source(plan, target, os.environ["PY_VERSION"])
    with open(os.environ["ATOMGIT_OUTPUT"], "a", encoding="utf-8") as output:
        for key, value in outputs.items():
            print(f"{key}={value}", file=output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["plan", "prepare"])
    if parser.parse_args().command == "plan":
        write_plans()
    else:
        prepare_wheel_source()
