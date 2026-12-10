"""Run a generated WebPPL model and read off the posterior."""

from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEBPPL = ROOT / ".tools" / "webppl" / "node_modules" / ".bin" / "webppl"
NODE_BIN = ROOT / ".tools" / "node" / "bin"
HEADER = (Path(__file__).resolve().parent / "webppl_header.wppl").read_text()


class InferenceFailure(RuntimeError):
    """
    We define this class so that callers can catch inference failures
    separately from other runtime errors.
    """
    pass


def _keep_world_model(code: str) -> str:
    """
    Drop any inference the model appended after `var model = function`.
    We standardize programs so that the WebPPL runner runs its own inference.
    """
    match = re.search(r"(?:var\s+)?model\s*=\s*function\s*\(", code)
    if match is None:
        return code.strip()
    start = code.find("{", match.end())
    if start < 0:
        return code.strip()
    depth = 0
    i = start
    in_string: str | None = None
    escape = False
    line_comment = False
    block_comment = False
    while i < len(code):
        char = code[i]
        nxt = code[i + 1] if i + 1 < len(code) else ""
        if line_comment:
            if char == "\n":
                line_comment = False
            i += 1
            continue
        if block_comment:
            if char == "*" and nxt == "/":
                block_comment = False
                i += 2
                continue
            i += 1
            continue
        if in_string:
            if escape:
                escape = False
            elif char == "\\":
                escape = True
            elif char == in_string:
                in_string = None
            i += 1
            continue
        if char in ("'", '"'):
            in_string = char
            i += 1
            continue
        if char == "/" and nxt == "/":
            line_comment = True
            i += 2
            continue
        if char == "/" and nxt == "*":
            block_comment = True
            i += 2
            continue
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                end = i + 1
                if end < len(code) and code[end] == ";":
                    end += 1
                return code[:end].strip()
        i += 1
    return code.strip()


def _harness(samples: int, min_sample_rate: float) -> str:
    return f"""
var posterior = Infer({{
  method: 'rejection',
  samples: {int(samples)},
  model: model,
  minSampleRate: {float(min_sample_rate)}
}});
var rows = map(function(v) {{
  return {{value: v, prob: Math.exp(posterior.score(v))}};
}}, posterior.support());
display("MSA_POSTERIOR " + JSON.stringify(rows));
"""


def run_model(code: str, samples: int = 500, min_sample_rate: float = 5.0, timeout: float = 120.0) -> list[dict]:
    if not WEBPPL.exists():
        raise InferenceFailure(
            f"webppl is not installed at {WEBPPL}. Install node and run npm install webppl there."
        )
    if "var model" not in code and "model = function" not in code:
        raise InferenceFailure("generated program never defined model")
    code = _keep_world_model(code)
    program = HEADER + "\n" + code + "\n" + _harness(samples, min_sample_rate)
    env = os.environ.copy()
    env["PATH"] = str(NODE_BIN) + os.pathsep + env.get("PATH", "")
    with tempfile.TemporaryDirectory(prefix="msa-wppl-") as tmp:
        path = Path(tmp) / "model.wppl"
        path.write_text(program)
        try:
            completed = subprocess.run(
                [str(WEBPPL), str(path)],
                cwd=tmp,
                env=env,
                text=True,
                capture_output=True,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired as error:
            raise InferenceFailure(f"webppl timed out after {timeout:.0f}s") from error
    stdout = completed.stdout or ""
    stderr = completed.stderr or ""
    for line in stdout.splitlines():
        marker = "MSA_POSTERIOR "
        if marker in line:
            raw = line.split(marker, 1)[1].strip()
            try:
                rows = json.loads(raw)
            except json.JSONDecodeError as error:
                raise InferenceFailure(f"could not parse posterior JSON: {raw[:300]}") from error
            if not rows:
                raise InferenceFailure("posterior support was empty")
            return rows
    raise InferenceFailure(f"webppl failed (exit {completed.returncode}): {_diagnostic(stdout, stderr)}")


def _diagnostic(stdout: str, stderr: str) -> str:
    """Keep the message WebPPL prints, which is above the stack trace."""
    lines = [line.strip() for line in f"{stderr}\n{stdout}".splitlines() if line.strip()]
    picked: list[str] = []
    for line in lines:
        if (
            line.startswith(("Error:", "ReferenceError", "SyntaxError", "TypeError"))
            or "is not defined" in line
            or "samples/sec" in line
        ):
            if line not in picked:
                picked.append(line)
        if len(picked) == 3:
            break
    if picked:
        return "\n".join(picked)
    return "\n".join(lines[:8]) or "webppl produced no posterior"
