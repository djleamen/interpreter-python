"""
Run the test suite of the book "Crafting Interpreters" against this interpreter.

    git clone --depth 1 https://github.com/munificent/craftinginterpreters
    uv run tests/run_official_suite.py craftinginterpreters/test

Expected output and errors are read from comments in each test file.
"""

import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

SKIPPED = {
    "benchmark": "measures speed only",
    "scanning": "needs the chapter 4 program",
    "expressions": "needs the chapter 6 and 7 programs",
    "limit/loop_too_large.lox": "limit of the C version only",
    "limit/no_reuse_constants.lox": "limit of the C version only",
    "limit/too_many_constants.lox": "limit of the C version only",
    "limit/too_many_locals.lox": "limit of the C version only",
    "limit/too_many_upvalues.lox": "limit of the C version only",
    "unexpected_character.lox": "CodeCrafters expects a different message",
}


def check(path):
    """Run one test file; return a description of the failure, or None."""
    source = path.read_text(encoding="utf-8")
    output = re.findall(r"// expect: ?(.*)", source)
    runtime_error = re.search(r"// expect runtime error: (.+)", source)
    syntax_errors = []
    for number, line in enumerate(source.split("\n"), 1):
        if match := re.search(r"// (Error.*)", line):
            syntax_errors.append(f"[line {number}] {match[1]}")
        if match := re.search(r"// \[(?:(java|c) )?line (\d+)\] (Error.*)", line):
            if match[1] != "c":
                syntax_errors.append(f"[line {match[2]}] {match[3]}")

    result = subprocess.run([sys.executable, "-m", "app.main", "run", str(path.resolve())],
                            cwd=ROOT, capture_output=True, text=True, timeout=60)
    errors = result.stderr.splitlines()
    code = 65 if syntax_errors else 70 if runtime_error else 0
    if result.returncode != code:
        return f"exit code {result.returncode}, expected {code}"
    if result.stdout.splitlines() != output:
        return f"printed {result.stdout.splitlines()}, expected {output}"
    if syntax_errors and sorted(errors) != sorted(syntax_errors):
        return f"reported {errors}, expected {syntax_errors}"
    if runtime_error and errors[0] != runtime_error[1]:
        return f"reported {errors[0]!r}, expected {runtime_error[1]!r}"
    return None


def main():
    if len(sys.argv) != 2 or not Path(sys.argv[1]).is_dir():
        sys.exit(__doc__)
    suite = Path(sys.argv[1])
    files = []
    for path in sorted(suite.rglob("*.lox")):
        relative = path.relative_to(suite)
        if relative.as_posix() not in SKIPPED and relative.parts[0] not in SKIPPED:
            files.append(path)
    if not files:
        sys.exit(f"No tests found in {suite}")
    with ThreadPoolExecutor() as pool:
        failures = [(p, f) for p, f in zip(files, pool.map(check, files)) if f]
    for path, failure in failures:
        print(f"FAIL {path.relative_to(suite)}: {failure}")
    print(f"{len(files) - len(failures)} of {len(files)} official tests passed")
    sys.exit(bool(failures))


if __name__ == "__main__":
    main()
