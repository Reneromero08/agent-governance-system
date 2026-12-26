"""Check standalone Lean #print axioms output with the Lab's pinned FormalGen rules."""
import os
from pathlib import Path
import re
import subprocess


def compiler(version):
    from FORMALGEN.formalgen import lean_certifier as cert

    if cert.pinned_lean_version() != version:
        raise ValueError(f"Expected the shared Lean {version} pin")
    binary = cert.find_lean_binary()
    if not binary:
        raise RuntimeError(f"Verified Lean {version} binary unavailable")
    return binary


def checked_names(source, result):
    """Require every requested declaration, in order, with no extra diagnostics."""
    from FORMALGEN.formalgen.lean_certifier import _parse_axiom_output

    if result.returncode or result.stderr.strip():
        raise ValueError(f"Lean exited {result.returncode}: {(result.stderr or result.stdout)[:500]}")
    expected = re.findall(r"^\s*#print\s+axioms\s+(\S+)", source, re.MULTILINE)
    names, errors = _parse_axiom_output(result.stdout)
    if errors:
        raise ValueError(errors[0])
    if (not expected or len(names) != len(expected) or len(set(names)) != len(names)
            or any(actual != name and not actual.endswith("." + name)
                   for actual, name in zip(names, expected))):
        raise ValueError(f"Lean declaration mismatch: expected {expected}, got {names}")
    return names


def compile_source(binary, source, *, imports=None, output=None):
    """Return raw diagnostics for comparison. A zero exit alone never certifies a proof."""
    env = dict(os.environ)
    env.pop("LEAN_PATH", None)
    argv = [binary, "--stdin"]
    if imports is not None:
        env["LEAN_PATH"] = str(imports)
    if output is not None:
        if not re.fullmatch(r"\w+", output) or imports is None:
            raise ValueError("Expected a module name and build directory")
        dest = Path(imports) / (output + ".olean")
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(dest)
        argv.extend(["-o", str(dest)])
    return subprocess.run(argv, input=source, capture_output=True, text=True, env=env)


def check(binary, data, *, imports=None, output=None):
    """Compile reviewed bytes. Only an explicit fresh build directory gets an olean."""
    source = data.decode("utf-8")
    result = compile_source(binary, source, imports=imports, output=output)
    return checked_names(source, result)
