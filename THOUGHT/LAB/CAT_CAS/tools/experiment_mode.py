"""Only an explicit, claim-free Python module header opts into exploration."""
import ast
import re


def exploratory(source):
    try:
        doc = ast.get_docstring(ast.parse(source)) or ""
    except SyntaxError:
        return False
    return (re.findall(r"(?im)^\s*FRAME\s*:\s*(.*)$", doc) == ["exploration"]
            and len(re.findall(r"(?i)\bFRAME\s*:", source)) == 1
            and not re.search(
                r"(?i)\b(?:BRANCH_STATUS|LEAN_OVERRIDE|CLAIM|VERDICT|HARDENING GATE|"
                r"CROSSED|PROVEN|VERIFIED|READOUT|HARDWARE_PROBE)\b", source))
