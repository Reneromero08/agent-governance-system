import os
import re
import json
import jsonschema
from typing import Dict, Any, Optional, List

_FRONTMATTER_BOUNDARY = "---"


def _parse_scalar(value: str) -> Any:
    value = value.strip()
    if value in ("null", "Null", "NULL", "~", ""):
        return None
    if (value.startswith('"') and value.endswith('"')) or (value.startswith("'") and value.endswith("'")):
        return value[1:-1]
    if value.startswith("[") and value.endswith("]"):
        try:
            return json.loads(value.replace("'", '"'))
        except json.JSONDecodeError:
            items = value[1:-1].split(",")
            return [i.strip().strip("'\"") for i in items if i.strip()]
    return value


def extract_yaml_frontmatter(content: str) -> Dict[str, Any]:
    """
    Extract YAML frontmatter from a Markdown file.

    Supports a conservative subset used by this repo:
      - key: value scalars (strings, null)
      - key: [a, b, c] inline lists
    """
    lines = content.splitlines()
    if not lines:
        return {}
    if lines[0].strip() != _FRONTMATTER_BOUNDARY:
        return {}

    meta: Dict[str, Any] = {}
    for line in lines[1:]:
        if line.strip() == _FRONTMATTER_BOUNDARY:
            break
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = re.match(r"^([A-Za-z_][A-Za-z0-9_-]*):\s*(.*)$", stripped)
        if not match:
            continue
        key = match.group(1).strip()
        raw = match.group(2).strip()
        meta[key] = _parse_scalar(raw)
    return meta


def extract_markdown_metadata(content: str) -> Dict[str, Any]:
    """
    Extracts metadata from top of a Markdown file.
    Looks for lines like **Key:** Value or **Key:** [val1, val2]
    Also handles bare 'Version: 1.0.0' without asterisks.
    """
    metadata = {}

    # Prefer YAML frontmatter when present (used by ADRs/skills in this repo).
    # This is a "real fix" for schema validation: schemas require fields that live in frontmatter.
    try:
        metadata.update(extract_yaml_frontmatter(content))
    except Exception:
        # Fall back to markdown metadata extraction below.
        pass
    
    # We only look at the first 50 lines to avoid parsing the whole file
    lines = content.splitlines()[:50]
    
    for line in lines:
        # First try to match **Key:** Value pattern
        match = re.search(r'^\*\*(.+?)\*\*\s*(.*)$', line.strip())
        if match:
            # Extract the key without the surrounding asterisks
            # Pattern: **Version:** 1.0.0 -> key should be "version"
            key_with_stars = match.group(1)
            # Strip asterisks, colon, and normalize to lowercase with underscores
            key = key_with_stars.strip('*:').lower().replace(' ', '_')
            value = match.group(2).strip()

            # Skip if already set from frontmatter (frontmatter takes priority)
            if key in metadata:
                continue

            # Handle list-like values [val1, val2]
            if value.startswith("[") and value.endswith("]"):
                try:
                    # Try to parse as JSON list
                    # First replace single quotes with double quotes for valid JSON
                    json_str = value.replace("'", '"')
                    metadata[key] = json.loads(json_str)
                except json.JSONDecodeError:
                    # Fallback: manual split
                    items = value[1:-1].split(",")
                    metadata[key] = [i.strip() for i in items if i.strip()]
            else:
                metadata[key] = value
        else:
            # Try to match bare 'Key: Value' pattern (e.g., 'Version: 1.0.0')
            match_bare = re.search(r'^([A-Z][A-Za-z0-9_]+):\s*(.*)$', line.strip())
            if match_bare:
                key = match_bare.group(1).lower().replace(" ", "_")

                # Skip if already set from frontmatter (frontmatter takes priority)
                if key in metadata:
                    continue
                value = match_bare.group(2).strip()
                
                # Handle list-like values [val1, val2]
                if value.startswith("[") and value.endswith("]"):
                    try:
                        # Try to parse as JSON list
                        # First replace single quotes with double quotes for valid JSON
                        json_str = value.replace("'", '"')
                        metadata[key] = json.loads(json_str)
                    except json.JSONDecodeError:
                        # Fallback: manual split
                        items = value[1:-1].split(",")
                        metadata[key] = [i.strip() for i in items if i.strip()]
                else:
                    metadata[key] = value
                
    return metadata

def validate_file(file_path: str, schema_path: str) -> Optional[List[str]]:
    """
    Validates a Markdown file against a JSON Schema.
    Returns a list of error messages, or None if valid.
    """
    if not os.path.exists(file_path):
        return [f"File not found: {file_path}"]
    if not os.path.exists(schema_path):
        return [f"Schema not found: {schema_path}"]

    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        with open(schema_path, 'r', encoding='utf-8') as f:
            schema = json.load(f)
            
        metadata = extract_markdown_metadata(content)
        
        # Inject ID for ADRs/Styles from H1 only if not already set in YAML frontmatter
        if "adr-" in os.path.basename(file_path).lower():
            if not metadata.get("id"):
                match = re.search(r'# (ADR-(?:\d{3}|∞))', content)
                if match:
                    metadata["id"] = match.group(1)
        elif "STYLE-" in os.path.basename(file_path):
            if not metadata.get("style"):
                match = re.search(r'# (STYLE-\d{3})', content)
                if match:
                    metadata["style"] = match.group(1)

        validator = jsonschema.Draft7Validator(schema, format_checker=jsonschema.FormatChecker())
        errs = sorted(validator.iter_errors(metadata), key=lambda err: list(err.path))
        if errs:
            return [f"Validation error in {os.path.basename(file_path)}: {e.message}" for e in errs]
        return None
        
    except jsonschema.exceptions.ValidationError as e:
        return [f"Validation error in {os.path.basename(file_path)}: {e.message}"]
    except Exception as e:
        return [f"Error validating {os.path.basename(file_path)}: {str(e)}"]

if __name__ == "__main__":
    import sys
    if len(sys.argv) < 3:
        print("Usage: python schema_validator.py <file_path> <schema_path>")
        sys.exit(1)
        
    errors = validate_file(sys.argv[1], sys.argv[2])
    if errors:
        for err in errors:
            print(f"[FAIL] {err}")
        sys.exit(1)
    else:
        print(f"[OK] {os.path.basename(sys.argv[1])} matches schema.")
