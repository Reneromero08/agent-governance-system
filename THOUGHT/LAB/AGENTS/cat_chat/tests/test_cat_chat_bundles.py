"""Golden synthetic bytes captured independently before deduplication."""
from hashlib import sha256
import json

import pytest

if __package__:
    from .cat_chat_bundles import create_indexed_bundle, create_minimal_bundle
else:
    from cat_chat_bundles import create_indexed_bundle, create_minimal_bundle


@pytest.mark.parametrize("builder,args,digest", [
    (create_minimal_bundle, (), "5830396f16bcf065e4ccde284d1e587542591901960bfb60248ca40a7095f352"),
    (create_indexed_bundle, (), "4030a2289c7ea86effc832ec34143832c940075531898469be33c7d0953286ca"),
    (create_indexed_bundle, ("test_id", 1), "1d48e75cefec8e831ff72512e3d5ab11bf42b1872a21e132b347688cef02beab"),
    (create_indexed_bundle, ("test_other", 5), "7dd31d7711eb83782d24227e6a7bcfd37c17eb7d7e85738d6736cb20ed48e2fb"),
])
def test_historical_bundle_bytes(tmp_path, builder, args, digest):
    folder = tmp_path / "bundle"
    assert builder(str(folder), *args) == folder
    manifest = (folder / "bundle.json").read_bytes()
    assert sha256(manifest).hexdigest() == digest
    for item in json.loads(manifest)["artifacts"]:
        content = (folder / item["path"]).read_bytes()
        assert len(content) == item["bytes"]
        assert sha256(content).hexdigest() == item["sha256"]
