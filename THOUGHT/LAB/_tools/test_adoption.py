from pathlib import Path
import sqlite3

import pytest

from _tools import lab, lab_inventory as inv, scaffold, research_gate as gate
from _tools.templates import run
from _lib.experiments import decode


def test_templates_use_the_shared_scorers():
    root = Path(run.__file__).parent
    plan = decode((root / "example_plan.json").read_bytes())
    gate.plan_check(plan, None, set(), set())
    assert gate.score(plan, run.build(root, "paired")) == []
    blind = run.build(root, "blind")
    assert blind["groups"]["missed"] == 1
    assert blind["forecasts"]["paired"]["baseline"]["regressed"] == 1
    assert set(scaffold.RECIPES) == set(run.OUTPUT)


@pytest.mark.parametrize("kind", ["blind", "paired"])
def test_recipe_is_shared_before_creation(kind, capsys):
    assert lab.main(["scaffold", kind, "CAT_CAS/example_study"]) == 0
    assert f"_lib/experiments/{kind}.py" in capsys.readouterr().out
    assert kind + ".py" in scaffold.sources(kind)


def test_distinct_direct_imports_exclude_drafts_and_suggestions():
    db = sqlite3.connect(":memory:")
    db.execute("create table edges(src,dst,line,kind)")
    names = ["lane/x.py", "lane/tests/y.py", "_tools/templates/a.py", "_tools/cli.py",
             "L/archive/old.py", "_lib/a.py"]
    for name in names + ["lane/draft.py", "lane/x.py"]:
        db.execute("insert into edges values (?,?,1,'imports')",
                   (inv.PREFIX + name, inv.PREFIX + "_lib/a.py"))
    db.execute("insert into edges values (?,?,1,'adapter')",
               (inv.PREFIX + names[0], inv.PREFIX + "_lib/b.py"))
    rows = list(inv.adoption(db, set(names) | {"_lib/b.py"}))
    assert len(rows) == 5
    assert {r["kind"] for r in rows} == {"tests", "lanes", "templates", "infrastructure", "historical"}
