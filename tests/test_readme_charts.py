"""Keep the embedded figures in sync with the published experiment."""
import json
from xml.etree import ElementTree

from tools.readme_charts import REPORTS, figures


def test_readme_figures_match_results():
    results = json.loads((REPORTS / "results.json").read_text(encoding="utf-8"))
    readme = (REPORTS.parent / "README.md").read_text(encoding="utf-8")
    for name, expected in figures(results).items():
        assert f"](reports/figures/{name})" in readme
        actual = (REPORTS / "figures" / name).read_text(encoding="utf-8")
        assert actual == expected, "Run python tools/readme_charts.py to refresh the figures"
        root = ElementTree.fromstring(actual)
        assert root.findtext("{*}title") and root.findtext("{*}desc")
