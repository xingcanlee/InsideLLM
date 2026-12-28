"""No network or upstream imports. Run from the project root via unittest discovery."""
from contextlib import chdir, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts import framework_sources as src


class FrameworkTest(unittest.TestCase):
    old = b"class Layer:\n    @staticmethod\n    def forward(x):\n        return x\n"
    name = "Layer.forward"

    def entry(self, focus=None):
        return {"file": "layer.py", "symbol": self.name, "focus": focus,
                **src.resolve(self.old, self.name, focus)}

    def test_move_preserves_focused_lines(self):
        state, updated = src.inspect_symbol(self.old, b"# heading\n" + self.old, self.entry([2, 2]))
        self.assertEqual((state, updated["lines"]), ("moved", [5, 5]))

    def test_changed_body_and_decorator(self):
        for new in (self.old.replace(b"return x", b"return x + 1"),
                    self.old.replace(b"staticmethod", b"classmethod")):
            self.assertEqual(src.inspect_symbol(self.old, new, self.entry())[0], "changed")

    def test_rejects_ambiguous_missing_or_stale_symbols(self):
        for data in (self.old * 2, b"pass\n", self.old.replace(b"forward", b"other")):
            with self.assertRaises(ValueError):
                src.inspect_symbol(self.old, data, self.entry())
        with self.assertRaises(ValueError):
            src.inspect_symbol(self.old, self.old, {**self.entry(), "lines": [3, 4]})
        with self.assertRaises(ValueError):
            src.inspect_symbol(self.old, self.old.replace(b"return x", b"return y"), self.entry([2, 2]))
        with self.assertRaises(ValueError):
            src.relocate(self.old, self.old * 2, 4, 4)

    def test_update_requires_review_and_preserves_pins_on_failure(self):
        old, rev = "a"*40, "b"*40
        url = "https://github.com/vllm-project/vllm"
        file = "vllm/layer.py"
        pin = {"revision": old, "url": url, "sha256": {file: src.digest(self.old)}}
        pins = {"sources": {"vllm": pin, "ascend": {"verifiedVllm": rev}}}
        index = {"vllm": {"revision": old, "symbols": {"layer": self.entry()}}}
        with tempfile.TemporaryDirectory() as directory, chdir(directory), redirect_stdout(StringIO()):
            Path("docs").mkdir()
            src.PINS.write_text(json.dumps(pins))
            src.LOCK.write_text(json.dumps(index))
            doc = Path("README.md")
            doc.write_text(f"{url}/blob/{old}/{file}#L3")
            for version, data in [(old, self.old), (rev, b"\n"+self.old.replace(b"return x", b"return x + 1"))]:
                path = Path(".cache/frameworks/vllm") / version / file
                path.parent.mkdir(parents=True)
                path.write_bytes(data)

            def run(*flags):
                with patch("sys.argv", ["check", "update", "vllm", "--revision", rev, *flags]):
                    return src.main()

            self.assertEqual(run("--dry-run"), 0)
            self.assertEqual(run(), 1)
            self.assertEqual(json.loads(src.PINS.read_text()), pins)
            self.assertEqual(json.loads(src.LOCK.read_text()), index)
            self.assertIn(old, doc.read_text())
            self.assertEqual(run("--reviewed"), 0)
            self.assertEqual(doc.read_text(), f"{url}/blob/{rev}/{file}#L4")
            self.assertEqual(json.loads(src.LOCK.read_text())["vllm"]["symbols"]["layer"]["lines"], [3, 5])
            self.assertEqual(json.loads(src.PINS.read_text())["sources"]["vllm"]["revision"], rev)
