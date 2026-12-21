"""Pure regression tests for the blackbox inventory and shard planner."""

from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from check_deviations import check_references, registered
from systest import Exclusion, exclusions, selectors, shard_plan, validate_partition


class SelectionTests(unittest.TestCase):
    def test_file_and_parameterized_selectors_partition_every_node(self):
        nodes = [
            "tests/test_a.py::test_one",
            "tests/test_a.py::test_two[first]",
            "tests/test_a.py::test_two[second]",
            "tests/test_b.py::test_three",
            "tests/test_b.py::test_four",
            "tests/test_c.py::test_five",
        ]
        enabled = ["tests/test_a.py", "tests/test_b.py::test_three"]
        excluded = [
            Exclusion(nodes[4], "deviation", ("D-080",), "trace"),
            Exclusion(nodes[5], "optional-model", ("D-061",), "weights"),
        ]
        expanded = validate_partition(nodes, enabled, excluded)
        self.assertEqual(expanded[enabled[0]], nodes[:3])
        self.assertEqual(expanded[enabled[1]], [nodes[3]])
        self.assertEqual(validate_partition(nodes, ["tests/test_a.py::test_one",
                                                  "tests/test_a.py::test_two",
                                                  enabled[1]], excluded)
                         ["tests/test_a.py::test_two"], nodes[1:3])

    def test_partition_rejects_missing_overlapping_and_unknown_nodes(self):
        a = "tests/test_a.py::test_one"
        b = "tests/test_b.py::test_two"
        exclusion = Exclusion(b, "deviation", ("D-080",), "trace")
        for enabled, excluded, message in [
            ([a], [], "without a decision"),
            ([a, "tests/test_a.py"], [exclusion], "Overlapping"),
            ([a, b], [exclusion], "overlap"),
            ([a, "tests/test_c.py"], [exclusion], "not collected"),
            ([a, b], [Exclusion("unknown", "deviation", ("D-080",), "why")], "not collected"),
        ]:
            with self.subTest(enabled=enabled, excluded=excluded):
                with self.assertRaisesRegex(ValueError, message):
                    validate_partition([a, b], enabled, excluded)

    def test_shards_keep_a_files_selected_nodes_together(self):
        expanded = {
            "tests/test_a.py::test_one": ["a1", "a2"],
            "tests/test_a.py::test_two": ["a3"],
            "tests/test_b.py": ["b1", "b2"],
            "tests/test_c.py": ["c1"],
        }
        shards = shard_plan(expanded, 2)
        self.assertEqual(shards, [
            ["tests/test_a.py::test_one", "tests/test_a.py::test_two"],
            ["tests/test_b.py", "tests/test_c.py"],
        ])
        self.assertEqual(sum(len(expanded[s]) for plan in shards for s in plan), 6)

    def test_manifests_reject_duplicate_or_unregistered_deviations(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            selection = root / "enabled.txt"
            selection.write_text("tests/test_a.py\ntests/test_a.py\n")
            with self.assertRaisesRegex(ValueError, "unique"):
                selectors(selection)
            deviation_register = root / "deviations.md"
            deviation_register.write_text("| D-080 | Trace |\n")
            exclusion_register = root / "excluded.tsv"
            exclusion_register.write_text("tests/test_a.py::test_one\tdeviation\tD-999\ttrace\n")
            with self.assertRaisesRegex(ValueError, "Unknown deviation"):
                exclusions(exclusion_register, deviation_register)


    def test_deviation_register_rejects_duplicate_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "deviations.md"
            path.write_text("| D-080 | Trace | implemented |\n| D-080 | Other | planned |\n")
            with self.assertRaisesRegex(ValueError, "Duplicate deviation ID: D-080"):
                registered(path)
            path.write_text("| D-80 | Invalid | implemented |\n")
            with self.assertRaisesRegex(ValueError, "Invalid deviation ID: D-80"):
                registered(path)

    def test_deviation_citations_require_active_rows_and_reject_unknown_ids(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "deviations.md"
            path.write_text("| D-080 | Trace | implemented |\n| D-081 | Withdrawn | withdrawn |\n")
            rows = registered(path)
            references = root / "spec.md"
            references.write_text("Trace D-080")
            check_references(rows, [references])
            references.write_text("Trace D-999")
            with self.assertRaisesRegex(ValueError, "Unknown deviation references"):
                check_references(rows, [references])
            references.write_text("No citations")
            with self.assertRaisesRegex(ValueError, "D-080"):
                check_references(rows, [references])
            excluded = root / "excluded.tsv"
            excluded.write_text("tests/test_a.py::test_one\tdeviation\tD-081\told behavior\n")
            with self.assertRaisesRegex(ValueError, "Withdrawn deviation cannot exclude"):
                exclusions(excluded, path)


if __name__ == "__main__":
    unittest.main()
