"""Tests that run Lox programs through the command line. Run with ``uv run -m unittest``."""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


class InterpreterTests(unittest.TestCase):
    def lox(self, command, source):
        with tempfile.NamedTemporaryFile("w", suffix=".lox", encoding="utf-8") as f:
            f.write(source)
            f.flush()
            result = subprocess.run([sys.executable, "-m", "app.main", command, f.name],
                                    cwd=ROOT, capture_output=True, text=True, timeout=60)
        return result.returncode, result.stdout, result.stderr

    def test_parse_prints_every_kind_of_expression(self):
        for source, expected in {
            "1 + 2 * -3": "(+ 1.0 (* 2.0 (- 3.0)))",
            "a = b or c and d": "(= a (or b (and c d)))",
            "f(1, x).y": "(. (call f 1.0 x) y)",
            "this.a = super.b": "(= (. this a) (super b))",
        }.items():
            with self.subTest(source):
                self.assertEqual(self.lox("parse", source), (0, expected + "\n", ""))

    def test_text_after_an_expression_is_an_error(self):
        for command in ("parse", "evaluate"):
            code, out, err = self.lox(command, "1 2")
            self.assertEqual((code, out), (65, ""))
            self.assertIn("Expect end of expression.", err)

    def test_error_in_a_block_is_reported_once(self):
        code, _, err = self.lox("run", "{\n  var 1;\n  print 2;\n}\nprint 3;")
        self.assertEqual((code, err),
                         (65, "[line 2] Error at '1': Expect variable name.\n"))

    def test_argument_limit(self):
        call = "fun f() {{}} f({});".format(", ".join(["1"] * 256))
        code, _, err = self.lox("run", call)
        self.assertEqual(code, 65)
        self.assertIn("Can't have more than 255 arguments.", err)

    def test_non_ascii_digits_and_letters_are_rejected(self):
        for source in ("print ²;", "var é = 1;"):
            code, _, err = self.lox("run", source)
            self.assertEqual(code, 65)
            self.assertIn("Unexpected character", err)

    def test_division_by_negative_zero(self):
        self.assertEqual(self.lox("run", "print 1 / -0.0; print -1 / -0.0;")[1],
                         "-Infinity\nInfinity\n")

    def test_deep_and_infinite_recursion(self):
        deep = "fun f(n) { if (n > 0) return f(n - 1); return n; } print f(5000);"
        self.assertEqual(self.lox("run", deep), (0, "0\n", ""))
        self.assertEqual(self.lox("run", "fun f() { f(); } f();"), (70, "", "Stack overflow.\n"))

    def test_unreadable_file(self):
        result = subprocess.run([sys.executable, "-m", "app.main", "run", "missing.lox"],
                                cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(result.returncode, 66)
        self.assertNotIn("Traceback", result.stderr)


if __name__ == "__main__":
    unittest.main()
