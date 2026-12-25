"""
Code Interpreter - A simple interpreter in Python
From CodeCrafters.io build-your-own-interpreter (Python)
"""

import sys
import threading
from .tokenizer import tokenize # pylint: disable=relative-beyond-top-level
from .parser import Parser # pylint: disable=relative-beyond-top-level, deprecated-module
from .ast_printer import AstPrinter # pylint: disable=relative-beyond-top-level
from .interpreter import Interpreter # pylint: disable=relative-beyond-top-level
from .resolver import Resolver # pylint: disable=relative-beyond-top-level
from .exceptions import LoxRuntimeError # pylint: disable=relative-beyond-top-level


# Each Lox call nests several Python frames (call -> execute_block -> execute
# -> evaluate ...), so Python's default limit of 1000 frames stopped Lox
# recursion at about 150 calls deep. Run on a thread with a large stack and a
# matching recursion limit instead.
STACK_BYTES = 512 * 1024 * 1024
RECURSION_LIMIT = 200_000


def main():
    """Run the interpreter on a thread with room for deep Lox recursion."""
    sys.setrecursionlimit(RECURSION_LIMIT)
    threading.stack_size(STACK_BYTES)
    exit_code = [0]

    def target():
        try:
            run_command()
        except SystemExit as e:
            exit_code[0] = e.code
        except RecursionError:
            print("Stack overflow.", file=sys.stderr)
            exit_code[0] = 70

    worker = threading.Thread(target=target)
    worker.start()
    worker.join()
    sys.exit(exit_code[0])


def run_command():
    """Tokenize, parse, evaluate or run the file named on the command line."""
    if len(sys.argv) < 3:
        print("Usage: ./your_program.sh <command> <filename>", file=sys.stderr)
        exit(1)

    command = sys.argv[1]
    filename = sys.argv[2]

    if command not in ["tokenize", "parse", "evaluate", "run"]:
        print(f"Unknown command: {command}", file=sys.stderr)
        exit(1)

    try:
        with open(filename, encoding="utf-8") as file:
            file_contents = file.read()
    except (OSError, UnicodeDecodeError) as e:
        print(f"Can't read {filename}: {e}", file=sys.stderr)
        exit(66)

    if command == "tokenize":
        tokens, has_error = tokenize(file_contents)

        for token in tokens:
            if token.literal is None:
                print(f"{token.type} {token.lexeme} null")
            else:
                print(f"{token.type} {token.lexeme} {token.literal}")

        # Exit with code 65 if there were errors
        if has_error:
            exit(65)

    elif command == "parse":
        tokens, has_error = tokenize(file_contents)

        if has_error:
            exit(65)

        parser = Parser(tokens)
        expr = parser.parse()

        if expr is not None and not parser.had_error:
            printer = AstPrinter()
            print(printer.print(expr))
        else:
            exit(65)

    elif command == "evaluate":
        tokens, has_error = tokenize(file_contents)

        if has_error:
            exit(65)

        parser = Parser(tokens)
        expr = parser.parse()

        if expr is None or parser.had_error:
            exit(65)

        interpreter = Interpreter()
        try:
            value = interpreter.evaluate(expr)
            print(interpreter.stringify(value))
        except LoxRuntimeError as e:
            print(e.message, file=sys.stderr)
            print(f"[line {e.token.line}]", file=sys.stderr)
            exit(70)

    elif command == "run":
        tokens, has_error = tokenize(file_contents)

        if has_error:
            exit(65)

        parser = Parser(tokens)
        statements = parser.parse_statements()

        if parser.had_error:
            exit(65)

        interpreter = Interpreter()

        # Resolve all identifiers before execution
        resolver = Resolver(interpreter)
        resolver.resolve(statements)

        if resolver.had_error:
            exit(65)

        try:
            for stmt in statements:
                interpreter.execute(stmt)
        except LoxRuntimeError as e:
            print(e.message, file=sys.stderr)
            print(f"[line {e.token.line}]", file=sys.stderr)
            exit(70)


if __name__ == "__main__":
    main()
