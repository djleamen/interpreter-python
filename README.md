[![progress-banner](https://backend.codecrafters.io/progress/interpreter/50d29690-d7b8-4408-8b5e-dfa3f50e2b7b)](https://app.codecrafters.io/users/codecrafters-bot?r=2qF)

# interpreter-python

A tree-walking interpreter for [Lox](https://craftinginterpreters.com/the-lox-language.html),
the scripting language from Robert Nystrom's book
[Crafting Interpreters](https://craftinginterpreters.com/). It is written in Python with no
dependencies, for the CodeCrafters
["Build your own Interpreter"](https://app.codecrafters.io/courses/interpreter/overview)
challenge.

![Running a Lox program, printing a syntax tree, a runtime error, and the test results](docs/demo.png)

## Run it

You need [uv](https://docs.astral.sh/uv/), which installs Python 3.14 if necessary.

```sh
./your_program.sh run examples/shapes.lox
```

| Command | What it does |
| --- | --- |
| `run <file>` | Runs a program |
| `evaluate <file>` | Evaluates a single expression and prints the result |
| `parse <file>` | Prints the syntax tree of a single expression |
| `tokenize <file>` | Prints the tokens |

The exit code is 65 for a syntax error, 70 for a runtime error and 66 if the file can't be read.

## What it supports

All of Lox: variables, control flow, functions, closures, classes, inheritance and the native
`clock()` function. Recursion can go thousands of calls deep, and runaway recursion ends with a
`Stack overflow.` error.

## How it works

```mermaid
flowchart LR
    source[Source] --> tokenizer[tokenizer.py]
    tokenizer -->|tokens| parser[parser.py]
    parser -->|syntax tree| resolver[resolver.py]
    resolver -->|tree and variable scopes| interpreter[interpreter.py]
```

- **Parser:** recursive descent. After an error it skips to the next statement, so one run can
  report several errors.
- **Resolver:** works out which scope each variable belongs to before the program runs, and
  rejects mistakes such as `return` outside a function.
- **Interpreter:** walks the tree and runs it.

## Tests

```sh
uv run -m unittest
```

To run the book's own test suite:

```sh
git clone --depth 1 https://github.com/munificent/craftinginterpreters
uv run tests/run_official_suite.py craftinginterpreters/test
```

All 240 tests that apply pass. The script lists the ones it skips and why: most test limits of
the book's C version or need programs from its early chapters.
