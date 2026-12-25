"""AST Printer for the Lox interpreter."""

from .expr import (  # pylint: disable=relative-beyond-top-level
    Literal, Binary, Unary, Grouping, Variable, Assign,
    Logical, Call, Get, Set, This, Super
)


class AstPrinter:
    """Class to print the AST in a parenthesized format."""

    def print(self, expr):
        """Print the expression in parenthesized format."""
        if isinstance(expr, Literal):
            if expr.value is None:
                return "nil"
            elif isinstance(expr.value, bool):
                return "true" if expr.value else "false"
            elif isinstance(expr.value, float):
                return str(expr.value)
            elif isinstance(expr.value, str):
                return expr.value
        elif isinstance(expr, (Binary, Logical)):
            return self.parenthesize(expr.operator.lexeme, expr.left, expr.right)
        elif isinstance(expr, Unary):
            return self.parenthesize(expr.operator.lexeme, expr.right)
        elif isinstance(expr, Grouping):
            return self.parenthesize("group", expr.expression)
        elif isinstance(expr, Variable):
            return expr.name.lexeme
        elif isinstance(expr, Assign):
            return self.parenthesize(f"= {expr.name.lexeme}", expr.value)
        elif isinstance(expr, Call):
            return self.parenthesize("call", expr.callee, *expr.arguments)
        elif isinstance(expr, Get):
            return f"(. {self.print(expr.obj)} {expr.name.lexeme})"
        elif isinstance(expr, Set):
            target = f"(. {self.print(expr.obj)} {expr.name.lexeme})"
            return f"(= {target} {self.print(expr.value)})"
        elif isinstance(expr, This):
            return "this"
        elif isinstance(expr, Super):
            return f"(super {expr.method.lexeme})"
        raise TypeError(f"Unknown expression type: {type(expr).__name__}")

    def parenthesize(self, name, *exprs):
        """Helper method to parenthesize expressions."""
        result = f"({name}"
        for expr in exprs:
            result += " " + self.print(expr)
        result += ")"
        return result
