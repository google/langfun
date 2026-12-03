# Copyright 2026 The Langfun Authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Evaluates Python code that builds a value, without running it as Python.

Structured operations such as `lf.query` ask an LM to respond with Python code
that builds the output, e.g. `Answer(final_answer=2)`. The response is not
trusted: the LM may follow instructions injected into its input, e.g. by a web
page. So instead of running the response as Python, `evaluate` interprets the
part of Python that builds values, and gives the code nothing but the names it
is given and builtins that build data. The code may use:

* Literals, f-strings, containers, comprehensions, operators, comparisons,
  conditional expressions and subscripts.
* Assignments to names, given `pg.coding.CodePermission.ASSIGN`.
* Calls, given `pg.coding.CodePermission.CALL`, of the names that the code is
  given (e.g. the classes of the schema), of builtins such as `float` or
  `range`, and of some methods of string literals, e.g. `', '.join(names)`.

Anything else is rejected, notably: accessing attributes, names that start with
`__`, calling a value that the code built, and dict keys that `pg.from_json`
interprets, such as `_type` (a `pg.Object` deserializes the dicts it is given).
"""

import ast
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
import functools
import itertools
import operator
import types
from typing import Any, NoReturn, cast

from langfun.core.coding.python import parsing
import pyglove as pg


# Builtins that the code may use. They build or compute data.
_BUILTINS: Mapping[str, Any] = types.MappingProxyType({
    'abs': abs,
    'all': all,
    'any': any,
    'bool': bool,
    'dict': dict,
    'enumerate': enumerate,
    'float': float,
    'frozenset': frozenset,
    'int': int,
    'len': len,
    'list': list,
    'max': max,
    'min': min,
    'range': range,
    'reversed': reversed,
    'round': round,
    'set': set,
    'sorted': sorted,
    'str': str,
    'sum': sum,
    'tuple': tuple,
    'zip': zip,
})

# Methods of string literals that the code may call, e.g. `', '.join(names)`.
# `str.format` is not one of them: its replacement fields access attributes.
_STR_METHODS: Mapping[str, Callable[..., Any]] = types.MappingProxyType({
    'capitalize': str.capitalize,
    'endswith': str.endswith,
    'join': str.join,
    'lower': str.lower,
    'lstrip': str.lstrip,
    'removeprefix': str.removeprefix,
    'removesuffix': str.removesuffix,
    'replace': str.replace,
    'rsplit': str.rsplit,
    'rstrip': str.rstrip,
    'split': str.split,
    'splitlines': str.splitlines,
    'startswith': str.startswith,
    'strip': str.strip,
    'title': str.title,
    'upper': str.upper,
})

# Dict keys that `pg.from_json` interprets, e.g. `_type`, which names a class to
# import and instantiate, or a function to load. A `pg.Object` deserializes the
# dicts that it is given, so the code may not build dicts with these keys.
_RESERVED_KEYS = frozenset({
    pg.JSONConvertible.TYPE_NAME_KEY,
    pg.JSONConvertible.SYMBOLIC_MARKER,
    pg.JSONConvertible.REF_KEY,
    pg.JSONConvertible.ROOT_VALUE_KEY,
    pg.JSONConvertible.CONTEXT_KEY,
})

_UNARY_OPERATORS: Mapping[type[ast.unaryop], Callable[[Any], Any]] = (
    types.MappingProxyType({
        ast.UAdd: operator.pos,
        ast.USub: operator.neg,
        ast.Not: operator.not_,
        ast.Invert: operator.invert,
    })
)

_BINARY_OPERATORS: Mapping[type[ast.operator], Callable[[Any, Any], Any]] = (
    types.MappingProxyType({
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv,
        ast.Mod: operator.mod,
        ast.Pow: operator.pow,
        ast.BitAnd: operator.and_,
        ast.BitOr: operator.or_,
        ast.BitXor: operator.xor,
    })
)

_COMPARISONS: Mapping[type[ast.cmpop], Callable[[Any, Any], Any]] = (
    types.MappingProxyType({
        ast.Eq: operator.eq,
        ast.NotEq: operator.ne,
        ast.Lt: operator.lt,
        ast.LtE: operator.le,
        ast.Gt: operator.gt,
        ast.GtE: operator.ge,
        ast.Is: operator.is_,
        ast.IsNot: operator.is_not,
        ast.In: lambda x, y: x in y,
        ast.NotIn: lambda x, y: x not in y,
    })
)

# Conversions of f-string replacement fields, e.g. `!r` in `f'{x!r}'`.
_CONVERSIONS: Mapping[int, Callable[[Any], str]] = types.MappingProxyType({
    ord('s'): str,
    ord('r'): repr,
    ord('a'): ascii,
})

# The syntax that the code may use. `_Checker` further restricts some of it,
# e.g. which operators and which targets of assignments.
_SYNTAX = (
    ast.Module,
    ast.Expr,
    ast.Assign,
    ast.AnnAssign,
    ast.Constant,
    ast.JoinedStr,
    ast.FormattedValue,
    ast.List,
    ast.Tuple,
    ast.Set,
    ast.Dict,
    ast.Starred,
    ast.ListComp,
    ast.SetComp,
    ast.DictComp,
    ast.GeneratorExp,
    ast.comprehension,
    ast.Name,
    ast.Call,
    ast.keyword,
    ast.Subscript,
    ast.Slice,
    ast.UnaryOp,
    ast.BinOp,
    ast.BoolOp,
    ast.Compare,
    ast.IfExp,
    ast.expr_context,
    ast.unaryop,
    ast.operator,
    ast.boolop,
    ast.cmpop,
)

_ATTRIBUTE_ERROR = (
    'Accessing attributes is not allowed, except calling some methods of '
    "string literals, e.g. `', '.join(names)`."
)


def evaluate(
    code: str,
    *,
    global_vars: Mapping[str, Any] | None = None,
    permission: pg.coding.CodePermission | None = None,
) -> Any:
  """Returns the value that Python code builds, without running the code.

  Like `lf.coding.evaluate`, it accepts code in a markdown code block and
  returns the value of the last statement, but the code may only build a value
  (see the module docstring).

  Args:
    code: The code, e.g. from an LM response.
    global_vars: The names that the code may use, e.g. classes, besides the
      names of `pg.coding.context` and the builtins that build data.
    permission: Whether the code may assign to names and call. If None, it may
      do both. It may never do more, whatever the permission.

  Returns:
    The value of the last statement, or None if the code has no statement.

  Raises:
    pg.coding.CodeError: If the code does not parse, uses what it may not, or
      raises an error.
  """
  if permission is None:
    permission = pg.coding.CodePermission.ASSIGN | pg.coding.CodePermission.CALL
  code = parsing.clean(code)
  # Checks the syntax and permissions as `pg.coding.evaluate` does.
  tree = cast(ast.Module, pg.coding.parse(code, permission))
  try:
    _Checker(code, permission).visit(tree)
  except SyntaxError as e:
    raise pg.coding.CodeError(code, e) from e

  evaluator = _Evaluator({**pg.coding.get_context(), **(global_vars or {})})
  value = None
  for statement in tree.body:
    try:
      value = evaluator.visit(statement)
    except Exception as e:  # pylint: disable=broad-exception-caught
      # Any error is the code's, as for `pg.coding.evaluate`, which also
      # locates it at the statement that raised it.
      error = pg.coding.CodeError(code, e)
      error.lineno, error.end_lineno = statement.lineno, statement.end_lineno
      raise error from e
  return value


def _str_method(node: ast.expr) -> Callable[..., Any] | None:
  """Returns the method of a string literal that `node` is, if it may be."""
  if (
      isinstance(node, ast.Attribute)
      and isinstance(node.value, ast.Constant)
      and isinstance(node.value.value, str)
      and node.attr in _STR_METHODS
  ):
    return functools.partial(_STR_METHODS[node.attr], node.value.value)
  return None


def _checked_dict(value: dict[Any, Any]) -> dict[Any, Any]:
  """Returns a dict that the code built, unless it has a reserved key."""
  for key in value:
    if key in _RESERVED_KEYS:
      raise ValueError(
          f'Dict key {key!r} is not allowed: PyGlove reserves it for '
          'deserialization.'
      )
  return value


class _Checker(ast.NodeVisitor):
  """Raises `SyntaxError` for code that uses what it may not."""

  # pylint: disable=invalid-name

  def __init__(self, code: str, permission: pg.coding.CodePermission):
    super().__init__()
    self._code = code
    self._permission = permission

  def visit(self, node: ast.AST) -> None:
    if isinstance(node, ast.Attribute):
      self._reject(node, _ATTRIBUTE_ERROR)
    if not isinstance(node, _SYNTAX):
      self._reject(
          node,
          f'{type(node).__name__} is not allowed: the code may only build a '
          'value.',
      )
    super().visit(node)

  def generic_visit(self, node: ast.AST) -> None:
    for child in ast.iter_child_nodes(node):
      # Starred arguments of calls are visited by `visit_Call`.
      if isinstance(child, ast.Starred) and not isinstance(
          node, (ast.List, ast.Tuple, ast.Set)
      ):
        self._reject(child, "Can't use starred expression here.")
      self.visit(child)

  def visit_Name(self, node: ast.Name) -> None:
    if node.id.startswith('__'):
      self._reject(node, f'Name {node.id!r} is not allowed.')

  def visit_Assign(self, node: ast.Assign) -> None:
    for target in node.targets:
      self._check_name(target)
    self.generic_visit(node)

  def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
    # `pg.coding.parse` checks the permission of `ast.Assign` only.
    if not self._permission & pg.coding.CodePermission.ASSIGN:
      self._reject(node, 'Assignment is not allowed.')
    self._check_name(node.target)
    if node.value is None:
      self._reject(node, 'An annotated name needs a value.')
    # The annotation is not evaluated, so it is not checked.
    self.visit(node.target)
    self.visit(node.value)

  def visit_BinOp(self, node: ast.BinOp) -> None:
    if type(node.op) not in _BINARY_OPERATORS:
      self._reject(node, f'Operator {type(node.op).__name__} is not allowed.')
    self.generic_visit(node)

  def visit_Call(self, node: ast.Call) -> None:
    """Checks what a call calls, and its keyword arguments."""
    if isinstance(node.func, ast.Name):
      self.visit(node.func)
    elif isinstance(node.func, ast.Attribute):
      if _str_method(node.func) is None:
        self._reject(node.func, _ATTRIBUTE_ERROR)
    else:
      self._reject(
          node.func,
          'Only names that the code is given, e.g. classes, can be called.',
      )
    for arg in node.args:
      self.visit(arg)
    for keyword in node.keywords:
      if keyword.arg in _RESERVED_KEYS:
        self._reject(
            keyword,
            f'Keyword argument {keyword.arg!r} is not allowed: PyGlove '
            'reserves it for deserialization.',
        )
      self.visit(keyword)

  def visit_comprehension(self, node: ast.comprehension) -> None:
    if node.is_async:
      self._reject(node.target, 'Asynchronous comprehensions are not allowed.')
    self._check_target(node.target)
    self.generic_visit(node)

  def _check_name(self, target: ast.expr) -> None:
    if not isinstance(target, ast.Name):
      self._reject(target, 'Only names can be assigned to.')

  def _check_target(self, target: ast.expr) -> None:
    """Checks the target of a comprehension: names, maybe in tuples."""
    if isinstance(target, (ast.Tuple, ast.List)):
      for element in target.elts:
        self._check_target(element)
    else:
      self._check_name(target)

  def _reject(self, node: ast.AST, message: str) -> NoReturn:
    # Nodes such as operators have no position, but they are rejected by their
    # expressions.
    lineno = getattr(node, 'lineno', 1)
    raise SyntaxError(
        message,
        (
            '<generated-code>',
            lineno,
            getattr(node, 'col_offset', 0),
            self._code.split('\n')[lineno - 1],
            getattr(node, 'end_lineno', lineno),
            getattr(node, 'end_col_offset', 0),
        ),
    )


class _Evaluator(ast.NodeVisitor):
  """Evaluates the statements of code that `_Checker` accepted."""

  # pylint: disable=invalid-name

  def __init__(self, global_vars: Mapping[str, Any]):
    super().__init__()
    self._global_vars = global_vars
    # The names that the code binds: first the names that it assigns, then the
    # variables of the comprehensions that are being evaluated.
    self._scopes: list[dict[str, Any]] = [{}]

  def generic_visit(self, node: ast.AST) -> NoReturn:
    raise SyntaxError(f'{type(node).__name__} is not supported.')

  def visit_Expr(self, node: ast.Expr) -> Any:
    return self.visit(node.value)

  def visit_Assign(self, node: ast.Assign) -> Any:
    value = self.visit(node.value)
    for target in node.targets:
      self._bind(target, value, self._scopes[0])
    return value

  def visit_AnnAssign(self, node: ast.AnnAssign) -> Any:
    # Unlike Python, the annotation is not evaluated, as it has no effect.
    assert node.value is not None, node  # Checked by `_Checker`.
    value = self.visit(node.value)
    self._bind(node.target, value, self._scopes[0])
    return value

  def visit_Constant(self, node: ast.Constant) -> Any:
    return node.value

  def visit_Name(self, node: ast.Name) -> Any:
    for scope in reversed(self._scopes):
      if node.id in scope:
        return scope[node.id]
    return self._given(node.id)

  def visit_List(self, node: ast.List) -> list[Any]:
    return list(self._elements(node.elts))

  def visit_Tuple(self, node: ast.Tuple) -> tuple[Any, ...]:
    return tuple(self._elements(node.elts))

  def visit_Set(self, node: ast.Set) -> set[Any]:
    return set(self._elements(node.elts))

  def visit_Dict(self, node: ast.Dict) -> dict[Any, Any]:
    result: dict[Any, Any] = {}
    for key_node, value_node in zip(node.keys, node.values, strict=True):
      if key_node is None:  # `**mapping`
        result.update(self.visit(value_node))
      else:
        key = self.visit(key_node)
        result[key] = self.visit(value_node)
    return _checked_dict(result)

  def visit_JoinedStr(self, node: ast.JoinedStr) -> str:
    return ''.join(self.visit(value) for value in node.values)

  def visit_FormattedValue(self, node: ast.FormattedValue) -> str:
    value = self.visit(node.value)
    if node.conversion in _CONVERSIONS:
      value = _CONVERSIONS[node.conversion](value)
    spec = '' if node.format_spec is None else self.visit(node.format_spec)
    return format(value, spec)

  def visit_UnaryOp(self, node: ast.UnaryOp) -> Any:
    return _UNARY_OPERATORS[type(node.op)](self.visit(node.operand))

  def visit_BinOp(self, node: ast.BinOp) -> Any:
    left = self.visit(node.left)
    return _BINARY_OPERATORS[type(node.op)](left, self.visit(node.right))

  def visit_BoolOp(self, node: ast.BoolOp) -> Any:
    # `and` returns its first falsy operand and `or` its first truthy one, if
    # any, and otherwise their last operand.
    stops_at = not isinstance(node.op, ast.And)
    for operand in node.values[:-1]:
      value = self.visit(operand)
      if bool(value) == stops_at:
        return value
    return self.visit(node.values[-1])

  def visit_Compare(self, node: ast.Compare) -> Any:
    left, result = self.visit(node.left), True
    for op, comparator in zip(node.ops, node.comparators, strict=True):
      right = self.visit(comparator)
      result = _COMPARISONS[type(op)](left, right)
      if not result:
        break
      left = right
    return result

  def visit_IfExp(self, node: ast.IfExp) -> Any:
    return self.visit(node.body if self.visit(node.test) else node.orelse)

  def visit_Subscript(self, node: ast.Subscript) -> Any:
    value = self.visit(node.value)
    return value[self.visit(node.slice)]

  def visit_Slice(self, node: ast.Slice) -> slice:
    lower, upper, step = (
        None if part is None else self.visit(part)
        for part in (node.lower, node.upper, node.step)
    )
    return slice(lower, upper, step)

  def visit_Call(self, node: ast.Call) -> Any:
    """Calls a name that the code is given, or a method of a string literal."""
    func = self._callee(node.func)
    args = list(self._elements(node.args))
    kwargs: dict[str, Any] = {}
    for keyword in node.keywords:
      value = self.visit(keyword.value)
      items: Iterable[tuple[Any, Any]] = (
          dict(value).items()  # `**mapping`
          if keyword.arg is None
          else [(keyword.arg, value)]
      )
      for key, item in items:
        if key in kwargs:
          raise TypeError(f'Got multiple values for keyword argument {key!r}.')
        kwargs[key] = item
    result = func(*args, **_checked_dict(kwargs))
    # E.g. `dict(pairs)`.
    return _checked_dict(result) if isinstance(result, dict) else result

  def visit_ListComp(self, node: ast.ListComp) -> list[Any]:
    return [self.visit(node.elt) for _ in self._comprehension(node.generators)]

  def visit_SetComp(self, node: ast.SetComp) -> set[Any]:
    return {self.visit(node.elt) for _ in self._comprehension(node.generators)}

  def visit_DictComp(self, node: ast.DictComp) -> dict[Any, Any]:
    result: dict[Any, Any] = {}
    for _ in self._comprehension(node.generators):
      key = self.visit(node.key)
      result[key] = self.visit(node.value)
    return _checked_dict(result)

  def visit_GeneratorExp(self, node: ast.GeneratorExp) -> Iterator[Any]:
    # Evaluated eagerly, so that the variables are bound while it runs.
    return iter(
        [self.visit(node.elt) for _ in self._comprehension(node.generators)]
    )

  def _given(self, name: str) -> Any:
    """Returns the value of a name that the code is given."""
    if name in self._global_vars:
      return self._global_vars[name]
    if name in _BUILTINS:
      return _BUILTINS[name]
    raise NameError(f'name {name!r} is not defined')

  def _callee(self, node: ast.expr) -> Callable[..., Any]:
    """Returns what a call calls, which `_Checker` checked."""
    if isinstance(node, ast.Name):
      if any(node.id in scope for scope in self._scopes):
        raise TypeError(
            f'{node.id!r} cannot be called: only names that the code is given, '
            'e.g. classes, can be called, not values that it builds.'
        )
      return self._given(node.id)
    method = _str_method(node)
    if method is None:
      raise SyntaxError(f'{type(node).__name__} cannot be called.')
    return method

  def _elements(self, nodes: Sequence[ast.expr]) -> Iterator[Any]:
    """Yields the values of elements, unpacking the starred ones."""
    for node in nodes:
      if isinstance(node, ast.Starred):
        yield from self.visit(node.value)
      else:
        yield self.visit(node)

  def _comprehension(
      self, generators: Sequence[ast.comprehension]
  ) -> Iterator[None]:
    """Yields each time the variables of a comprehension are bound."""
    # As in Python, the first iterable is evaluated in the enclosing scope.
    iterable = self.visit(generators[0].iter)
    self._scopes.append({})
    try:
      yield from self._loop(generators, iterable)
    finally:
      self._scopes.pop()

  def _loop(
      self, generators: Sequence[ast.comprehension], iterable: Any
  ) -> Iterator[None]:
    """Yields for each binding of the variables of `generators`.

    Args:
      generators: The `for` clauses of a comprehension, outermost first.
      iterable: The values of the first clause.
    """
    generator, *inner_generators = generators
    for value in iterable:
      self._bind(generator.target, value, self._scopes[-1])
      if all(self.visit(condition) for condition in generator.ifs):
        if inner_generators:
          yield from self._loop(
              inner_generators, self.visit(inner_generators[0].iter)
          )
        else:
          yield

  def _bind(self, target: ast.expr, value: Any, scope: dict[str, Any]) -> None:
    """Binds a name, or the names in a tuple or list, to a value."""
    if isinstance(target, ast.Name):
      scope[target.id] = value
      return
    if not isinstance(target, (ast.Tuple, ast.List)):
      raise SyntaxError(f'{type(target).__name__} cannot be assigned to.')
    expected = len(target.elts)
    values = list(itertools.islice(value, expected + 1))
    if len(values) > expected:
      raise ValueError(f'too many values to unpack (expected {expected})')
    if len(values) < expected:
      raise ValueError(
          f'not enough values to unpack (expected {expected}, got '
          f'{len(values)})'
      )
    for element, element_value in zip(target.elts, values):
      self._bind(element, element_value, scope)
