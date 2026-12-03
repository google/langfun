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
import re
import unittest

from langfun.core.structured.schema import python_eval
import pyglove as pg


class Activity(pg.Object):
  description: str


class Itinerary(pg.Object):
  day: int
  activities: list[Activity]
  notes: dict[str, str]


def _evaluate(code: str, **kwargs):
  return python_eval.evaluate(
      code, global_vars=dict(Activity=Activity, Itinerary=Itinerary), **kwargs
  )


class EvaluateTest(unittest.TestCase):

  def test_builds_values(self):
    for code, value in [
        ('', None),
        ('1', 1),
        ('-2.5e3', -2500.0),
        ("'a' 'b' + 'c' * 2", 'abcc'),
        ('f\'{1 + 1:>3}|{"x"!r}|{2:{"0"}{3}}\'', "  2|'x'|002"),
        ('[1, *[2, 3], (4,), {5}]', [1, 2, 3, (4,), {5}]),
        ("{'a': 1, **{'b': 2}}", {'a': 1, 'b': 2}),
        (
            '7 // 2, 7 % 2, 2 ** 3, 1 / 2, ~0, 6 & 3 | 8 ^ 1',
            (3, 1, 8, 0.5, -1, 11),
        ),
        ('1 < 2 <= 2 != 3 and 1 in [1] and None is None', True),
        ('1 < 2 > 3 < 4', False),
        ('0 or [] or 3', 3),
        ("1 and 'x'", 'x'),
        # Operands after the one that decides the result are not evaluated.
        ('0 and 1 / 0', 0),
        ("'x' or 1 / 0", 'x'),
        ("'a' if not [] else 'b'", 'a'),
        (
            "[1, 2, 3][1:], [1, 2, 3][::-1][0], {'k': 'v'}['k']",
            ([2, 3], 3, 'v'),
        ),
        ("', '.join(['a', 'b'])", 'a, b'),
        ("' x\\n'.strip()", 'x'),
        ('[i * 2 for i in range(4) if i if i != 2]', [2, 6]),
        ("{k: v for k, v in zip('ab', [1, 2])}", {'a': 1, 'b': 2}),
        ('{x % 2 for x in [1, 2, 3]}', {0, 1}),
        ('sum(x for x in [1, 2])', 3),
        ('[[y for y in range(x)] for x in range(3)]', [[], [0], [0, 1]]),
        (
            '[(x, y) for x in [1, 2] for y in [x, 3]]',
            [(1, 1), (1, 3), (2, 2), (2, 3)],
        ),
        ('x = 1\ny = z = x + 1\n[x, y, z]', [1, 2, 2]),
        ('len(range(3)), sorted({3, 1}), max(1, 2)', (3, [1, 3], 2)),
        ("float('inf')", float('inf')),
        ("dict(a=1, **{'b': 2})", {'a': 1, 'b': 2}),
        ("output: Activity = Activity(description='a')", Activity('a')),
        ("Activity(**{'description': 'a'})", Activity('a')),
        (
            "Itinerary(day=1, activities=[Activity('a')], notes={'k': 'v'})",
            Itinerary(day=1, activities=[Activity('a')], notes={'k': 'v'}),
        ),
        ('```python\noutput = Activity("a")\n```', Activity('a')),
    ]:
      with self.subTest(code=code):
        self.assertEqual(_evaluate(code), value)

  def test_names(self):
    self.assertEqual(python_eval.evaluate('len', global_vars=dict(len=1)), 1)
    self.assertEqual(
        python_eval.evaluate('len = 2\nlen', global_vars=dict(len=1)), 2
    )
    with pg.coding.context(x=1):
      self.assertEqual(python_eval.evaluate('x'), 1)
      self.assertEqual(python_eval.evaluate('x', global_vars=dict(x=2)), 2)
    # Comprehension variables do not leak.
    with self.assertRaisesRegex(
        pg.coding.CodeError, "name 'x' is not defined"
    ):
      python_eval.evaluate('[x for x in [1]]\nx')
    # The code does not change the names that it is given.
    global_vars = dict(x=1)
    python_eval.evaluate('x = 2\ny = 3', global_vars=global_vars)
    self.assertEqual(global_vars, dict(x=1))

  def test_rejects_code_that_does_more_than_building_a_value(self):
    for code, error in [
        # Modules and attributes.
        ('pg', "name 'pg' is not defined"),
        (
            "pg.io.readfile('/etc/passwd')",
            'Accessing attributes is not allowed',
        ),
        ('().__class__.__base__.__subclasses__()', 'Accessing attributes'),
        ("Activity.from_json({'description': 'a'})", 'Accessing attributes'),
        ("Activity('a').save('/tmp/a.json')", 'Accessing attributes'),
        (
            "Activity.load('/etc/passwd', file_format='txt')",
            'Accessing attributes',
        ),
        ("'{0.__class__}'.format(0)", 'Accessing attributes'),
        ("f'{Activity.partial}'", 'Accessing attributes'),
        # Builtins other than those that build data.
        ("__import__('os')", "Name '__import__' is not allowed"),
        ('__builtins__', "Name '__builtins__' is not allowed"),
        ("open('/etc/passwd')", "name 'open' is not defined"),
        ("eval('1')", "name 'eval' is not defined"),
        ("getattr(Activity, 'from_json')", "name 'getattr' is not defined"),
        ('type(0)', "name 'type' is not defined"),
        # Calls of values that the code built.
        ("f = Activity\nf('a')", "'f' cannot be called"),
        ("[c('a') for c in [Activity]]", "'c' cannot be called"),
        ("Activity = 1\nActivity('a')", "'Activity' cannot be called"),
        ("[Activity][0]('a')", 'Only names that the code is given'),
        # Dicts that `pg.from_json` interprets.
        (
            "Activity({'_type': 'type', 'name': 'builtins.print'})",
            "Dict key '_type' is not allowed",
        ),
        ("{'_ty' + 'pe': 1}", "Dict key '_type' is not allowed"),
        ("{k: 1 for k in ['__ref__']}", "Dict key '__ref__' is not allowed"),
        (
            "dict([('__context__', {})])",
            "Dict key '__context__' is not allowed",
        ),
        ("dict(_type='type')", "Keyword argument '_type' is not allowed"),
        # Syntax that does not build a value.
        ('lambda: 0', 'Function definition is not allowed'),
        ('class A:\n  pass', 'Class definition is not allowed'),
        ('import os', '`import` is not allowed'),
        ('if True:\n  x = 1', 'Condition is not allowed'),
        ('(x := 1)', 'NamedExpr is not allowed'),
        ('x = [0]\nx[0] = 1', 'Only names can be assigned to'),
        ('x = 1\nx += 1', 'AugAssign is not allowed'),
        ('x = 1\ndel x', 'Delete is not allowed'),
        ("with open('a') as f:\n  pass", 'With is not allowed'),
        ('*[1]', "Can't use starred expression here"),
        ('[a for a, *b in [[1, 2]]]', 'Only names can be assigned to'),
        (
            '[x async for x in [1]]',
            'Asynchronous comprehensions are not allowed',
        ),
        ('1 @ 2', 'Operator MatMult is not allowed'),
        ('x: int', 'An annotated name needs a value'),
    ]:
      with self.subTest(code=code):
        with self.assertRaisesRegex(pg.coding.CodeError, re.escape(error)):
          _evaluate(code)

  def test_permission(self):
    assign = pg.coding.CodePermission.ASSIGN
    call = pg.coding.CodePermission.CALL
    self.assertEqual(_evaluate("Activity('a')", permission=call), Activity('a'))
    self.assertEqual(_evaluate('x = 1\nx', permission=assign), 1)
    for code, permission, error in [
        ('x = 1', call, 'Assignment is not allowed'),
        ('x: int = 1', call, 'Assignment is not allowed'),
        ("Activity('a')", assign, 'Call is not allowed'),
        # Broader permissions do not let the code do more.
        ('class A:\n  pass', pg.coding.CodePermission.ALL, 'ClassDef'),
    ]:
      with self.subTest(code=code, permission=permission):
        with self.assertRaisesRegex(pg.coding.CodeError, error):
          _evaluate(code, permission=permission)

  def test_raises_the_errors_that_python_raises(self):
    for code, error in [
        ("dict(a=1, **{'a': 2})", "multiple values for keyword argument 'a'"),
        ('[a for a, b in [(1, 2, 3)]]', 'too many values to unpack'),
        ('[a for a, b in [(1,)]]', 'not enough values to unpack'),
    ]:
      with self.subTest(code=code):
        with self.assertRaisesRegex(pg.coding.CodeError, re.escape(error)):
          _evaluate(code)

  def test_errors_are_located(self):
    with self.assertRaisesRegex(
        pg.coding.CodeError, "name 'y' is not defined"
    ) as context:
      _evaluate('x = 1\n\nActivity(description=y)')
    self.assertEqual(context.exception.lineno, 3)
    with self.assertRaisesRegex(
        pg.coding.CodeError, 'Accessing attributes'
    ) as context:
      _evaluate('x = 1\nx.real')
    self.assertEqual(context.exception.lineno, 2)
    with self.assertRaisesRegex(
        pg.coding.CodeError, 'Expect .* but encountered'
    ):
      _evaluate('Activity(description=1)')


if __name__ == '__main__':
  unittest.main()
