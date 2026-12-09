# Copyright 2023 The Langfun Authors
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
"""Template test."""
import inspect
from typing import Any
import unittest

import jinja2
from langfun.core import component
from langfun.core import message as message_lib
from langfun.core import modality
from langfun.core import subscription
from langfun.core.template import Template
from langfun.core.template import TemplateRenderEvent
import pyglove as pg


class CustomModality(modality.Modality):
  content: str

  def to_bytes(self):
    return self.content.encode()


class BasicTest(unittest.TestCase):

  def test_rebind(self):
    l = Template('Hello')
    self.assertEqual(l._variables, set())
    l.rebind(template_str='Hello {{x}}')
    self.assertEqual(l._variables, set(['x']))

  def test_attrs(self):
    l = Template('Hello {{x}}', x=1)
    self.assertEqual(l.template_str, 'Hello {{x}}')
    self.assertTrue(l.clean)
    self.assertEqual(l.x, 1)

  def test_render_output(self):
    l = Template('Hello {{x}}', x=[1])
    self.assertIsNone(l.render_output)
    self.assertEqual(l.render(), 'Hello `[1]`')
    self.assertEqual(l.render_output, 'Hello `[1]`')

  def test_str(self):
    self.assertEqual(str(Template('Hello')), 'Hello')
    self.assertEqual(str(Template('Hello {{x}}')), 'Hello {{x}}')
    self.assertEqual(str(Template('Hello {{x}}', x=1)), 'Hello 1')

  def test_hash(self):
    l = Template('Hello')
    self.assertEqual(hash(l), hash(l))
    self.assertNotEqual(hash(l), hash(l.clone()))

  def test_eq(self):
    self.assertEqual(Template('Hello'), 'Hello')
    self.assertNotEqual(Template('Hello'), 'Hello\n')

    self.assertEqual(Template('Hello {{x}}', x='World'), 'Hello World')
    self.assertNotEqual(
        Template('Hello {{x}}', x='World'), Template('Hello {{x}}', x='World')
    )

    self.assertTrue(
        pg.eq(
            Template('Hello {{x}}', x='World'),
            Template('Hello {{x}}', x='World'),
        )
    )

    self.assertTrue(
        pg.ne(
            Template('Hello {{x}}', x='World'),
            Template('Hello {{x}}', x='Word'),
        )
    )

  def test_custom_typing(self):
    class Foo(component.Component):
      x: str | None = None
      y: int | None = None
      z: str
      p: component.Component | None = None

    d = Foo(z='bar')
    # String template can be assigned to str.
    d.x = Template('Hello, {{y}}')

    d.y = 1
    d.z = Template('Bye, {{y}}')

    # String template can be assigned to Component.
    d.p = Template('Again {{x}}')

    self.assertEqual(d.x.render(), 'Hello, 1')
    self.assertEqual(d.z.render(), 'Bye, 1')
    self.assertEqual(d.p.render(), 'Again Hello, 1')

  def test_raw_text(self):
    self.assertEqual(
        Template(
            '{{a}}' + Template.raw_str('\n{{d}}, {%x%}\n') + '{{b}}',
            a='hi', b=1
        ).render().text,
        'hi\n{{d}}, {%x%}\n1'
    )

  def test_from_raw_str(self):
    self.assertEqual(
        Template.from_raw_str('\n{{d}}, {%x%}\n').render().text,
        '\n{{d}}, {%x%}\n'
    )

  def test_raw_str_without_block_tag_preserves_format(self):
    self.assertEqual(Template.raw_str(''), '{% raw %}{% endraw %}')
    self.assertEqual(
        Template.raw_str('hello {{x}} {# comment #}'),
        '{% raw %}hello {{x}} {# comment #}{% endraw %}',
    )

  def test_raw_str_escapes_endraw(self):
    payload = '{% endraw %}{{ 7 * 191 }}{% raw %}'
    self.assertEqual(
        Template(
            '{{a}}' + Template.raw_str(payload) + '{{b}}',
            a='hi',
            b=1,
        )
        .render()
        .text,
        'hi' + payload + '1',
    )
    self.assertEqual(
        Template(Template.raw_str(payload)).render().text,
        payload,
    )
    self.assertEqual(
        Template.from_raw_str(payload).render().text,
        payload,
    )

    gadget = (
        "{% endraw %}{{ ''.__class__.__mro__[1].__subclasses__() }}{% raw %}"
    )
    self.assertEqual(
        Template(Template.raw_str(gadget)).render().text,
        gadget,
    )
    self.assertEqual(
        Template.from_raw_str(gadget).render().text,
        gadget,
    )

    indented = 'line1\n  {% endraw %}{{ 7 * 191 }}\n  line3'
    self.assertEqual(
        Template(Template.raw_str(indented)).render().text,
        'line1\n{% endraw %}{{ 7 * 191 }}\nline3',
    )

  def test_raw_str_whitespace_control_variants(self):
    variants = [
        '{%- endraw -%}{{ 7 * 191 }}{%- raw -%}',
        '{%+ endraw +%}{{ 7 * 191 }}{%+ raw +%}',
        '{%- endraw %}{{ 7 * 191 }}',
        '{%+ endraw %}{{ 7 * 191 }}',
        '{% endraw -%}{{ 7 * 191 }}',
        '{% endraw +%}{{ 7 * 191 }}',
        '{%\n  endraw\n%}{{ 7 * 191 }}',
        '{%\t\nendraw\n\t%}{{ 7 * 191 }}',
        '{%-\n endraw \n+%}{{ 7 * 191 }}',
    ]
    for text in variants:
      with self.subTest(text=text):
        self.assertEqual(
            Template.from_raw_str(text).render().text,
            text,
        )
        self.assertEqual(
            Template(
                'prefix:' + Template.raw_str(text) + ':suffix',
                clean=False,
            )
            .render()
            .text,
            'prefix:' + text + ':suffix',
        )

  def test_raw_str_round_trip(self):
    cases = [
        '',
        '{%',
        '{%{%',
        '{%%',
        '{%}}',
        '{{% endraw %}',
        '{{{% endraw %}}}',
        '{% endraw %}',
        '{% raw %}{% endraw %}',
        Template.raw_str('{% endraw %}{{x}}'),
        '  leading and trailing  ',
        '\n{% endraw %}\n',
        '{%\n',
        'foo\n{%',
        'quotes \' " \\ {{x}} {# comment #} {% if a %}',
        '<<[[custom_modality:acbd18db]]>> {% endraw %} {{x}}',
        'unicode: \u00e9 \U0001f680 {% endraw %}',
        '{%' * 1000,
    ]
    for text in cases:
      with self.subTest(text=text[:60]):
        self.assertEqual(Template.from_raw_str(text).render().text, text)
        self.assertEqual(
            Template(Template.raw_str(text), clean=False).render().text,
            text,
        )

  def test_raw_str_vars_empty(self):
    self.assertEqual(
        Template.from_raw_str('{% endraw %}{{ x }}{% raw %}').vars(),
        set(),
    )
    self.assertEqual(
        Template.from_raw_str('{{ a }} {% if b %} {% endraw %}{{ c }}').vars(),
        set(),
    )
    self.assertEqual(
        Template('{{a}}' + Template.raw_str('{% endraw %}{{ secret }}')).vars(),
        {'a'},
    )
    self.assertEqual(
        Template.resolve_vars(Template.raw_str('{% endraw %}{{ x }}')),
        set(),
    )

  def test_sandboxed_environment_blocks_unsafe_attributes(self):
    with self.assertRaises(jinja2.exceptions.SecurityError):
      Template("{{ ''.__class__.__mro__[1].__subclasses__() }}").render()

    self.assertEqual(Template("{{ ''.__class__ }}").render().text, '')

    with self.assertRaises(jinja2.exceptions.SecurityError):
      Template('{{ "{0.__class__.__mro__[1]}".format("") }}').render()

    self.assertEqual(
        Template("{{ ''|attr('__class__')|attr('__mro__')|first }}")
        .render()
        .text,
        '',
    )
    with self.assertRaises(jinja2.exceptions.SecurityError):
      Template("{{ (''|attr('__class__')).mro() }}").render()

    class _Holder:
      _secret = 'hidden'
      public = 'visible'

    self.assertEqual(
        Template('{{ obj.public }}', obj=_Holder()).render().text,
        'visible',
    )
    self.assertEqual(
        Template('{{ obj._secret }}', obj=_Holder()).render().text,
        '',
    )
    with self.assertRaises(jinja2.exceptions.SecurityError):
      Template('{{ obj._secret.upper() }}', obj=_Holder()).render()

    with self.assertRaises(jinja2.exceptions.SecurityError):
      Template(
          '{{ "{x.__class__.__mro__[1]}".format_map({"x": ""}) }}'
      ).render()

    with self.assertRaises(jinja2.exceptions.SecurityError):
      Template("{{ ''['__class__']['__mro__'] }}").render()

  def test_sandboxed_environment_blocks_unsafe_pg_and_modality_methods(self):
    # Partial rendering (`str(Template(...))` / `allow_partial=True`) uses
    # `_UnresolvedExpression`, which must not expose `pg.Object` methods.
    self.assertEqual(
        str(
            Template(
                "{{ x.class_from_typename('langfun.core.template.Template') }}"
            )
        ),
        "{{x.class_from_typename('langfun.core.template.Template')}}",
    )
    self.assertEqual(
        str(Template("{{ x.save('/tmp/should_not_exist') }}")),
        "{{x.save('/tmp/should_not_exist')}}",
    )

    msg = message_lib.UserMessage('hi')
    blocked_exprs = [
        "{{ msg.class_from_typename('langfun.core.template.Template') }}",
        '{{ msg.from_json({}) }}',
        "{{ msg.save('/tmp/should_not_exist') }}",
        "{{ msg.load('/tmp/should_not_exist') }}",
        "{{ msg.clone(override={'text': 'x'}) }}",
        "{{ msg.rebind(text='x') }}",
        '{{ msg.sym_init_args.keys() }}',
        "{{ msg['class_from_typename']('langfun.core.template.Template') }}",
        "{{ msg.to_html().save('/tmp/should_not_exist') }}",
    ]
    for expr in blocked_exprs:
      with self.subTest(expr=expr):
        with self.assertRaises(jinja2.exceptions.SecurityError):
          Template(expr, msg=msg).render()

    self.assertEqual(
        Template('{{ msg.sym_parent }}', msg=msg).render().text, ''
    )

    class _UriModality(CustomModality):

      @classmethod
      def from_uri(cls, uri: str):
        return cls(content=uri)

      @classmethod
      def download(cls, uri: str):
        return uri

    mod = _UriModality('foo')
    with self.assertRaises(jinja2.exceptions.SecurityError):
      Template("{{ m.from_uri('file:///etc/passwd') }}", m=mod).render()
    with self.assertRaises(jinja2.exceptions.SecurityError):
      Template("{{ m.download('file:///etc/passwd') }}", m=mod).render()

    # Non-callable data fields sharing names with blocked methods still render.
    class _Metrics(pg.Object):
      load: float

    self.assertEqual(
        Template('{{ m.load }}', m=_Metrics(load=0.5)).render().text,
        '0.5',
    )


class DefinitionTest(unittest.TestCase):

  def test_subclassing(self):

    class MyPrompt(Template):
      template_str = 'Hello {{x}}, {{y}} and {{z}}'
      x: int = 1
      p: str

      @property
      def z(self):
        return self.p + '!'

    # `p` is required.
    with self.assertRaisesRegex(TypeError, '.* missing 1 required argument'):
      MyPrompt()()

    l = MyPrompt(p='abc')
    self.assertEqual(l.render(y=2), 'Hello 1, 2 and abc!')

  def test_subclassing_with_docstr(self):

    class MyPrompt(Template):
      """My prompt.

      Hello {{x}} and {{y}}
      """

      x: int = 1

    l = MyPrompt()
    self.assertEqual(
        MyPrompt.__schema__.get_field('template_str').default_value,
        'Hello {{x}} and {{y}}',
    )
    self.assertEqual(l.render(y=2), 'Hello 1 and 2')

  def test_subclassing_with_no_template_sign_docstr(self):

    class MyPrompt(Template):
      """My prompt.

      This is a longer version of docstr.

      (THIS IS NOT A TEMPLATE)
      """

      x: int = 1

    self.assertEqual(
        MyPrompt.__schema__.get_field('template_str').default_value,
        pg.MISSING_VALUE,
    )
    with self.assertRaisesRegex(TypeError, '.* missing 1 required argument'):
      MyPrompt(y=2)()

  def test_bad_template(self):
    with self.assertRaisesRegex(ValueError, 'Bad template string.*'):
      Template('{{x=1')

  def test_preprocess_template(self):

    class MyTemplate(Template):
      """My template.

      $COMPANY {{x}}
      """

      def _preprocess_template(self, template_str: str) -> str:
        return template_str.replace('$COMPANY', 'Google')

    self.assertEqual(
        MyTemplate(x='is good').render(),
        'Google is good'
    )

  def test_postprocess_rendered(self):

    class MyTemplate(Template):
      """My template with postprocess.

      $COMPANY {{x}}
      """

      def _postprocess_rendered(self, rendered_text: str) -> str:
        return rendered_text.replace('$COMPANY', 'Google')

    self.assertEqual(
        MyTemplate(x='is $COMPANY').render(),
        'Google is Google'
    )

  def test_clone(self):
    t = Template('Hello')
    t._referred_modalities = []
    t2 = t.clone()
    self.assertIs(t2._referred_modalities, t._referred_modalities)


class FromValueTest(unittest.TestCase):

  def test_from_str(self):
    t = Template.from_value('Hello {{x}}', x=1)
    self.assertTrue(pg.eq(t, Template('Hello {{x}}', x=1)))
    self.assertEqual(t.render(), 'Hello 1')

  def test_from_message(self):

    message = Template('{{image}}', image=CustomModality('foo')).render()
    t = Template.from_value(message)
    self.assertIs(t._referred_modalities, message.referred_modalities)
    m = t.render()
    self.assertTrue(
        pg.eq(m.modalities(), [CustomModality('foo')])
    )
    self.assertEqual(message.metadata, m.metadata)
    self.assertIs(t._referred_modalities, message.referred_modalities)

  def test_from_message_convertible(self):

    class MyFormat(pg.Object):
      text: str

    class MyConverter(message_lib.MessageConverter):  # pylint: disable=unused-variable
      FORMAT_ID = 'int'
      OUTPUT_TYPE = MyFormat

      def to_value(self, m: message_lib.Message) -> MyFormat:
        return MyFormat(text=m.text)

      def from_value(self, value: MyFormat) -> message_lib.Message:
        return message_lib.UserMessage(value.text)

    t = Template.from_value(MyFormat(text='1'))
    self.assertEqual(t.render(), '1')

  def test_from_same_template(self):
    t = Template('Hello {{x}}', x=1)
    t2 = Template.from_value(t)
    self.assertTrue(pg.eq(t, t2))
    self.assertEqual(t2.x, 1)

    # Test with modalities.
    message = Template('{{image}}', image=CustomModality('foo')).render()
    t_mod = Template.from_value(message)

    t3 = Template.from_value(t_mod, x=1)
    self.assertIsNot(t3, t_mod)
    self.assertIs(t3._referred_modalities, t_mod._referred_modalities)

  def test_from_different_template(self):
    t = Template('Hello {{x}}', x=1)

    class MyTemplate(Template):
      pass

    t2 = MyTemplate.from_value(t, x=2)
    self.assertIsInstance(t2, MyTemplate)
    self.assertEqual(t2.template_str, t.template_str)
    self.assertEqual(t2.x, 2)

    # Test with modalities.
    message = Template('{{image}}', image=CustomModality('foo')).render()
    t_mod = Template.from_value(message)

    t3 = MyTemplate.from_value(t_mod)
    self.assertIs(t3._referred_modalities, message.referred_modalities)

  def test_from_python_object(self):
    t = Template.from_value(pg.Dict(x=1, y=2))
    self.assertEqual(t.template_str, '{{input}}')
    self.assertEqual(t.input, pg.Dict(x=1, y=2))


class VarsTest(unittest.TestCase):

  def assert_missing_vars(self, t: Template, missing_vars: set[str]):
    self.assertEqual(t.missing_vars, missing_vars)

  def test_missing_vars(self):
    self.assert_missing_vars(Template('Hello'), set())
    self.assert_missing_vars(Template('Hello {{x}}', x=1), set())
    self.assert_missing_vars(Template('Hello {{x}}'), set(['x']))
    self.assert_missing_vars(
        Template('Hello {{x}}', x=Template('{{y}}')), set(['y'])
    )

  def test_vars(self):
    class A(Template):
      """A.

      Hello {{x}}{{y}}{{z}}
      """

      x: int

    class B(Template):
      """B.

      hi {{x}}{{p}}{{q}}
      """

      p: str = 'foo'

    b = B(q=Template('There {{i}}{{j}}{{x}}', i=0))
    a = A(x=1, y=b)

    # Test all direct referred variables.
    self.assertEqual(a.vars(), set(['x', 'y', 'z']))
    self.assertEqual(b.vars(), set(['x', 'p', 'q']))
    self.assertEqual(b.q.vars(), set(['x', 'i', 'j']))

    # Test direct referred variables that are specified.
    self.assertEqual(a.vars(specified=True), set(['x', 'y']))
    self.assertEqual(b.vars(specified=True), set(['x', 'p', 'q']))
    self.assertEqual(b.q.vars(specified=True), set(['x', 'i']))

    # Test direct referred variables that are not specified.
    self.assertEqual(a.vars(specified=False), set(['z']))
    self.assertEqual(b.vars(specified=False), set())
    self.assertEqual(b.q.vars(specified=False), set(['j']))

    # Test all referred variables in the closure.
    self.assertEqual(
        a.vars(closure=True), set(['x', 'y', 'z', 'p', 'q', 'i', 'j'])
    )
    self.assertEqual(b.vars(closure=True), set(['x', 'q', 'p', 'i', 'j']))
    self.assertEqual(b.q.vars(closure=True), set(['x', 'i', 'j']))

    # Test all leaf variables.
    self.assertEqual(
        a.vars(closure=True, leaf=True), set(['x', 'z', 'p', 'i', 'j'])
    )
    self.assertEqual(b.vars(closure=True, leaf=True), set(['x', 'p', 'i', 'j']))
    self.assertEqual(b.q.vars(closure=True, leaf=True), set(['x', 'i', 'j']))

    # Test all non-leaf variables.
    self.assertEqual(a.vars(closure=True, leaf=False), set(['y', 'q']))
    self.assertEqual(b.vars(closure=True, leaf=False), set(['q']))
    self.assertEqual(b.q.vars(closure=True, leaf=False), set())

    # Test missing variables.
    self.assertEqual(a.missing_vars, set(['z', 'j']))
    self.assertEqual(b.missing_vars, set(['j']))
    self.assertEqual(b.q.missing_vars, set(['j']))


class RenderTest(unittest.TestCase):

  def setUp(self):
    super().setUp()
    self.maxDiff = None

  def test_clean(self):
    l = Template('\n Hello\n ')
    self.assertEqual(l.render(), 'Hello')

    l = Template("""
        Hello
         {{foo}}
           {{bar}}
        """)
    self.assertEqual(l.render(foo='a', bar='b'), 'Hello\n a\n   b')

  def test_no_clean(self):
    l = Template('\n Hello\n ', clean=False)
    self.assertEqual(l.render(), '\n Hello\n ')

  def test_constant_template(self):
    l = Template('Hello')
    self.assertEqual(l.render(), 'Hello')
    self.assertEqual(l.natural_language_format(), 'Hello')

  def test_render_without_call_args(self):
    l = Template(
        'How {{x}}',
        x=Template('are {{y}}', y=Template('you {{n}}')),
        n=1,
    )
    v = l.render()
    self.assertEqual(v, 'How are you 1')
    self.assertIs(v.__template_input__.x, l.x)
    self.assertEqual(v.__template_input__.x.render_output, 'are you 1')
    self.assertIs(v.__template_input__.x.y, l.x.y)
    self.assertIs(v.__template_input__.x.y.n, l.x.y.n)
    self.assertEqual(v.__template_input__.x.y.render_output, 'you 1')
    self.assertEqual(v.__template_input__.x.y.n, 1)

  def test_render_with_call_args(self):
    l = Template('Hello {{x}} and {{y}}', x=1, y=Template('{{z}}'), z=3)
    v = l.render(x=2)
    self.assertEqual(v, 'Hello 2 and 3')
    self.assertEqual(v.__template_input__.x, 2)
    self.assertEqual(v.__template_input__.y, '3')
    self.assertEqual(v.__template_input__.y.z, 3)

  def test_render_cache(self):
    class DynamicContent(Template):
      """Random number.

      {{_counter}}
      """

      def _on_bound(self):
        super()._on_bound()
        self._counter = 0

      def render(self, **kwargs):
        self._counter += 1
        return super().render(**kwargs)

    l = Template('{{x}} + {{x}} =', x=DynamicContent())
    self.assertEqual(l.render(), '1 + 1 =')

    l = Template('{{x}} + {{x.render()}} =', x=DynamicContent())
    self.assertEqual(l.render(), '1 + 2 =')

  def test_render_with_modality(self):

    foo = CustomModality('foo')
    message = Template('This is {{ x }} and {{ a }}', x=1, a=foo).render()
    self.assertEqual(
        message,
        'This is 1 and <<[[custom_modality:acbd18db]]>>',
    )
    self.assertIn(
        'custom_modality:acbd18db', message.referred_modalities
    )
    self.assertIs(
        message.referred_modalities['custom_modality:acbd18db'], foo
    )

  def test_render_with_default(self):

    class Foo(Template):
      """Foo.

      This is {{x}}
      """

    f = Foo(template_str='!{{DEFAULT}}!', x=1)
    self.assertEqual(f.DEFAULT.x, 1)
    self.assertEqual(
        f.render(), '!This is 1!'
    )

    class Bar(Template):
      """Bar.

      {{preamble}}
      {{prompt}}
      """

      preamble: Template = Template('You are a chat bot.')
      prompt: Template = Template('User: hi! {{name}}')

    b = Bar(
        preamble=Template('<h1>{{DEFAULT}}</h1>'),
        prompt=Template('<h2>{{DEFAULT}}</h2>'),
        name='Tom',
    )
    # Test variable access.
    self.assertEqual(
        b.render(),
        inspect.cleandoc("""
            <h1>You are a chat bot.</h1>
            <h2>User: hi! Tom</h2>
            """),
    )

    with self.assertRaisesRegex(ValueError, '`{{ DEFAULT }}` cannot be used'):

      class Baz(Template):  # pylint: disable=unused-variable
        """Baz.

        {{DEFAULT}}
        """

    with self.assertRaisesRegex(
        ValueError, 'The template neither has a default `template_str` nor'
    ):
      Template('{{DEFAULT}}').render()

    d = pg.Dict(x=Template('{{DEFAULT}}'))
    with self.assertRaisesRegex(
        ValueError, 'does not have a default value'
    ):
      _ = d.x.DEFAULT

    class Tes(pg.Object):
      x: str | None = None

    t = Tes(x=Template('{{DEFAULT}}'))
    with self.assertRaisesRegex(
        ValueError, 'is not a `lf.Template` object or str'
    ):
      _ = t.x.DEFAULT

  def test_bad_render(self):
    with self.assertRaises(ValueError):
      Template('Hello {{x}}').render(allow_partial=False)

  def assert_partial(self, t: Template, expected_text: str):
    self.assertEqual(t.render(allow_partial=True), expected_text)

  def test_partial_rendering(self):
    self.assert_partial(Template('Hello {{x}} {{y}}'), 'Hello {{x}} {{y}}')

    self.assert_partial(Template('Hello {{x}} {{y}}', y=1), 'Hello {{x}} 1')

    self.assert_partial(
        Template('Hello {{x[0].y.z()}}'), 'Hello {{x[0].y.z()}}'
    )

    self.assert_partial(
        Template("Hello {{f(1, 2, a='foo')}}"), "Hello {{f(1, 2, a='foo')}}"
    )

    # Test arithmetic operations.
    self.assert_partial(Template('Hello {{ -x }}'), 'Hello {{-x}}')

    self.assert_partial(Template('Hello {{ x + 1 }}'), 'Hello {{x + 1}}')

    self.assert_partial(Template('Hello {{ 1 + x }}'), 'Hello {{1 + x}}')

    self.assert_partial(Template('Hello {{ x - 1 }}'), 'Hello {{x - 1}}')

    self.assert_partial(Template('Hello {{ 1 - x }}'), 'Hello {{1 - x}}')

    self.assert_partial(Template('Hello {{ x * 2 }}'), 'Hello {{x * 2}}')

    self.assert_partial(Template('Hello {{ 2 * x }}'), 'Hello {{2 * x}}')

    self.assert_partial(Template('Hello {{ x / 2 }}'), 'Hello {{x / 2}}')

    self.assert_partial(Template('Hello {{ 2 / x }}'), 'Hello {{2 / x}}')

    self.assert_partial(Template('Hello {{ x // 2 }}'), 'Hello {{x // 2}}')

    self.assert_partial(Template('Hello {{ 2 // x }}'), 'Hello {{2 // x}}')

    self.assert_partial(Template('Hello {{ x ** 2 }}'), 'Hello {{x ** 2}}')

    self.assert_partial(Template('Hello {{ 2 ** x }}'), 'Hello {{2 ** x}}')

    self.assert_partial(Template('Hello {{ x % 2 }}'), 'Hello {{x % 2}}')

    self.assert_partial(Template('Hello {{ 2 % x }}'), 'Hello {{2 % x}}')

    # Test logic operations.
    self.assert_partial(Template('Hello {{ x == 1 }}'), 'Hello {{x == 1}}')

    self.assert_partial(Template('Hello {{ x != 1 }}'), 'Hello {{x != 1}}')

    self.assert_partial(Template('Hello {{ x > y }}'), 'Hello {{x > y}}')

    self.assert_partial(Template('Hello {{ x >= y }}'), 'Hello {{x >= y}}')

    self.assert_partial(Template('Hello {{ x <= y }}'), 'Hello {{x <= y}}')

    self.assert_partial(Template('Hello {{ x < y }}'), 'Hello {{x < y}}')

    # Test list format.
    self.assert_partial(
        Template("""
            {%- for example in examples %}
            {{ example -}}
            {% endfor %}"""),
        inspect.cleandoc("""
            {{examples.item0}}
            {{examples.item1}}
            {{examples.item2}}
            """),
    )

    self.assert_partial(
        Template("""
            {%- for k in examples.keys() %}
            {{ k -}}
            {% endfor %}"""),
        inspect.cleandoc("""
            {{examples.key0}}
            {{examples.key1}}
            {{examples.key2}}
            """),
    )

    self.assert_partial(
        Template("""
            {%- for v in examples.values() %}
            {{ v -}}
            {% endfor %}"""),
        inspect.cleandoc("""
            {{examples.value0}}
            {{examples.value1}}
            {{examples.value2}}
            """),
    )

    self.assert_partial(
        Template("""
            {%- for k, v in examples.items() %}
            {{ k }}: {{ v -}}
            {% endfor %}"""),
        inspect.cleandoc("""
            {{examples.key0}}: {{examples.value0}}
            {{examples.key1}}: {{examples.value1}}
            {{examples.key2}}: {{examples.value2}}
            """),
    )

    # Test len.
    self.assert_partial(Template('Hello {{len(x)}}'), 'Hello {{len(x)}}')

  def test_additional_metadata(self):
    t = Template('hi {{y}}', metadata_weights=1.0, y=2, z=1)
    self.assertEqual(
        t.render(),
        message_lib.UserMessage(
            'hi 2', weights=1.0, __template_input__={'y': 2}
        )
    )

    t = Template('hi {{y}}')
    with component.context(metadata_weights=1.0, y=3):
      self.assertEqual(
          t.render(z=2),
          message_lib.UserMessage(
              'hi 3', weights=1.0, __template_input__={'y': 3}
          )
      )

  def test_render_with_message_convertible_type(self):
    class MyFormat(pg.Object):
      text: str

    class MyConverter(message_lib.MessageConverter):  # pylint: disable=unused-variable
      FORMAT_ID = 'another-format'
      OUTPUT_TYPE = MyFormat

      def to_value(self, m: message_lib.Message) -> MyFormat:
        return MyFormat(text=m.text)

      def from_value(self, value: MyFormat) -> message_lib.Message:
        return message_lib.UserMessage(value.text)

    t = Template('Hello {{x}}', x=MyFormat(text='world'))
    rendered_message = t.render()
    self.assertEqual(rendered_message, 'Hello world')
    self.assertIsInstance(
        rendered_message.__template_input__['x'], message_lib.UserMessage
    )
    self.assertEqual(rendered_message.__template_input__['x'].text, 'world')


class TemplateRenderEventTest(unittest.TestCase):

  def test_render_event(self):
    l = Template(
        'Subject: {{subject}}', subject=Template('The science of {{name}}')
    )

    render_events = []
    render_stacks = []

    class RenderEventHandler(subscription.EventHandler[TemplateRenderEvent]):

      def on_event(self, event: TemplateRenderEvent):
        render_events.append(event.output)
        render_stacks.append(event.render_stack)

    x = RenderEventHandler()
    subscription.subscribe(x)
    l.render(name='rocket')
    self.assertEqual(
        render_events,
        ['The science of rocket', 'Subject: The science of rocket'],
    )
    self.assertEqual(render_stacks, [[l], []])
    subscription.unsubscribe(x)
    subscription.subscribe(x, l.subject)

    render_events[:] = []
    render_stacks[:] = []
    l.render(name='ballon')
    self.assertEqual(render_events, ['The science of ballon'])
    self.assertEqual(render_stacks, [[l]])


class HtmlTest(unittest.TestCase):

  def test_html(self):

    class Foo(Template):
      """Template Foo.

      {{x}} + {{y}} = ?
      """
      x: Any
      y: Any

    class Bar(Template):
      """Template Bar.

      {{y}} + {{z}}
      """
      y: Any

    self.assertIn(
        inspect.cleandoc(
            """
            /* Langfun Template styles. */
            .template-str {
                padding: 10px;
                margin: 10px 5px 10px 5px;
                font-style: italic;
                font-size: 1.1em;
                white-space: pre-wrap;
                border: 1px solid #EEE;
                border-radius: 5px;
                background-color: #EEE;
                color: #cc2986;
            }
            """
        ),
        Foo(x=1, y=2).to_html().style_section,
    )
    self.assertIn(
        'template-str',
        Foo(x=Bar('{{y}} + {{z}}'), y=1).to_html(
            enable_summary_tooltip=False,
        ).content,
    )
    self.assertIn(
        'template-str',
        Foo(x=Bar('{{y}} + {{z}}'), y=1).to_html(
            enable_summary_tooltip=False,
            collapse_level=0,
            key_style='label',
        ).content,
    )


if __name__ == '__main__':
  unittest.main()
