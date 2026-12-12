# Copyright 2025 The Langfun Authors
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
import base64
import json as std_json
import marshal
import pickle
from typing import Any
import unittest
from langfun.core.structured.schema import base
from langfun.core.structured.schema import json
import pyglove as pg


_SENTINEL_CALLS: list[Any] = []


def _record_sentinel_call(value: Any) -> Any:
  _SENTINEL_CALLS.append(value)
  return value


def _bytecode_sentinel(value: Any) -> Any:
  del value
  raise AssertionError('Marshalled bytecode should not execute.')


class SentinelCallable:
  """Sentinel class for testing type and classmethod deserialization."""

  def __init__(self, value: Any):
    _SENTINEL_CALLS.append(('type', value))
    self.value = value

  @classmethod
  def trigger(cls, value: Any) -> Any:
    _SENTINEL_CALLS.append(('method', value))
    return value


class UnregisteredConvertible(pg.JSONConvertible):
  """Unregistered JSONConvertible for testing auto_import blocking."""

  auto_register = False

  def to_json(self, **kwargs):
    return self.to_json_dict({}, **kwargs)

  @classmethod
  def from_json(cls, json_value, *args, **kwargs):
    del json_value, args, kwargs
    _SENTINEL_CALLS.append('unregistered')
    return cls()


class _PickleCanary:
  """Pickle payload helper that invokes _record_sentinel_call on unpickle."""

  def __reduce__(self):
    return (_record_sentinel_call, ('opaque_pickle',))


def _any_transform_payload(
    default_value: str, transform: dict[str, Any]
) -> dict[str, Any]:
  return {
      '_type': 'pyglove.typing.Any',
      'default': default_value,
      'transform': transform,
  }


class Activity(pg.Object):
  description: str


class Itinerary(pg.Object):
  """A travel itinerary for a day."""

  day: pg.typing.Int[1, None]
  type: pg.typing.Enum['daytime', 'nighttime']
  activities: list[Activity]
  hotel: pg.typing.Annotated[
      pg.typing.Str['.*Hotel'] | None,
      'Hotel to stay if applicable.'
  ]


Itinerary.__serialization_key__ = 'Itinerary'


class Node(pg.Object):
  children: list['Node']


class SchemaReprTest(unittest.TestCase):

  def test_repr(self):
    schema = base.Schema([{'x': Itinerary}])
    self.assertEqual(
        base.schema_repr(schema, protocol='json'),
        (
            '{"result": [{"x": {"_type": "Itinerary", "day":'
            ' int(min=1), "type": "daytime" | "nighttime", "activities":'
            ' [{"_type": "%s", "description": str}], "hotel":'
            ' str(regex=.*Hotel) | None}}]}' % (
                Activity.__type_name__,
            )
        ),
    )


class ValueReprTest(unittest.TestCase):

  def test_value_repr(self):
    self.assertEqual(base.value_repr(1, protocol='json'), '{"result": 1}')

  def assert_parse_value(self, inputs, output) -> None:
    self.assertEqual(base.parse_value(inputs, protocol='json'), output)

  def test_parse_basics(self):
    self.assert_parse_value('{"result": 1}', 1)
    self.assert_parse_value('{"result": "\\"}ab{"}', '"}ab{')
    self.assert_parse_value(
        '{"result": {"x": true, "y": null}}',
        {'x': True, 'y': None},
    )
    self.assert_parse_value(
        (
            '{"result": {"_type": "%s", "description": "play"}}'
            % Activity.__type_name__
        ),
        Activity('play'),
    )
    with self.assertRaisesRegex(
        json.JsonError, 'JSONDecodeError'
    ):
      base.parse_value('{"abc", 1}', protocol='json')

    with self.assertRaisesRegex(
        json.JsonError,
        'The root node of the JSON must be a dict with key `result`'
    ):
      base.parse_value('{"abc": 1}', protocol='json')

  def test_parse_with_surrounding_texts(self):
    self.assert_parse_value('The answer is {"result": 1}.', 1)

  def test_parse_with_new_lines(self):
    self.assert_parse_value(
        """
        {
            "result": [
"foo
bar"]
        }
        """,
        ['foo\nbar'])

  def test_parse_with_escaped_backslash(self):
    # A string value ending with a literal backslash must not be mistaken for
    # an escaped closing quote. `{"result": "C:\\"}` parses to `C:\`.
    self.assert_parse_value('{"result": "C:\\\\"}', 'C:\\')

  def test_parse_with_malformated_json(self):
    with self.assertRaisesRegex(
        json.JsonError, 'No JSON dict in the output'
    ):
      base.parse_value('The answer is 1.', protocol='json')

    with self.assertRaisesRegex(
        json.JsonError,
        'Malformated JSON: missing .* closing curly braces'
    ):
      base.parse_value('{"result": 1', protocol='json')

  def _assert_rejected_as_type_error(self, payload: str, **kwargs) -> None:
    _SENTINEL_CALLS.clear()
    with self.assertRaises(json.JsonError) as cm:
      base.parse_value(payload, protocol='json', **kwargs)
    self.assertIsInstance(cm.exception.cause, TypeError)
    self.assertEqual(_SENTINEL_CALLS, [])

  def test_parse_value_untrusted_blocks_symbol_resolution_and_pickle(self):
    fn_name = (
        f'{_record_sentinel_call.__module__}.{_record_sentinel_call.__name__}'
    )
    fn_transform = {'_type': 'function', 'name': fn_name}
    fn_in_result = std_json.dumps(
        {'result': _any_transform_payload('fn_result', fn_transform)}
    )
    fn_at_root = std_json.dumps(
        _any_transform_payload('fn_root', fn_transform)
    )
    self._assert_rejected_as_type_error(fn_in_result)
    self._assert_rejected_as_type_error(fn_at_root)

    method_name = (
        f'{SentinelCallable.__module__}.{SentinelCallable.__qualname__}.trigger'
    )
    method_payload = std_json.dumps({
        'result': _any_transform_payload(
            'method_arg', {'_type': 'method', 'name': method_name}
        )
    })
    self._assert_rejected_as_type_error(method_payload)

    type_name = f'{SentinelCallable.__module__}.{SentinelCallable.__qualname__}'
    type_payload = std_json.dumps({
        'result': _any_transform_payload(
            'type_arg', {'_type': 'type', 'name': type_name}
        )
    })
    self._assert_rejected_as_type_error(type_payload)

    encoded_code = base64.b64encode(
        marshal.dumps(_bytecode_sentinel.__code__)
    ).decode('ascii')
    marshal_payload = std_json.dumps({
        'result': _any_transform_payload(
            'code_arg',
            {
                '_type': 'function',
                'name': 'marshalled_fn',
                'code': encoded_code,
                'defaults': None,
            },
        )
    })
    self._assert_rejected_as_type_error(marshal_payload)

    unregistered_name = (
        f'{UnregisteredConvertible.__module__}.'
        f'{UnregisteredConvertible.__qualname__}'
    )
    unregistered_payload = std_json.dumps(
        {'result': {'_type': unregistered_name}}
    )
    self._assert_rejected_as_type_error(unregistered_payload)
    self._assert_rejected_as_type_error(unregistered_payload, auto_import=True)

    encoded_pickle = base64.b64encode(
        pickle.dumps(_PickleCanary())
    ).decode('ascii')
    opaque_payload = std_json.dumps({
        'result': {
            '_type': 'pyglove.core.utils.json_conversion._OpaqueObject',
            'value': encoded_pickle,
        }
    })
    self._assert_rejected_as_type_error(opaque_payload)

  def test_parse_value_trusted_opt_in_and_registered_objects(self):
    # Registered pg.Object subclasses still parse under default trusted=False.
    self.assertEqual(
        base.parse_value(
            '{"result": {"_type": "%s", "description": "play"}}'
            % Activity.__type_name__,
            protocol='json',
        ),
        Activity('play'),
    )

    # Explicit trusted=True opts back in to symbol resolution.
    _SENTINEL_CALLS.clear()
    fn_name = (
        f'{_record_sentinel_call.__module__}.{_record_sentinel_call.__name__}'
    )
    payload = std_json.dumps({
        'result': _any_transform_payload(
            'trusted_arg', {'_type': 'function', 'name': fn_name}
        )
    })
    parsed = base.parse_value(payload, protocol='json', trusted=True)
    self.assertIsInstance(parsed, pg.typing.Any)
    self.assertEqual(parsed.default, 'trusted_arg')
    self.assertEqual(_SENTINEL_CALLS, ['trusted_arg'])
    _SENTINEL_CALLS.clear()


if __name__ == '__main__':
  unittest.main()
