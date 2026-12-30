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
"""Vertex AI generative models."""

import datetime
import functools
import os
import random
from typing import Annotated, Any, Literal

import langfun.core as lf
from langfun.core.llms import anthropic
from langfun.core.llms import gemini
from langfun.core.llms import openai_compatible
from langfun.core.llms import rest
import pyglove as pg

try:
  # pylint: disable=g-import-not-at-top
  from google import auth as google_auth
  from google.auth import exceptions as auth_exceptions
  from google.auth import credentials as credentials_lib
  from google.auth.transport import requests as auth_requests
  # pylint: enable=g-import-not-at-top

  Credentials = credentials_lib.Credentials
except ImportError:
  google_auth = None
  auth_exceptions = None
  credentials_lib = None
  auth_requests = None
  Credentials = Any


# Placeholder for sidechannel imports.


# `SUPPORTED_MODELS` record the rates of the global endpoint. Vertex AI bills
# these models 10% more on regional and multi-region endpoints: generally
# available Gemini 3 and later models
# (https://cloud.google.com/model-garden/pricing), and Claude Sonnet 4.5, Haiku
# 4.5, Opus 4.5 and later models
# (https://cloud.google.com/model-garden/partner-models/pricing).
_NON_GLOBAL_PRICE_MULTIPLIER = 1.1
_MODELS_WITH_NON_GLOBAL_PRICE_PREMIUM = frozenset([
    'gemini-4-neon',
    'gemini-4-neon-cyber-permissive',
    'gemini-4-carbon',
    'gemini-4-carbon-cyber-permissive',
    'gemini-4-argon',
    'gemini-4-argon-cyber-permissive',
    'gemini-3.8-flash',
    'gemini-3.7-flash',
    'gemini-3.5-flash',
    'gemini-3.1-flash-lite',
    'claude-opus-5-5',
    'claude-opus-5',
    'claude-opus-4-8',
    'claude-opus-4-7',
    'claude-opus-4-6',
    'claude-opus-4-5-20251101',
    'claude-sonnet-4-5-20250929',
    'claude-haiku-4-5-20251001',
])


def _scale_pricing(
    pricing: lf.ModelInfo.Pricing, factor: float
) -> lf.ModelInfo.Pricing:
  """Returns a copy of `pricing` with every rate multiplied by `factor`."""
  override: dict[str, Any] = {}
  for key, value in pricing.sym_init_args.items():
    if (
        isinstance(key, str)
        and key.startswith('cost_per_1m_')
        and value is not None
    ):
      override[key] = round(value * factor, 10)
  if pricing.next_pricing is not None:
    override['next_pricing'] = _scale_pricing(pricing.next_pricing, factor)
  return pg.clone(pricing, override=override)


def _price_for_location(
    model_info: lf.ModelInfo, location: str | None
) -> lf.ModelInfo:
  """Returns `model_info` with the rates of a Vertex AI endpoint location.

  Args:
    model_info: Model info with the rates of the global endpoint.
    location: The Vertex AI location of the endpoint. If None (unknown), the
      global endpoint rates are kept.

  Returns:
    `model_info` itself, or a copy whose rates carry the non-global premium.
  """
  if (
      location is None
      or location == 'global'
      or model_info.pricing is None
      or (model_info.alias_for or model_info.model_id)
      not in _MODELS_WITH_NON_GLOBAL_PRICE_PREMIUM
  ):
    return model_info
  return pg.clone(
      model_info,
      override=dict(
          pricing=_scale_pricing(
              model_info.pricing, _NON_GLOBAL_PRICE_MULTIPLIER
          )
      ),
  )


@pg.use_init_args(['api_endpoint'])
class VertexAI(rest.REST):
  """Base class for models served on Vertex AI.

  This class handles authentication for Vertex AI models. Subclasses,
  such as `VertexAIGemini`, `VertexAIAnthropic`, and `VertexAILlama`,
  provide specific implementations for different model families hosted
  on Vertex AI.

  **Quick Start:**

  If you are using Langfun from a Google Cloud environment (e.g., GCE, GKE)
  that has service account credentials, authentication is handled automatically.
  Otherwise, you might need to set up credentials:

  ```bash
  gcloud auth application-default login
  ```

  Then you can use a Vertex AI model:

  ```python
  import langfun as lf

  lm = lf.llms.VertexAIGemini25Flash(project='my-project', location='global')
  r = lm('Who are you?')
  print(r)
  ```
  """

  model: pg.typing.Annotated[
      pg.typing.Enum(
          pg.MISSING_VALUE,
          [
              m.model_id for m in gemini.SUPPORTED_MODELS
              if m.provider == 'VertexAI' or (
                  isinstance(m.provider, pg.hyper.OneOf)
                  and 'VertexAI' in m.provider.candidates
              )
          ]
      ),
      'The name of the model to use.',
  ]

  model: Annotated[
      str | None,
      'Model name.'
  ] = None

  project: Annotated[
      str | list[str] | None,
      (
          'Vertex AI project ID(s). Can be a single project ID or a list of '
          'project IDs for load balancing (random selection per request). '
          'For lf.LanguageModel.get(), use comma-separated values. '
          'Or set from environment variable VERTEXAI_PROJECT.'
      ),
  ] = None

  location: Annotated[
      str | None,
      (
          'Vertex AI service location. Or set from environment variable '
          'VERTEXAI_LOCATION.'
      ),
  ] = None

  credentials: Annotated[
      Credentials | None,
      (
          'Credentials to use. If None, the default credentials to the '
          'environment will be used.'
      ),
  ] = None

  # Placeholder for sidechannel parameters.

  def _on_bound(self):
    super()._on_bound()
    if google_auth is None:
      raise ValueError(
          'Please install "langfun[llm-google-vertex]" to use Vertex AI models.'
      )
    self._projects = None
    self._credentials = None

  def _initialize(self):
    project = self.project or os.environ.get('VERTEXAI_PROJECT', None)
    if not project:
      raise ValueError(
          'Please specify `project` during `__init__` or set environment '
          'variable `VERTEXAI_PROJECT` with your Vertex AI project ID.'
      )

    # Support comma-separated projects from string (for LanguageModel.get())
    if isinstance(project, str) and ',' in project:
      project = [p.strip() for p in project.split(',')]

    # Normalize to list for _projects
    if isinstance(project, str):
      self._projects = [project]
    else:
      self._projects = list(project)

    location = self.location or os.environ.get('VERTEXAI_LOCATION', None)
    if not location:
      raise ValueError(
          'Please specify `location` during `__init__` or set environment '
          'variable `VERTEXAI_LOCATION` with your Vertex AI service location.'
      )

    self._location = location

    credentials = self.credentials
    if credentials is None:
      # Use default credentials.
      credentials, _ = google_auth.default(
          scopes=['https://www.googleapis.com/auth/cloud-platform']
      )
    self._credentials = credentials

  @property
  def _project(self) -> str:
    """Returns a project ID. Randomly selects from list if multiple provided."""
    if len(self._projects) == 1:  # pyrefly: ignore[bad-argument-type]
      return self._projects[0]  # pyrefly: ignore[unsupported-operation]
    return random.choice(self._projects)  # pyrefly: ignore[bad-argument-type]

  def session(self):
    assert self._api_initialized
    assert self._credentials is not None
    assert auth_requests is not None
    s = auth_requests.AuthorizedSession(self._credentials)

    headers = dict(self.headers or {})
    # VertexAIGemini overrides headers property in Gemini, which might drop
    # headers passed in init. We try to recover them from rest.REST.
    try:
      # Bypass pytype check for descriptor access.
      getter = getattr(rest.REST.headers, '__get__', None)
      if getter:
        init_headers = getter(self, rest.REST)
        if init_headers:
          headers.update(init_headers)
    except AttributeError:
      pass
    # Placeholder for sidechannel metadata execution.

    s.headers.update(headers)
    return s

  def _sample_single(self, prompt: lf.Message) -> lf.LMSamplingResult:
    assert auth_exceptions is not None
    try:
      return super()._sample_single(prompt)
    except (
        auth_exceptions.RefreshError,
    ) as e:
      raise lf.TemporaryLMError(
          f'Failed to refresh Google authentication credentials: {e}'
      ) from e

#
# Gemini models served by Vertex AI.
#


@pg.use_init_args(['model'])
@pg.members([('api_endpoint', pg.typing.Str().freeze(''))])
class VertexAIGemini(VertexAI, gemini.Gemini):
  """Gemini models served on Vertex AI.

  **Quick Start:**

  ```python
  import langfun as lf

  # Call Gemini 1.5 Flash on Vertex AI.
  # If project and location are not specified, they will be read from
  # environment variables 'VERTEXAI_PROJECT' and 'VERTEXAI_LOCATION'.
  lm = lf.llms.VertexAIGemini25Flash(project='my-project', location='global')
  r = lm('Who are you?')
  print(r)
  ```
  """

  # Set default location to us-central1.
  location = 'us-central1'

  api_version: Annotated[
      Literal['v1', 'v1beta1'],
      'The Vertex AI API version.',
  ] = 'v1'

  @property
  def api_endpoint(self) -> str:  # pyrefly: ignore[bad-override]
    assert self._api_initialized
    project = self._project
    return (
        f'https://aiplatform.googleapis.com/{self.api_version}/projects/'
        f'{project}/locations/{self._location}/publishers/google/'
        f'models/{self.model}:generateContent'
    )

  @functools.cached_property
  def model_info(self) -> gemini.GeminiModelInfo:
    return _price_for_location(  # pyrefly: ignore[bad-return]
        pg.clone(super().model_info, override=dict(provider='VertexAI')),
        self.location or os.environ.get('VERTEXAI_LOCATION', None),
    )


#
# Production models.
#
class VertexAIGemini4Neon(VertexAIGemini):  # pylint: disable=invalid-name
  """Gemini 4 Neon GA model launched on 11/18/2026."""

  model = 'gemini-4-neon'
  # Pinned: `VertexAIGemini` defaults to `us-central1`, but the model is
  # documented on `global`, `us` and `eu` only, and `us` and `eu` bill 10% more
  # than `global`.
  location = 'global'
  # A response stops at 65,536 tokens per segment, and the `continuationToken`
  # that resumes it is documented for v1beta1 only.
  api_version = 'v1beta1'
  # The model's documented default output budget, pinned so that it bounds a
  # generation whatever the service does without one. A generation that spends
  # it is still resumed by `Gemini._sample_single`, up to
  # `_MAX_PINNED_BUDGET_HOPS` times this ceiling.
  sampling_options = lf.LMSamplingOptions(max_tokens=65_536)
  # Vertex AI lets a response run up to 20 minutes, and one segment may hold
  # 65,536 tokens, twice Gemini 4 Carbon's.
  timeout = 1200.0


class VertexAIGemini4NeonCyberPermissive(VertexAIGemini):  # pylint: disable=invalid-name
  """Gemini 4 Neon (Cyber Permissive) GA model launched on 11/23/2026."""

  model = 'gemini-4-neon-cyber-permissive'
  # Pinned: `VertexAIGemini` defaults to `us-central1` (`DENY_ALL`); this model
  # is deployed on `global`, `us`, and `eu`, and non-global endpoints bill 10%
  # more.
  location = 'global'
  # A response stops at 65,536 tokens per segment, and the `continuationToken`
  # that resumes it is documented for v1beta1 only.
  api_version = 'v1beta1'
  sampling_options = lf.LMSamplingOptions(max_tokens=65_536)
  timeout = 1200.0


class VertexAIGemini4Carbon(VertexAIGemini):  # pylint: disable=invalid-name
  """Gemini 4 Carbon GA model launched on 11/10/2026."""

  model = 'gemini-4-carbon'
  # Pinned: `VertexAIGemini` defaults to `us-central1`, but the model is
  # documented on `global`, `us` and `eu` only, and `us` and `eu` bill 10% more
  # than `global`.
  location = 'global'
  # A non-streaming response stops at 32K tokens, and the `continuationToken`
  # that resumes it is documented for v1beta1 only.
  api_version = 'v1beta1'
  # The model's documented default output budget, pinned so that it bounds a
  # generation whatever the service does without one. A generation that spends
  # it is still resumed by `Gemini._sample_single`, up to
  # `_MAX_PINNED_BUDGET_HOPS` times this ceiling.
  sampling_options = lf.LMSamplingOptions(max_tokens=65_536)
  # Vertex AI lets a response run up to 20 minutes; a 32K-token response took
  # 8 minutes on 2026-11-10.
  timeout = 1200.0


class VertexAIGemini4CarbonCyberPermissive(VertexAIGemini):  # pylint: disable=invalid-name
  """Gemini 4 Carbon (Cyber Permissive) GA model launched on 11/10/2026."""

  model = 'gemini-4-carbon-cyber-permissive'
  # Pinned: `VertexAIGemini` defaults to `us-central1` (`DENY_ALL`); this model
  # is deployed on `global` and `us` only (`eu` is not deployed), and `us`
  # bills 10% more than `global`.
  location = 'global'
  # A non-streaming response stops at 32K tokens, and the `continuationToken`
  # that resumes it is documented for v1beta1 only.
  api_version = 'v1beta1'
  sampling_options = lf.LMSamplingOptions(max_tokens=65_536)
  timeout = 1200.0


class VertexAIGemini4Argon(VertexAIGemini):  # pylint: disable=invalid-name
  """Gemini 4 Argon GA model launched on 10/13/2026."""

  model = 'gemini-4-argon'
  # Pinned: `VertexAIGemini` defaults to `us-central1`, which is not among this
  # model's available regions (`global`, `us` and `eu`).
  location = 'global'
  # A response stops at 32K tokens, and v1 rejects the `continuationToken` that
  # resumes a longer generation.
  api_version = 'v1beta1'
  # The model's documented 65,536-token output maximum. Unset, the service
  # lets one generation run to ~2^20 output tokens across continuation
  # requests; pinned, `Gemini._sample_single` still resumes a generation that
  # spends it, up to `_MAX_PINNED_BUDGET_HOPS` times this ceiling.
  sampling_options = lf.LMSamplingOptions(max_tokens=65_536)
  # A 32K-token response takes minutes; the model docs advise 15+ minutes.
  timeout = 900.0


class VertexAIGemini4ArgonCyberPermissive(VertexAIGemini):  # pylint: disable=invalid-name
  """Gemini 4 Argon (Cyber Permissive) GA model launched on 10/13/2026."""

  model = 'gemini-4-argon-cyber-permissive'
  # Pinned: `VertexAIGemini` defaults to `us-central1` (`DENY_ALL`); this model
  # is deployed on `global`, `us`, and `eu`, and non-global endpoints bill 10%
  # more.
  location = 'global'
  # A non-streaming response stops at 32K tokens, and the `continuationToken`
  # that resumes it is documented for v1beta1 only.
  api_version = 'v1beta1'
  sampling_options = lf.LMSamplingOptions(max_tokens=65_536)
  timeout = 900.0


class VertexAIGemini31ProPreview(VertexAIGemini):  # pylint: disable=invalid-name
  """Gemini 3.1 Pro Preview model launched on 02/19/2026."""

  model = 'gemini-3.1-pro-preview'
  location = 'global'


class VertexAIGemini3ProPreview(VertexAIGemini):  # pylint: disable=invalid-name
  """Gemini 3 Pro Preview model launched on 11/18/2025."""

  model = 'gemini-3-pro-preview'
  location = 'global'


class VertexAIGemini3ProImagePreview(VertexAIGemini):  # pylint: disable=invalid-name
  """Gemini 3 Pro Image Preview model for high-fidelity image generation.

  This model supports:
  - Text-to-image generation
  - Image editing (multimodal input)
  - Visual reasoning

  Key Requirements:
  - Uses v1beta1 API endpoint
  - responseModalities must include 'IMAGE'
  - Supported aspect ratios: 1:1, 16:9, 9:16, 4:3, 3:4
  - Image sizes: 1K (default), 2K, 4K
  """

  model = 'gemini-3-pro-image-preview'
  location = 'global'
  response_modalities = ['TEXT', 'IMAGE']


class VertexAIGemini3FlashPreview(VertexAIGemini):  # pylint: disable=invalid-name
  """Gemini 3 Flash Preview model launched on 12/17/2025."""

  model = 'gemini-3-flash-preview'
  location = 'global'


class VertexAIGemini35Flash(VertexAIGemini):  # pylint: disable=invalid-name
  """Gemini 3.5 Flash GA model launched on 05/19/2026."""

  model = 'gemini-3.5-flash'
  location = 'global'


class VertexAIGemini37Flash(VertexAIGemini):  # pylint: disable=invalid-name
  """Gemini 3.7 Flash GA model launched on 08/13/2026."""

  model = 'gemini-3.7-flash'
  location = 'global'


class VertexAIGemini38Flash(VertexAIGemini):  # pylint: disable=invalid-name
  """Gemini 3.8 Flash GA model launched on 09/02/2026."""

  model = 'gemini-3.8-flash'
  location = 'global'


class VertexAIGemini31FlashLitePreview(VertexAIGemini):  # pylint: disable=invalid-name
  """Gemini 3.1 Flash Lite Preview model."""

  model = 'gemini-3.1-flash-lite-preview'
  location = 'global'


class VertexAIGemini31FlashLite(VertexAIGemini):  # pylint: disable=invalid-name
  """Gemini 3.1 Flash Lite model."""

  model = 'gemini-3.1-flash-lite'
  location = 'global'


class VertexAIGemini25Pro(VertexAIGemini):  # pylint: disable=invalid-name
  """Gemini 2.5 Pro GA model launched on 06/17/2025."""

  model = 'gemini-2.5-pro'
  location = 'global'


class VertexAIGemini25Flash(VertexAIGemini):  # pylint: disable=invalid-name
  """Gemini 2.5 Flash GA model launched on 06/17/2025."""

  model = 'gemini-2.5-flash'
  location = 'global'


class VertexAIGemini25ProPreview_20250605(VertexAIGemini):  # pylint: disable=invalid-name
  """Gemini 2.5 Pro model launched on 06/05/2025."""
  model = 'gemini-2.5-pro-preview-06-05'
  location = 'global'


class VertexAIGemini25FlashPreview_20250520(VertexAIGemini):  # pylint: disable=invalid-name
  """Gemini 2.5 Flash model launched on 05/20/2025."""
  model = 'gemini-2.5-flash-preview-05-20'


class VertexAIGemini25ProPreview_20250506(VertexAIGemini):  # pylint: disable=invalid-name
  """Gemini 2.5 Pro model launched on 05/06/2025."""
  model = 'gemini-2.5-pro-preview-05-06'


class VertexAIGemini25FlashPreview_20250417(VertexAIGemini):  # pylint: disable=invalid-name
  """Gemini 2.5 Flash model launched on 04/17/2025."""
  model = 'gemini-2.5-flash-preview-04-17'


class VertexAIGemini25ProPreview_20250325(VertexAIGemini):  # pylint: disable=invalid-name
  """Gemini 2.5 Pro model launched on 03/25/2025."""
  model = 'gemini-2.5-pro-preview-03-25'


class VertexAIGemini25ProExp_20250325(VertexAIGemini):  # pylint: disable=invalid-name
  """Gemini 2.5 Pro model launched on 03/25/2025."""
  model = 'gemini-2.5-pro-exp-03-25'


class VertexAIGemini2Flash(VertexAIGemini):  # pylint: disable=invalid-name
  """Gemini Flash 2.0 model (latest stable)."""
  model = 'gemini-2.0-flash'


class VertexAIGemini2Flash_001(VertexAIGemini):  # pylint: disable=invalid-name
  """Gemini Flash 2.0 model version 001."""
  model = 'gemini-2.0-flash-001'


class VertexAIGemini2FlashLitePreview_20250205(VertexAIGemini):  # pylint: disable=invalid-name
  """Gemini 2.0 Flash lite preview model launched on 02/05/2025."""
  model = 'gemini-2.0-flash-lite-preview-02-05'


class VertexAIGemini15Pro(VertexAIGemini):  # pylint: disable=invalid-name
  """Vertex AI Gemini 1.5 Pro model (latest stable)."""
  model = 'gemini-1.5-pro'


class VertexAIGemini15Pro_002(VertexAIGemini):  # pylint: disable=invalid-name
  """Vertex AI Gemini 1.5 Pro model (version 002)."""
  model = 'gemini-1.5-pro-002'


class VertexAIGemini15Pro_001(VertexAIGemini):  # pylint: disable=invalid-name
  """Vertex AI Gemini 1.5 Pro model (version 001)."""
  model = 'gemini-1.5-pro-001'


class VertexAIGemini15Flash(VertexAIGemini):  # pylint: disable=invalid-name
  """Vertex AI Gemini 1.5 Flash model (latest stable)."""
  model = 'gemini-1.5-flash'


class VertexAIGemini15Flash_002(VertexAIGemini):  # pylint: disable=invalid-name
  """Vertex AI Gemini 1.5 Flash model (version 002)."""
  model = 'gemini-1.5-flash-002'


class VertexAIGemini15Flash_001(VertexAIGemini):  # pylint: disable=invalid-name
  """Vertex AI Gemini 1.5 Flash model (version 001)."""
  model = 'gemini-1.5-flash-001'


class VertexAIGemini15Flash8B(VertexAIGemini):  # pylint: disable=invalid-name
  """Vertex AI Gemini 1.5 Flash 8B model (latest stable)."""
  model = 'gemini-1.5-flash-8b'


class VertexAIGemini15Flash8B_001(VertexAIGemini):  # pylint: disable=invalid-name
  """Vertex AI Gemini 1.5 Flash 8B model (version 001)."""
  model = 'gemini-1.5-flash-8b-001'

#
# Experimental models.
#


class VertexAIGemini25FlashImagePreview(VertexAIGemini):  # pylint: disable=invalid-name
  """Gemini 2.5 Flash Image Preview model."""

  model = 'gemini-2.5-flash-image-preview'
  location = 'global'
  response_modalities = ['TEXT', 'IMAGE']


class VertexAIGemini2ProExp_20250205(VertexAIGemini):  # pylint: disable=invalid-name
  """Gemini Flash 2.0 Pro model launched on 02/05/2025."""
  model = 'gemini-2.0-pro-exp-02-05'


class VertexAIGemini2FlashThinkingExp_20250121(VertexAIGemini):  # pylint: disable=invalid-name
  """Gemini Flash 2.0 Thinking model launched on 01/21/2025."""
  model = 'gemini-2.0-flash-thinking-exp-01-21'
  timeout = None


class VertexAIGeminiFlash2_0Exp(VertexAIGemini):  # pylint: disable=invalid-name
  """Vertex AI Gemini 2.0 Flash model."""
  model = 'gemini-2.0-flash-exp'


class VertexAIGeminiExp_20241206(VertexAIGemini):  # pylint: disable=invalid-name
  """Vertex AI Gemini Experimental model launched on 12/06/2024."""
  model = 'gemini-exp-1206'


#
# Anthropic models on Vertex AI.
#


@pg.use_init_args(['model'])
@pg.members([('api_endpoint', pg.typing.Str().freeze(''))])
class VertexAIAnthropic(VertexAI, anthropic.Anthropic):
  """Anthropic models on VertexAI."""

  location: Annotated[
      Literal['us-east5', 'europe-west1', 'global'],
      'GCP location with Anthropic models hosted.',
  ] = 'us-east5'

  api_version = 'vertex-2023-10-16'

  @functools.cached_property
  def model_info(self) -> lf.ModelInfo:
    mi = anthropic._SUPPORTED_MODELS_BY_MODEL_ID[self.model]  # pylint: disable=protected-access
    if mi.provider != 'VertexAI':
      for m in anthropic.SUPPORTED_MODELS:
        if m.provider == 'VertexAI' and m.alias_for == self.model:
          mi = m
          self.rebind(model=mi.model_id, skip_notification=True)
          break
    return _price_for_location(mi, self.location)

  @property
  def headers(self):  # pyrefly: ignore[bad-override]
    return {
        'Content-Type': 'application/json; charset=utf-8',
    }

  @property
  def api_endpoint(self) -> str:  # pyrefly: ignore[bad-override]
    project = self._project
    model_id = str(self.model).removesuffix('@latest')
    host = (
        'aiplatform.googleapis.com'
        if self.location == 'global'
        else f'{self.location}-aiplatform.googleapis.com'
    )
    return (
        f'https://{host}/v1/projects/'
        f'{project}/locations/{self.location}/publishers/anthropic/'
        f'models/{model_id}:streamRawPredict'
    )

  def request(
      self,
      prompt: lf.Message,
      sampling_options: lf.LMSamplingOptions
  ):
    request = super().request(prompt, sampling_options)
    request['anthropic_version'] = self.api_version
    del request['model']
    return request


# pylint: disable=invalid-name


class VertexAIClaude55Opus(VertexAIAnthropic):
  """Anthropic's Claude Opus 5.5 model on VertexAI."""

  model = 'claude-opus-5-5'
  location = 'global'


class VertexAIClaude5Opus(VertexAIAnthropic):
  """Anthropic's Claude Opus 5 model on VertexAI."""

  model = 'claude-opus-5'
  location = 'global'


class VertexAIClaude48Opus(VertexAIAnthropic):
  """Anthropic's Claude 4.8 Opus model on VertexAI."""

  model = 'claude-opus-4-8'
  location = 'global'


class VertexAIClaude47Opus(VertexAIAnthropic):
  """Anthropic's Claude 4.7 Opus model on VertexAI."""

  model = 'claude-opus-4-7'
  location = 'global'


class VertexAIClaude46Opus(VertexAIAnthropic):
  """Anthropic's Claude 4.6 Opus model on VertexAI."""

  model = 'claude-opus-4-6'


class VertexAIClaude45Haiku_20251001(VertexAIAnthropic):
  """Anthropic's Claude 4.5 Haiku model on VertexAI."""
  model = 'claude-haiku-4-5@20251001'


class VertexAIClaude45Sonnet_20250929(VertexAIAnthropic):
  """Anthropic's Claude 4.5 Sonnet model on VertexAI."""
  model = 'claude-sonnet-4-5@20250929'


class VertexAIClaude45Opus_20251101(VertexAIAnthropic):
  """Anthropic's Claude 4.5 Opus model on VertexAI."""

  model = 'claude-opus-4-5@20251101'


class VertexAIClaude4Opus_20250514(VertexAIAnthropic):
  """Anthropic's Claude 4 Opus model on VertexAI."""
  model = 'claude-opus-4@20250514'
  location = 'us-east5'


class VertexAIClaude4Sonnet_20250514(VertexAIAnthropic):
  """Anthropic's Claude 4 Sonnet model on VertexAI."""
  model = 'claude-sonnet-4@20250514'
  location = 'us-east5'


class VertexAIClaude37Sonnet_20250219(VertexAIAnthropic):
  """Anthropic's Claude 3.7 model on VertexAI."""
  model = 'claude-3-7-sonnet@20250219'
  location = 'us-east5'


class VertexAIClaude35Sonnet_20241022(VertexAIAnthropic):
  """Anthropic's Claude 3.5 Sonnet model on VertexAI."""
  model = 'claude-3-5-sonnet-v2@20241022'


class VertexAIClaude35Haiku_20241022(VertexAIAnthropic):
  """Anthropic's Claude 3.5 Haiku model on VertexAI."""
  model = 'claude-3-5-haiku@20241022'


class VertexAIClaude3Opus_20240229(VertexAIAnthropic):
  """Anthropic's Claude 3 Opus model on VertexAI."""
  model = 'claude-3-opus@20240229'

# pylint: enable=invalid-name

#
# Llama models on Vertex AI.
# https://cloud.google.com/vertex-ai/generative-ai/docs/partner-models/llama
# Pricing: https://cloud.google.com/vertex-ai/generative-ai/pricing#meta-models

LLAMA_MODELS = [
    lf.ModelInfo(
        model_id='llama-3.1-405b-instruct-maas',
        in_service=True,
        model_type='instruction-tuned',
        provider='VertexAI',
        description=(
            'Llama 3.2 405B vision instruct model on VertexAI (Preview)'
        ),
        url='https://huggingface.co/meta-llama/Llama-3.1-405B',
        release_date=datetime.datetime(2024, 7, 23),
        context_length=lf.ModelInfo.ContextLength(
            max_input_tokens=128_000,
            max_output_tokens=8_192,
        ),
        pricing=lf.ModelInfo.Pricing(
            cost_per_1m_input_tokens=5.0,
            cost_per_1m_output_tokens=16.0,
        ),
        rate_limits=None,
    ),
    lf.ModelInfo(
        model_id='llama-3.2-90b-vision-instruct-maas',
        in_service=True,
        model_type='instruction-tuned',
        provider='VertexAI',
        description=(
            'Llama 3.2 90B vision instruct model on VertexAI (Preview)'
        ),
        release_date=datetime.datetime(2024, 7, 23),
        context_length=lf.ModelInfo.ContextLength(
            max_input_tokens=128_000,
            max_output_tokens=8_192,
        ),
        # Free during preview.
        pricing=None,
        rate_limits=None,
    ),
    lf.ModelInfo(
        model_id='llama-3.1-70b-instruct-maas',
        in_service=True,
        model_type='instruction-tuned',
        provider='VertexAI',
        description=(
            'Llama 3.2 70B vision instruct model on VertexAI (Preview)'
        ),
        release_date=datetime.datetime(2024, 7, 23),
        context_length=lf.ModelInfo.ContextLength(
            max_input_tokens=128_000,
            max_output_tokens=8_192,
        ),
        # Free during preview.
        pricing=None,
        rate_limits=None,
    ),
    lf.ModelInfo(
        model_id='llama-3.1-8b-instruct-maas',
        in_service=True,
        model_type='instruction-tuned',
        provider='VertexAI',
        description=(
            'Llama 3.2 8B vision instruct model on VertexAI (Preview)'
        ),
        release_date=datetime.datetime(2024, 7, 23),
        context_length=lf.ModelInfo.ContextLength(
            max_input_tokens=0,
            max_output_tokens=0,
        ),
        # Free during preview.
        pricing=None,
        rate_limits=None,
    ),
]

_LLAMA_MODELS_BY_MODEL_ID = {m.model_id: m for m in LLAMA_MODELS}


@pg.use_init_args(['model'])
@pg.members([('api_endpoint', pg.typing.Str().freeze(''))])
class VertexAILlama(VertexAI, openai_compatible.OpenAIChatCompletionAPI):
  """Llama models on VertexAI."""

  model: pg.typing.Annotated[
      pg.typing.Enum(pg.MISSING_VALUE, [m.model_id for m in LLAMA_MODELS]),
      'Llama model ID.',
  ]

  locations: Annotated[
      Literal['us-central1'],
      (
          'GCP locations with Llama models hosted. '
          'See https://cloud.google.com/vertex-ai/generative-ai/docs/partner-models/llama#regions-quotas'
      )
  ] = 'us-central1'

  @functools.cached_property
  def model_info(self) -> lf.ModelInfo:
    return _LLAMA_MODELS_BY_MODEL_ID[self.model]

  @property
  def api_endpoint(self) -> str:  # pyrefly: ignore[bad-override]
    assert self._api_initialized
    project = self._project
    return (
        f'https://{self._location}-aiplatform.googleapis.com/v1beta1/projects/'
        f'{project}/locations/{self._location}/endpoints/'
        'openapi/chat/completions'
    )

  def request(
      self,
      prompt: lf.Message,
      sampling_options: lf.LMSamplingOptions
  ):
    request = super().request(prompt, sampling_options)
    request['model'] = f'meta/{self.model}'
    return request


# pylint: disable=invalid-name
class VertexAILlama32_90B(VertexAILlama):
  """Llama 3.2 90B vision instruct model on VertexAI."""
  model = 'llama-3.2-90b-vision-instruct-maas'


class VertexAILlama31_405B(VertexAILlama):
  """Llama 3.1 405B vision instruct model on VertexAI."""
  model = 'llama-3.1-405b-instruct-maas'


class VertexAILlama31_70B(VertexAILlama):
  """Llama 3.1 70B vision instruct model on VertexAI."""
  model = 'llama-3.1-70b-instruct-maas'


class VertexAILlama31_8B(VertexAILlama):
  """Llama 3.1 8B vision instruct model on VertexAI."""
  model = 'llama-3.1-8b-instruct-maas'


# pylint: enable=invalid-name

#
# Mistral models on Vertex AI.
# pylint: disable=line-too-long
# Models: https://cloud.google.com/vertex-ai/generative-ai/docs/partner-models/mistral
# Pricing: https://cloud.google.com/vertex-ai/generative-ai/pricing#mistral-models
# pylint: enable=line-too-long

MISTRAL_MODELS = [
    lf.ModelInfo(
        model_id='mistral-large-2411',
        in_service=True,
        model_type='instruction-tuned',
        provider='VertexAI',
        description='Mistral Large model on VertexAI (GA) version 11/21/2024',
        release_date=datetime.datetime(2024, 11, 21),
        context_length=lf.ModelInfo.ContextLength(
            max_input_tokens=128_000,
            max_output_tokens=8_192,
        ),
        pricing=lf.ModelInfo.Pricing(
            cost_per_1m_input_tokens=2.0,
            cost_per_1m_output_tokens=6.0,
        ),
        rate_limits=None,
    ),
    lf.ModelInfo(
        model_id='codestral-2501',
        in_service=True,
        model_type='instruction-tuned',
        provider='VertexAI',
        description=(
            'Mistral Codestral model on VertexAI (GA) (version 01/13/2025)'
        ),
        release_date=datetime.datetime(2025, 1, 13),
        context_length=lf.ModelInfo.ContextLength(
            max_input_tokens=128_000,
            max_output_tokens=8_192,
        ),
        pricing=lf.ModelInfo.Pricing(
            cost_per_1m_input_tokens=0.3,
            cost_per_1m_output_tokens=0.9,
        ),
        rate_limits=None,
    ),
]

_MISTRAL_MODELS_BY_MODEL_ID = {m.model_id: m for m in MISTRAL_MODELS}


@pg.use_init_args(['model'])
@pg.members([('api_endpoint', pg.typing.Str().freeze(''))])
class VertexAIMistral(VertexAI, openai_compatible.OpenAIChatCompletionAPI):
  """Mistral AI models on VertexAI."""

  model: pg.typing.Annotated[
      pg.typing.Enum(pg.MISSING_VALUE, [m.model_id for m in MISTRAL_MODELS]),
      'Mistral model ID.',
  ]

  locations: Annotated[
      Literal['us-central1', 'europe-west4'],
      (
          'GCP locations with Mistral models hosted. '
          'See https://cloud.google.com/vertex-ai/generative-ai/docs/partner-models/mistral#regions-quotas'
      )
  ] = 'us-central1'

  @functools.cached_property
  def model_info(self) -> lf.ModelInfo:
    return _MISTRAL_MODELS_BY_MODEL_ID[self.model]

  @property
  def api_endpoint(self) -> str:  # pyrefly: ignore[bad-override]
    assert self._api_initialized
    project = self._project
    return (
        f'https://{self._location}-aiplatform.googleapis.com/v1/projects/'
        f'{project}/locations/{self._location}/publishers/mistralai/'
        f'models/{self.model}:rawPredict'
    )


# pylint: disable=invalid-name
class VertexAIMistralLarge_20241121(VertexAIMistral):
  """Mistral Large model on VertexAI released on 2024/11/21."""
  model = 'mistral-large-2411'


class VertexAICodestral_20250113(VertexAIMistral):
  """Mistral Nemo model on VertexAI released on 2024/07/24."""
  model = 'codestral-2501'

# pylint: enable=invalid-name


#
# Register Vertex AI models so they can be retrieved with LanguageModel.get().
#


def _register_vertexai_models():
  """Register Vertex AI models."""
  for m in gemini.SUPPORTED_MODELS:
    if m.provider == 'VertexAI' or (
        isinstance(m.provider, pg.hyper.OneOf)
        and 'VertexAI' in m.provider.candidates
    ):
      lf.LanguageModel.register(m.model_id, VertexAIGemini)

  # Registered after the generic loop so that the bare string ids resolve to
  # the location-pinned subclasses rather than the generic VertexAIGemini base
  # class.
  lf.LanguageModel.register('gemini-4-neon', VertexAIGemini4Neon)
  lf.LanguageModel.register('gemini-4-carbon', VertexAIGemini4Carbon)
  lf.LanguageModel.register('gemini-4-argon', VertexAIGemini4Argon)
  lf.LanguageModel.register(
      'gemini-4-neon-cyber-permissive', VertexAIGemini4NeonCyberPermissive
  )
  lf.LanguageModel.register(
      'gemini-4-carbon-cyber-permissive', VertexAIGemini4CarbonCyberPermissive
  )
  lf.LanguageModel.register(
      'gemini-4-argon-cyber-permissive', VertexAIGemini4ArgonCyberPermissive
  )

  for m in anthropic.SUPPORTED_MODELS:
    if m.provider == 'VertexAI':
      lf.LanguageModel.register(m.model_id, VertexAIAnthropic)

  # Override: bare model IDs resolve as VertexAI (primary use case),
  # @latest suffixes resolve as Anthropic direct API.
  lf.LanguageModel.register('claude-opus-4-6', VertexAIClaude46Opus)
  lf.LanguageModel.register('claude-opus-4-6@latest', anthropic.Anthropic)
  lf.LanguageModel.register('claude-opus-4-7', VertexAIClaude47Opus)
  lf.LanguageModel.register('claude-opus-4-7@latest', anthropic.Anthropic)
  lf.LanguageModel.register('claude-opus-4-8', VertexAIClaude48Opus)
  lf.LanguageModel.register('claude-opus-4-8@latest', anthropic.Anthropic)
  lf.LanguageModel.register('claude-opus-5', VertexAIClaude5Opus)
  lf.LanguageModel.register('claude-opus-5-5', VertexAIClaude55Opus)

  for m in LLAMA_MODELS:
    lf.LanguageModel.register(m.model_id, VertexAILlama)

  for m in MISTRAL_MODELS:
    lf.LanguageModel.register(m.model_id, VertexAIMistral)

_register_vertexai_models()
