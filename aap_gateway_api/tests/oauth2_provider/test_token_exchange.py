"""Unit tests for the RFC 8693 token exchange grant."""

import json
import sys
from types import ModuleType, SimpleNamespace
from urllib.parse import urlencode

import pytest
from oauthlib.common import Request
from oauthlib.oauth2.rfc6749 import errors

from aap_gateway_api.token_exchange import (
    REQUESTED_TOKEN_TYPE_ACCESS_TOKEN,
    SUBJECT_TOKEN_TYPE_JWT,
    TOKEN_EXCHANGE_GRANT_TYPE,
    TokenExchangeGrant,
    TokenExchangeServer,
    _ensure_grant_type_mapping,
)

EXCHANGE_URI = 'https://gateway.example.com/o/token/'


class StubValidator:
    """Minimal RequestValidator double for exercising the grant in isolation."""

    def __init__(self, default_scopes=None):
        self.default_scopes = default_scopes if default_scopes is not None else ['read']
        self.saved = []

    def client_authentication_required(self, request):
        return True

    def authenticate_client(self, request):
        request.client = SimpleNamespace(client_id='test-client')
        return True

    def validate_grant_type(self, client_id, grant_type, client, request):
        return True

    def get_default_scopes(self, client_id, request):
        return self.default_scopes

    def validate_scopes(self, client_id, scopes, client, request):
        return True

    def save_token(self, token, request):
        self.saved.append((token, request))


class StubTokenHandler:
    """BearerToken double returning a fixed token shaped like DOT's output."""

    def create_token(self, request, refresh_token=False):
        return {
            'access_token': 'exchanged-token',
            'token_type': 'Bearer',
            'expires_in': 3600,
            'scope': ' '.join(request.scopes),
        }


def install_fake_module(monkeypatch, name, **attrs):
    """Install a fake module in sys.modules for a call-time import.

    The grant imports its Django-side collaborators lazily inside
    validate_token_request(), so replacing the sys.modules entry is enough
    to substitute them — regardless of whether the real modules are
    importable in the current environment.
    """
    module = ModuleType(name)
    for key, value in attrs.items():
        setattr(module, key, value)
    monkeypatch.setitem(sys.modules, name, module)
    return module


def make_request(**params):
    """Build an oauthlib Request carrying a token-exchange form body."""
    body = urlencode({'grant_type': TOKEN_EXCHANGE_GRANT_TYPE, **params})
    request = Request(uri=EXCHANGE_URI, http_method='POST', body=body, headers={})
    # The real TokenEndpoint sets request.scopes before dispatching to a grant.
    request.scopes = []
    return request


def patch_collaborators(monkeypatch, payload=None, resource=None, decode_raises=None):
    """Substitute the call-time imported collaborators of the grant.

    Covers the lazily imported JWT decoder, the resource-registry user
    resolution, and DOT's GRANT_TYPE_MAPPING / application constants, so the
    grant logic can be exercised without Django configured. The dedicated
    ``test_ensure_grant_type_mapping_is_idempotent`` runs against the real
    DOT mapping in the full test environment.
    """
    if decode_raises is not None:

        def boom(token):
            raise decode_raises

        install_fake_module(monkeypatch, 'aap_gateway_api.utils.jwt_token', decode_signed_jwt=boom)
    else:
        install_fake_module(
            monkeypatch,
            'aap_gateway_api.utils.jwt_token',
            decode_signed_jwt=lambda token: payload or {},
        )

    class FakeQuerySet:
        def get(self, **kwargs):
            if isinstance(resource, Exception):
                raise resource
            return resource

    class FakeResource:
        objects = SimpleNamespace(select_related=lambda: FakeQuerySet())

    install_fake_module(monkeypatch, 'ansible_base.resource_registry.models', Resource=FakeResource)

    class FakeAbstractApplication:
        GRANT_AUTHORIZATION_CODE = 'authorization-code'
        GRANT_OPENID_HYBRID = 'openid-hybrid'

    install_fake_module(monkeypatch, 'oauth2_provider.models', AbstractApplication=FakeAbstractApplication)
    install_fake_module(monkeypatch, 'oauth2_provider.oauth2_validators', GRANT_TYPE_MAPPING={})


def active_user():
    return SimpleNamespace(username='admin', is_active=True)


@pytest.fixture
def validator():
    return StubValidator()


@pytest.fixture
def grant(validator):
    return TokenExchangeGrant(validator)


def exchange(grant, request):
    return grant.create_token_response(request, StubTokenHandler())


class TestHappyPath:
    def test_issues_access_token(self, grant, validator, monkeypatch):
        user = active_user()
        resource = SimpleNamespace(content_object=user)
        patch_collaborators(monkeypatch, payload={'sub': 'some-ansible-id'}, resource=resource)

        headers, body, status = exchange(grant, make_request(subject_token='a.jwt.token'))

        assert status == 200
        data = json.loads(body)
        assert data['access_token'] == 'exchanged-token'
        assert data['issued_token_type'] == REQUESTED_TOKEN_TYPE_ACCESS_TOKEN
        # The resolved user and minted token reach the persistence hook together.
        assert len(validator.saved) == 1
        token, saved_request = validator.saved[0]
        assert saved_request.user is user
        assert token['access_token'] == 'exchanged-token'

    def test_requested_scope_is_kept(self, grant, monkeypatch):
        patch_collaborators(monkeypatch, payload={'sub': 'x'}, resource=SimpleNamespace(content_object=active_user()))

        _, body, status = exchange(grant, make_request(subject_token='jwt', scope='read'))

        assert status == 200
        assert json.loads(body)['scope'] == 'read'

    def test_default_scopes_when_none_requested(self, grant, monkeypatch):
        patch_collaborators(monkeypatch, payload={'sub': 'x'}, resource=SimpleNamespace(content_object=active_user()))

        _, body, status = exchange(grant, make_request(subject_token='jwt'))

        assert status == 200
        assert json.loads(body)['scope'] == 'read'

    def test_subject_token_type_jwt_is_accepted(self, grant, monkeypatch):
        patch_collaborators(monkeypatch, payload={'sub': 'x'}, resource=SimpleNamespace(content_object=active_user()))

        _, _, status = exchange(grant, make_request(subject_token='jwt', subject_token_type=SUBJECT_TOKEN_TYPE_JWT))

        assert status == 200


class TestRequestValidation:
    def test_missing_subject_token(self, grant):
        _, body, status = exchange(grant, make_request())

        assert status == 400
        assert json.loads(body)['error'] == 'invalid_request'
        assert 'subject_token' in json.loads(body)['error_description']

    @pytest.mark.parametrize(
        'subject_token_type',
        ['urn:ietf:params:oauth:token-type:saml2', 'not-a-token-type'],
    )
    def test_unsupported_subject_token_type(self, grant, subject_token_type):
        _, body, status = exchange(grant, make_request(subject_token='jwt', subject_token_type=subject_token_type))

        assert status == 400
        assert json.loads(body)['error'] == 'invalid_request'

    def test_unsupported_requested_token_type(self, grant):
        _, body, status = exchange(
            grant,
            make_request(
                subject_token='jwt',
                requested_token_type='urn:ietf:params:oauth:token-type:id_token',
            ),
        )

        assert status == 400
        assert 'requested_token_type' in json.loads(body)['error_description']

    def test_wrong_grant_type(self, grant):
        request = make_request(subject_token='jwt')
        request.grant_type = 'authorization_code'

        with pytest.raises(errors.UnsupportedGrantTypeError):
            grant.validate_token_request(request)


class TestSubjectTokenValidation:
    def test_undecodable_subject_token_is_invalid_grant(self, grant, monkeypatch):
        patch_collaborators(monkeypatch, decode_raises=ValueError('bad signature'))

        _, body, status = exchange(grant, make_request(subject_token='not.a.jwt'))

        assert status == 400
        assert json.loads(body)['error'] == 'invalid_grant'

    def test_unresolvable_subject_is_invalid_grant(self, grant, monkeypatch):
        patch_collaborators(
            monkeypatch,
            payload={'sub': 'missing'},
            resource=Exception('Resource matching query does not exist.'),
        )

        _, body, status = exchange(grant, make_request(subject_token='jwt'))

        assert status == 400
        assert json.loads(body)['error'] == 'invalid_grant'

    def test_inactive_user_is_invalid_grant(self, grant, monkeypatch):
        resource = SimpleNamespace(content_object=SimpleNamespace(username='bob', is_active=False))
        patch_collaborators(monkeypatch, payload={'sub': 'x'}, resource=resource)

        _, body, status = exchange(grant, make_request(subject_token='jwt'))

        assert status == 400
        assert json.loads(body)['error'] == 'invalid_grant'


class TestServerRegistration:
    def test_grant_is_registered_alongside_standard_grants(self):
        server = TokenExchangeServer(StubValidator())

        assert TOKEN_EXCHANGE_GRANT_TYPE in server.grant_types
        assert isinstance(server.grant_types[TOKEN_EXCHANGE_GRANT_TYPE], TokenExchangeGrant)
        for standard in ('authorization_code', 'refresh_token', 'client_credentials', 'password'):
            assert standard in server.grant_types

    def test_ensure_grant_type_mapping_is_idempotent(self):
        _ensure_grant_type_mapping()
        _ensure_grant_type_mapping()

        from oauth2_provider.oauth2_validators import GRANT_TYPE_MAPPING

        assert TOKEN_EXCHANGE_GRANT_TYPE in GRANT_TYPE_MAPPING
