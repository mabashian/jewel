"""
RFC 8693 (OAuth 2.0 Token Exchange) subset for the Gateway.

Services inside AAP receive a Gateway-signed JWT (the X-DAB-JW-TOKEN the
proxy attaches to every forwarded request) identifying the authenticated
user. That JWT is accepted by the DAB-JWT consumers in the platform, but
the Gateway's own API requires a standard OAuth2 access token. This module
lets a registered confidential client exchange such a JWT for an OAuth2
access token at /o/token/ using the RFC 8693 token-exchange grant type,
preserving the user's identity and RBAC context.

Scope of this implementation (a deliberate subset of RFC 8693):

* ``subject_token`` MUST be a Gateway-signed JWT (RS256, audience
  ``ansible-services``); ``subject_token_type`` defaults to
  ``urn:ietf:params:oauth:token-type:jwt`` when omitted.
* ``requested_token_type``, when supplied, must be
  ``urn:ietf:params:oauth:token-type:access_token`` (the only supported
  output type).
* No refresh token is issued alongside the exchanged access token.
* The ``resource`` parameter (delegation / act-as) is not supported.

The grant is registered by ``TokenExchangeServer``, a subclass of
oauthlib's ``Server`` that adds the token-exchange grant to the standard
grant registry. The server class is wired in through DOT's
``OAUTH2_SERVER_CLASS`` setting (see ``oidc_provider.py``); all standard
grants remain available, so the change is purely additive.

Import-safety note: DOT resolves ``OAUTH2_SERVER_CLASS`` eagerly while
Django settings load, which happens during app initialization. This
module therefore keeps every Django/DOT import inside functions, so that
importing it at settings time cannot trigger circular imports or touch
the app registry before it is ready.
"""

import json
import logging
from typing import Any

import oauthlib.oauth2
from oauthlib.common import Request
from oauthlib.oauth2.rfc6749 import errors, utils
from oauthlib.oauth2.rfc6749.grant_types.base import GrantTypeBase
from oauthlib.oauth2.rfc6749.tokens import BearerToken

logger = logging.getLogger('aap.gateway.token_exchange')

TOKEN_EXCHANGE_GRANT_TYPE = 'urn:ietf:params:oauth:grant-type:token-exchange'
SUBJECT_TOKEN_TYPE_JWT = 'urn:ietf:params:oauth:token-type:jwt'
REQUESTED_TOKEN_TYPE_ACCESS_TOKEN = 'urn:ietf:params:oauth:token-type:access_token'


def _ensure_grant_type_mapping() -> None:
    """Map the token-exchange URN onto existing Application grant constants.

    DOT's ``OAuth2Validator.validate_grant_type`` asserts that the requested
    grant type is present in its module-level ``GRANT_TYPE_MAPPING`` and then
    checks that the application allows one of the mapped constants. We
    require the client to be allowed the authorization-code grant, which is
    the grant type a typical confidential service client registers with.

    The extension is performed lazily (rather than at import time) because
    importing ``oauth2_provider.oauth2_validators`` at settings-load time
    would be circular, and it is idempotent so repeated calls are safe.
    """
    from oauth2_provider.oauth2_validators import GRANT_TYPE_MAPPING

    if TOKEN_EXCHANGE_GRANT_TYPE not in GRANT_TYPE_MAPPING:
        from oauth2_provider.models import AbstractApplication

        GRANT_TYPE_MAPPING[TOKEN_EXCHANGE_GRANT_TYPE] = (
            AbstractApplication.GRANT_AUTHORIZATION_CODE,
            AbstractApplication.GRANT_OPENID_HYBRID,
        )


class TokenExchangeGrant(GrantTypeBase):
    """RFC 8693 token exchange restricted to Gateway-signed JWTs."""

    def create_token_response(self, request: Request, token_handler: BearerToken) -> tuple[dict[str, str], str, int]:
        """Validate the exchange request and mint an access token.

        Returns the standard oauthlib triple of headers, JSON body and
        status code; OAuth2Errors raised during validation are converted
        into RFC 6749 section 5.2 error responses.
        """
        headers = self._get_default_headers()
        try:
            logger.debug('Validating token exchange request, %r.', request)
            self.validate_token_request(request)
        except errors.OAuth2Error as e:
            logger.debug('Client error in token exchange request, %s.', e)
            headers.update(e.headers)
            return headers, e.json, e.status_code

        token: dict[str, Any] = token_handler.create_token(request, refresh_token=False)
        token['issued_token_type'] = REQUESTED_TOKEN_TYPE_ACCESS_TOKEN

        self.request_validator.save_token(token, request)

        logger.info(
            'Issued exchanged access token to client %r for user %r.',
            request.client_id,
            getattr(getattr(request, 'user', None), 'username', None),
        )
        headers.update(self._create_cors_headers(request))
        return headers, json.dumps(token), 200

    def validate_token_request(self, request: Request) -> None:
        """Validate a token exchange request per RFC 8693 section 2.1."""
        if request.grant_type != TOKEN_EXCHANGE_GRANT_TYPE:
            raise errors.UnsupportedGrantTypeError(request=request)

        for validator in self.custom_validators.pre_token:
            validator(request)

        # RFC 8693 section 2.1: subject_token is REQUIRED.
        if not getattr(request, 'subject_token', None):
            raise errors.InvalidRequestError(description='Missing subject_token parameter.', request=request)

        subject_token_type = getattr(request, 'subject_token_type', None)
        if subject_token_type and subject_token_type != SUBJECT_TOKEN_TYPE_JWT:
            raise errors.InvalidRequestError(description='unsupported subject_token_type', request=request)

        requested_token_type = getattr(request, 'requested_token_type', None)
        if requested_token_type and requested_token_type != REQUESTED_TOKEN_TYPE_ACCESS_TOKEN:
            raise errors.InvalidRequestError(description='unsupported requested_token_type', request=request)

        # Client authentication (confidential client; HTTP Basic preferred).
        self.validate_client_authentication(request)

        # Ensure the client is authorized for this grant type. This also
        # extends DOT's GRANT_TYPE_MAPPING so the validator's assertion holds.
        _ensure_grant_type_mapping()
        self.validate_grant_type(request)

        # Validate the subject token: it must be a Gateway-signed JWT.
        from aap_gateway_api.utils.jwt_token import decode_signed_jwt

        try:
            payload = decode_signed_jwt(request.subject_token)
        except Exception as exc:  # noqa: BLE001 - any decode failure is an invalid grant
            logger.info('Token exchange: subject token validation failed: %s', exc)
            raise errors.InvalidGrantError(request=request) from exc

        # Resolve the user from the JWT subject (the ansible_id).
        from ansible_base.resource_registry.models import Resource

        try:
            resource = Resource.objects.select_related().get(ansible_id=payload['sub'])
            user = resource.content_object
        except Exception as exc:  # noqa: BLE001 - unresolvable subject is an invalid grant
            logger.info('Token exchange: subject resolution failed for sub: %s', exc)
            raise errors.InvalidGrantError(request=request) from exc

        if user is None or not getattr(user, 'is_active', False):
            raise errors.InvalidGrantError(request=request)

        request.user = user

        if not request.scopes:
            request.scopes = utils.scope_to_list(self.request_validator.get_default_scopes(request.client_id, request))
        self.validate_scopes(request)

        for validator in self.custom_validators.post_token:
            validator(request)


class TokenExchangeServer(oauthlib.oauth2.Server):
    """oauthlib Server with the RFC 8693 token exchange grant registered.

    DOT constructs this class for the /o/token/ endpoint when it is
    configured as ``OAUTH2_SERVER_CLASS``. All standard grants remain
    available; the token exchange grant is purely additive.
    """

    def __init__(
        self,
        request_validator: Any,
        token_expires_in: Any = None,
        token_generator: Any = None,
        refresh_token_generator: Any = None,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            request_validator,
            token_expires_in=token_expires_in,
            token_generator=token_generator,
            refresh_token_generator=refresh_token_generator,
            *args,
            **kwargs,
        )
        self.token_exchange_grant = TokenExchangeGrant(request_validator)
        self.grant_types[TOKEN_EXCHANGE_GRANT_TYPE] = self.token_exchange_grant
