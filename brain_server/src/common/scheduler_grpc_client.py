from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import grpc

from proto import ballista_pb2 as pb2
from proto import ballista_pb2_grpc as pb2_grpc

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TlsConfig:
    root_certificates: Optional[bytes] = None
    private_key: Optional[bytes] = None
    certificate_chain: Optional[bytes] = None


class SchedulerGrpcClient:
    """
    Ballista Scheduler gRPC Client wrapper.
    Assumed proto definition:
      service BallistaScheduler {
          rpc ReviveOffers(ReviveOffersRequest) returns (ReviveOffersResponse);
      }
    If it doesn't match the actual definition, please adjust the stub class name/method name.
    """

    def __init__(
        self,
        target: str = "localhost:50050",
        *,
        tls: Optional[TlsConfig] = None,
        default_timeout: float = 5.0,
        channel_options: Optional[Sequence[Tuple[str, int]]] = None,
    ) -> None:
        """
        :param target: gRPC address, e.g., "localhost:50050"
        :param tls: TLS configuration (optional)
        :param default_timeout: Default timeout for each call (seconds)
        :param channel_options: gRPC channel options
        """
        self._target = target
        self._tls = tls
        self._default_timeout = default_timeout
        self._channel: Optional[grpc.aio.Channel] = None
        self._stub: Optional[pb2_grpc.BallistaSchedulerStub] = None
        self._channel_options = tuple(
            channel_options
            or [
                ("grpc.keepalive_time_ms", 20_000),
                ("grpc.keepalive_timeout_ms", 10_000),
                ("grpc.http2.max_pings_without_data", 0),
                ("grpc.keepalive_permit_without_calls", 1),
            ]
        )

    async def __aenter__(self) -> "SchedulerGrpcClient":
        await self.connect()
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        await self.close()

    async def connect(self) -> None:
        if self._channel is not None:
            return
        if self._tls:
            creds = grpc.ssl_channel_credentials(
                root_certificates=self._tls.root_certificates,
                private_key=self._tls.private_key,
                certificate_chain=self._tls.certificate_chain,
            )
            self._channel = grpc.aio.secure_channel(self._target, creds, options=self._channel_options)
        else:
            self._channel = grpc.aio.insecure_channel(self._target, options=self._channel_options)
        self._stub = pb2_grpc.SchedulerGrpcStub(self._channel)

        # Immediately check connectivity (optional)
        try:
            await self._channel.channel_ready()
        except Exception as e:
            logger.warning("Scheduler gRPC channel not ready: %s", e)

    async def close(self) -> None:
        if self._channel is not None:
            await self._channel.close()
            self._channel = None
            self._stub = None

    async def revive_offers(
        self,
        *,
        reason: Optional[str] = None,
        metadata: Optional[Sequence[Tuple[str, str]]] = None,
        timeout: Optional[float] = None,
        retry: int = 3,
        retry_backoff_sec: float = 0.5,
    ) -> pb2.ReviveOffersResponse:
        """
        Call ReviveOffers. Set request parameters according to proto fields.
        :param reason: Trigger reason (if proto defines this field)
        :param metadata: gRPC metadata
        :param timeout: Timeout for each call (seconds)
        :param retry: Number of retries
        :param retry_backoff_sec: Retry backoff (seconds)
        """
        if self._stub is None:
            await self.connect()

        assert self._stub is not None

        req_kwargs = {}
        if reason is not None:
            # If proto doesn't have reason field, TypeError will be raised; can remove this field as needed
            req_kwargs["reason"] = reason

        request = pb2.ReviveOffersParams(**req_kwargs)
        last_exc: Optional[BaseException] = None

        for attempt in range(1, max(1, retry) + 1):
            try:
                resp = await self._stub.ReviveOffers(
                    request,
                    timeout=(timeout or self._default_timeout),
                    metadata=metadata,
                )
                return resp
            except (grpc.aio.AioRpcError, grpc.RpcError) as e:
                last_exc = e
                code = e.code() if hasattr(e, "code") else None
                # Raise directly for non-retryable errors
                if code in {
                    grpc.StatusCode.INVALID_ARGUMENT,
                    grpc.StatusCode.PERMISSION_DENIED,
                    grpc.StatusCode.UNAUTHENTICATED,
                    grpc.StatusCode.UNIMPLEMENTED,
                }:
                    raise
                if attempt >= retry:
                    break
                await asyncio.sleep(retry_backoff_sec * attempt)
            except Exception as e:
                last_exc = e
                if attempt >= retry:
                    break
                await asyncio.sleep(retry_backoff_sec * attempt)

        assert last_exc is not None
        raise last_exc

    # Convenient blocking call (used in non-async environment)
    def revive_offers_blocking(
        self,
        *,
        reason: Optional[str] = None,
        metadata: Optional[Sequence[Tuple[str, str]]] = None,
        timeout: Optional[float] = None,
        retry: int = 3,
        retry_backoff_sec: float = 0.5,
    ) -> pb2.ReviveOffersResponse:
        return asyncio.run(
            self._revive_offers_one_shot(
                reason=reason, metadata=metadata, timeout=timeout, retry=retry, retry_backoff_sec=retry_backoff_sec
            )
        )

    async def _revive_offers_one_shot(
        self,
        *,
        reason: Optional[str],
        metadata: Optional[Sequence[Tuple[str, str]]],
        timeout: Optional[float],
        retry: int,
        retry_backoff_sec: float,
    ) -> pb2.ReviveOffersResponse:
        async with self:
            return await self.revive_offers(
                reason=reason,
                metadata=metadata,
                timeout=timeout,
                retry=retry,
                retry_backoff_sec=retry_backoff_sec,
            )
