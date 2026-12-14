import typing

import anyio
import hpack
import hyperframe
import pytest

import httpcore


class SlowWriteStream(httpcore.AsyncNetworkStream):
    """
    A stream that we can use to test cancellations during
    the request writing.
    """

    async def write(
        self, buffer: bytes, timeout: typing.Optional[float] = None
    ) -> None:
        await anyio.sleep(999)

    async def aclose(self) -> None:
        await anyio.sleep(0)


class HandshakeThenSlowWriteStream(httpcore.AsyncNetworkStream):
    """
    A stream that we can use to test cancellations during
    the HTTP/2 request writing, after allowing the initial
    handshake to complete.
    """

    def __init__(self) -> None:
        self._handshake_complete = False

    async def write(
        self, buffer: bytes, timeout: typing.Optional[float] = None
    ) -> None:
        if not self._handshake_complete:
            self._handshake_complete = True
        else:
            await anyio.sleep(999)

    async def aclose(self) -> None:
        await anyio.sleep(0)


class SlowReadStream(httpcore.AsyncNetworkStream):
    """
    A stream that we can use to test cancellations during
    the response reading.
    """

    def __init__(self, buffer: typing.List[bytes]):
        self._buffer = buffer

    async def write(self, buffer, timeout=None):
        pass

    async def read(
        self, max_bytes: int, timeout: typing.Optional[float] = None
    ) -> bytes:
        if not self._buffer:
            await anyio.sleep(999)
        return self._buffer.pop(0)

    async def aclose(self):
        await anyio.sleep(0)


class SlowWriteBackend(httpcore.AsyncNetworkBackend):
    async def connect_tcp(
        self,
        host: str,
        port: int,
        timeout: typing.Optional[float] = None,
        local_address: typing.Optional[str] = None,
        socket_options: typing.Optional[typing.Iterable[httpcore.SOCKET_OPTION]] = None,
    ) -> httpcore.AsyncNetworkStream:
        return SlowWriteStream()


class SlowReadBackend(httpcore.AsyncNetworkBackend):
    def __init__(self, buffer: typing.List[bytes]):
        self._buffer = buffer

    async def connect_tcp(
        self,
        host: str,
        port: int,
        timeout: typing.Optional[float] = None,
        local_address: typing.Optional[str] = None,
        socket_options: typing.Optional[typing.Iterable[httpcore.SOCKET_OPTION]] = None,
    ) -> httpcore.AsyncNetworkStream:
        return SlowReadStream(self._buffer)


@pytest.mark.anyio
async def test_connection_pool_timeout_during_request():
    """
    An async timeout when writing an HTTP/1.1 response on the connection pool
    should leave the pool in a consistent state.

    In this case, that means the connection will become closed, and no
    longer remain in the pool.
    """
    network_backend = SlowWriteBackend()
    async with httpcore.AsyncConnectionPool(network_backend=network_backend) as pool:
        with anyio.move_on_after(0.01):
            await pool.request("GET", "http://example.com")
        assert not pool.connections


@pytest.mark.anyio
async def test_connection_pool_timeout_during_response():
    """
    An async timeout when reading an HTTP/1.1 response on the connection pool
    should leave the pool in a consistent state.

    In this case, that means the connection will become closed, and no
    longer remain in the pool.
    """
    network_backend = SlowReadBackend(
        [
            b"HTTP/1.1 200 OK\r\n",
            b"Content-Type: plain/text\r\n",
            b"Content-Length: 1000\r\n",
            b"\r\n",
            b"Hello, world!...",
        ]
    )
    async with httpcore.AsyncConnectionPool(network_backend=network_backend) as pool:
        with anyio.move_on_after(0.01):
            await pool.request("GET", "http://example.com")
        assert not pool.connections


@pytest.mark.anyio
async def test_h11_timeout_during_request():
    """
    An async timeout on an HTTP/1.1 during the request writing
    should leave the connection in a neatly closed state.
    """
    origin = httpcore.Origin(b"http", b"example.com", 80)
    stream = SlowWriteStream()
    async with httpcore.AsyncHTTP11Connection(origin, stream) as conn:
        with anyio.move_on_after(0.01):
            await conn.request("GET", "http://example.com")
        assert conn.is_closed()


@pytest.mark.anyio
async def test_h11_timeout_during_response():
    """
    An async timeout on an HTTP/1.1 during the response reading
    should leave the connection in a neatly closed state.
    """
    origin = httpcore.Origin(b"http", b"example.com", 80)
    stream = SlowReadStream(
        [
            b"HTTP/1.1 200 OK\r\n",
            b"Content-Type: plain/text\r\n",
            b"Content-Length: 1000\r\n",
            b"\r\n",
            b"Hello, world!...",
        ]
    )
    async with httpcore.AsyncHTTP11Connection(origin, stream) as conn:
        with anyio.move_on_after(0.01):
            await conn.request("GET", "http://example.com")
        assert conn.is_closed()


@pytest.mark.xfail
@pytest.mark.anyio
async def test_h2_timeout_during_handshake():
    """
    An async timeout on an HTTP/2 during the initial handshake
    should leave the connection in a neatly closed state.
    """
    origin = httpcore.Origin(b"http", b"example.com", 80)
    stream = SlowWriteStream()
    async with httpcore.AsyncHTTP2Connection(origin, stream) as conn:
        with anyio.move_on_after(0.01):
            await conn.request("GET", "http://example.com")
        assert conn.is_closed()


@pytest.mark.xfail
@pytest.mark.anyio
async def test_h2_timeout_during_request():
    """
    An async timeout on an HTTP/2 during a request
    should leave the connection in a neatly idle state.

    The connection is not closed because it is multiplexed,
    and a timeout on one request does not require the entire
    connection be closed.
    """
    origin = httpcore.Origin(b"http", b"example.com", 80)
    stream = HandshakeThenSlowWriteStream()
    async with httpcore.AsyncHTTP2Connection(origin, stream) as conn:
        with anyio.move_on_after(0.01):
            await conn.request("GET", "http://example.com")

        assert not conn.is_closed()
        assert conn.is_idle()


@pytest.mark.xfail
@pytest.mark.anyio
async def test_h2_timeout_during_response():
    """
    An async timeout on an HTTP/2 during the response reading
    should leave the connection in a neatly idle state.

    The connection is not closed because it is multiplexed,
    and a timeout on one request does not require the entire
    connection be closed.
    """
    origin = httpcore.Origin(b"http", b"example.com", 80)
    stream = SlowReadStream(
        [
            hyperframe.frame.SettingsFrame().serialize(),
            hyperframe.frame.HeadersFrame(
                stream_id=1,
                data=hpack.Encoder().encode(
                    [
                        (b":status", b"200"),
                        (b"content-type", b"plain/text"),
                    ]
                ),
                flags=["END_HEADERS"],
            ).serialize(),
            hyperframe.frame.DataFrame(
                stream_id=1, data=b"Hello, world!...", flags=[]
            ).serialize(),
        ]
    )
    async with httpcore.AsyncHTTP2Connection(origin, stream) as conn:
        with anyio.move_on_after(0.01):
            await conn.request("GET", "http://example.com")

        assert not conn.is_closed()
        assert conn.is_idle()


@pytest.mark.anyio
async def test_h2_concurrent_init_failure():
    """
    When the first caller fails _send_connection_init() while a second caller
    is queued behind _init_lock, the second caller sees ConnectionNotAvailable
    and decrements _request_count instead of writing on a closed H2 state.
    """

    class BlockedInitStream(httpcore.AsyncMockStream):
        def __init__(self) -> None:
            super().__init__([], http2=True)
            self.write_started = anyio.Event()
            self.allow_write = anyio.Event()

        async def write(
            self, buffer: bytes, timeout: typing.Optional[float] = None
        ) -> None:
            self.write_started.set()
            await self.allow_write.wait()
            raise httpcore.WriteError("init write failed")

    origin = httpcore.Origin(b"https", b"example.com", 443)
    stream = BlockedInitStream()
    results: typing.List[Exception] = []

    async with httpcore.AsyncHTTP2Connection(origin=origin, stream=stream) as conn:

        async def do_req() -> None:
            try:
                await conn.request("GET", "https://example.com/")
            except (httpcore.WriteError, httpcore.ConnectionNotAvailable) as exc:
                results.append(exc)

        async with anyio.create_task_group() as tg:
            tg.start_soon(do_req)
            await stream.write_started.wait()
            tg.start_soon(do_req)
            while conn._request_count < 2:
                await anyio.sleep(0)
            await anyio.sleep(0)
            stream.allow_write.set()

        assert any(isinstance(exc, httpcore.WriteError) for exc in results)
        assert any(isinstance(exc, httpcore.ConnectionNotAvailable) for exc in results)
        assert conn._request_count == 0
        assert conn.is_closed()


@pytest.mark.anyio
async def test_h2_stream_slot_queuing_and_close_wakeup():
    """
    Requests waiting on a full stream slot queue cleanly, resume when a slot
    opens, and wake up with ConnectionNotAvailable if the connection closes.
    """
    encoder = hpack.Encoder()
    headers_data = encoder.encode(
        [(b":status", b"200"), (b"content-type", b"plain/text")]
    )
    frames = [
        b"".join(
            [
                hyperframe.frame.SettingsFrame().serialize(),
                hyperframe.frame.HeadersFrame(
                    stream_id=1, data=headers_data, flags=["END_HEADERS"]
                ).serialize(),
                hyperframe.frame.DataFrame(
                    stream_id=1, data=b"first", flags=["END_STREAM"]
                ).serialize(),
            ]
        ),
        b"".join(
            [
                hyperframe.frame.HeadersFrame(
                    stream_id=3, data=headers_data, flags=["END_HEADERS"]
                ).serialize(),
                hyperframe.frame.DataFrame(
                    stream_id=3, data=b"second", flags=["END_STREAM"]
                ).serialize(),
            ]
        ),
    ]
    origin = httpcore.Origin(b"https", b"example.com", 443)

    # 1. Queued waiter wakes cleanly when active stream completes.
    async with httpcore.AsyncHTTP2Connection(
        origin=origin, stream=httpcore.AsyncMockStream(list(frames), http2=True)
    ) as conn:
        second_resp: typing.Optional[httpcore.Response] = None

        async def queued_req() -> None:
            nonlocal second_resp
            second_resp = await conn.request("GET", "https://example.com/2")

        async with anyio.create_task_group() as tg:
            async with conn.stream("GET", "https://example.com/1") as resp1:
                tg.start_soon(queued_req)
                while not conn._stream_waiters:
                    await anyio.sleep(0)
                await resp1.aread()
                assert resp1.content == b"first"

        assert second_resp is not None
        assert second_resp.content == b"second"
        assert conn.is_idle()

    # 2. Queued waiter wakes with ConnectionNotAvailable when conn.aclose() runs,
    #    and cancelling a queued waiter removes it without leaking stream slots.
    async with httpcore.AsyncHTTP2Connection(
        origin=origin, stream=httpcore.AsyncMockStream(list(frames), http2=True)
    ) as conn:
        cancelled_scope: typing.Optional[anyio.CancelScope] = None
        close_exc: typing.Optional[Exception] = None

        async def cancelled_waiter() -> None:
            nonlocal cancelled_scope
            with anyio.CancelScope() as scope:
                cancelled_scope = scope
                await conn.request("GET", "https://example.com/cancel")

        async def closed_waiter() -> None:
            nonlocal close_exc
            try:
                await conn.request("GET", "https://example.com/closed")
            except httpcore.ConnectionNotAvailable as exc:
                close_exc = exc

        async with anyio.create_task_group() as tg:
            async with conn.stream("GET", "https://example.com/1") as resp1:
                tg.start_soon(cancelled_waiter)
                while len(conn._stream_waiters) < 1:
                    await anyio.sleep(0)
                assert cancelled_scope is not None
                cancelled_scope.cancel()
                while conn._stream_waiters:
                    await anyio.sleep(0)

                tg.start_soon(closed_waiter)
                while len(conn._stream_waiters) < 1:
                    await anyio.sleep(0)
                await resp1.aread()
                assert resp1.content == b"first"
                await conn.aclose()

        assert isinstance(close_exc, httpcore.ConnectionNotAvailable)
        assert not conn._stream_waiters
        assert conn.is_closed()
