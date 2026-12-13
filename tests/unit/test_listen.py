"""The listening socket: an IPv6 host must also accept IPv4, or a platform
health check over IPv4 never reaches the app."""

import socket

from lantern.app import _listen_socket


def test_ipv4_host_is_left_to_uvicorn():
    assert _listen_socket("0.0.0.0", 0) is None


def test_ipv6_host_accepts_both_families():
    sock = _listen_socket("::", 0)
    try:
        assert sock.getsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY) == 0
        sock.listen()
        port = sock.getsockname()[1]
        for family, addr in ((socket.AF_INET, "127.0.0.1"), (socket.AF_INET6, "::1")):
            with socket.socket(family, socket.SOCK_STREAM) as client:
                client.connect((addr, port))
    finally:
        sock.close()
