"""Which network addresses the dashboard may listen on: private ones only."""
from __future__ import annotations

import ipaddress
import socket
from typing import List

__all__ = ["is_public", "lan_addresses", "is_loopback"]

_CGNAT = ipaddress.ip_network("100.64.0.0/10")


def _parse(address: str):
    """The address as an ``ipaddress`` object, or None."""
    try:
        return ipaddress.ip_address(str(address).split("%")[0])
    except ValueError:
        return None


def is_loopback(address: str) -> bool:
    """True for 127.0.0.0/8 and ::1.

    :param address: an IP address.
    """
    ip = _parse(address)
    return bool(ip is not None and ip.is_loopback)


def is_public(address: str) -> bool:
    """True when ``address`` is not loopback, private, ULA or 100.64/10.

    An address that cannot be read, and the unspecified address (0.0.0.0, ::),
    count as public: the dashboard refuses to bind to them.

    :param address: an IP address.
    """
    ip = _parse(address)
    if ip is None or ip.is_unspecified or ip.is_multicast:
        return True
    if ip.is_loopback:
        return False
    if ip.version == 4 and ip in _CGNAT:
        return False
    return not ip.is_private


def lan_addresses() -> List[str]:
    """This computer's private addresses (RFC 1918, 100.64/10, ULA); never link-local.

    Loopback is not listed.
    """
    found: List[str] = []

    def add(text: str) -> None:
        """Keep one address when it is private and not link-local."""
        ip = _parse(text)
        if ip is None or ip.is_loopback or ip.is_link_local or ip.is_unspecified:
            return
        if not is_public(text) and str(ip) not in found:
            found.append(str(ip))

    try:
        for info in socket.getaddrinfo(socket.gethostname(), None):
            add(info[4][0])
    except OSError:
        pass
    try:  # the address the default route would use; sends nothing
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
            probe.connect(("10.255.255.255", 1))
            add(probe.getsockname()[0])
    except OSError:
        pass
    return found
