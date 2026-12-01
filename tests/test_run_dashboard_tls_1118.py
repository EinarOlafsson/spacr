"""Run dashboard (1118) step 3: the self-signed certificate."""
import os
import ssl
import stat

import pytest

from spacr.run_dashboard import tls


def test_self_signed_certificate_loads_and_key_is_private(tmp_path):
    made = tls.ensure_self_signed(tmp_path / "s", ["myhost", "127.0.0.1", "192.168.1.9"])
    if made is None:
        pytest.skip("no certificate backend")
    cert, key, fp = made
    assert len(fp.split(":")) == 32
    assert stat.S_IMODE(os.stat(key).st_mode) == 0o600
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.load_cert_chain(cert, key)
    again = tls.ensure_self_signed(tmp_path / "s", ["myhost"])
    assert again[2] == fp                                  # reused, not remade
