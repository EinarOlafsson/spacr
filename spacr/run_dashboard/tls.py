"""A self-signed certificate for the local (LAN) dashboard.

Made with ``cryptography`` when it is importable, else with the ``openssl``
program; when neither exists the dashboard stays on this computer only.
"""
from __future__ import annotations

import datetime
import hashlib
import ipaddress
import os
import shutil
import subprocess
from pathlib import Path
from typing import Iterable, Optional, Tuple

__all__ = ["ensure_self_signed", "fingerprint"]

DAYS = 30


def fingerprint(cert_path: Path) -> str:
    """The SHA-256 of the certificate (DER), lower-case hex with colons.

    :param cert_path: a PEM certificate.
    """
    import ssl

    der = ssl.PEM_cert_to_DER_cert(Path(cert_path).read_text("ascii"))
    digest = hashlib.sha256(der).hexdigest()
    return ":".join(digest[i:i + 2] for i in range(0, len(digest), 2))


def _with_cryptography(cert: Path, key: Path, names: list, ips: list) -> bool:
    """Write the pair with ``cryptography``; False when it is missing."""
    try:
        from cryptography import x509
        from cryptography.hazmat.primitives import hashes, serialization
        from cryptography.hazmat.primitives.asymmetric import ec
        from cryptography.x509.oid import NameOID
    except ImportError:
        return False
    private = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, names[0] if names else "spacr")])
    now = datetime.datetime.now(datetime.timezone.utc)
    san = [x509.DNSName(n) for n in names] + [x509.IPAddress(ipaddress.ip_address(i)) for i in ips]
    built = (x509.CertificateBuilder().subject_name(name).issuer_name(name)
             .public_key(private.public_key()).serial_number(x509.random_serial_number())
             .not_valid_before(now - datetime.timedelta(minutes=5))
             .not_valid_after(now + datetime.timedelta(days=DAYS))
             .add_extension(x509.SubjectAlternativeName(san), critical=False)
             .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
             .sign(private, hashes.SHA256()))
    fd = os.open(key, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "wb") as handle:
        handle.write(private.private_bytes(
            serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption()))
    cert.write_bytes(built.public_bytes(serialization.Encoding.PEM))
    return True


def _with_openssl(cert: Path, key: Path, names: list, ips: list) -> bool:
    """Write the pair with the ``openssl`` program; False when it is missing."""
    exe = shutil.which("openssl")
    if not exe:
        return False
    san = ",".join([f"DNS:{n}" for n in names] + [f"IP:{i}" for i in ips])
    fd = os.open(key, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    os.close(fd)
    result = subprocess.run(
        [exe, "req", "-x509", "-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:prime256v1",
         "-nodes", "-keyout", str(key), "-out", str(cert), "-days", str(DAYS),
         "-subj", f"/CN={names[0] if names else 'spacr'}", "-addext", f"subjectAltName={san}"],
        capture_output=True, timeout=60, check=False)
    return result.returncode == 0 and cert.is_file()


def ensure_self_signed(directory: Path, hosts: Iterable[str]
                       ) -> Optional[Tuple[Path, Path, str]]:
    """Make (or reuse) the session certificate and key.

    :param directory: the session folder; the key is written 0600 and goes
        away with the folder.
    :param hosts: host names and IP addresses for the subject alternative names.
    :returns: ``(cert path, key path, sha256 fingerprint)``, or None when no
        backend can make one.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    cert, key = directory / "cert.pem", directory / "key.pem"
    names, ips = [], []
    for host in hosts:
        try:
            ips.append(str(ipaddress.ip_address(str(host).split("%")[0])))
        except ValueError:
            if host and host not in names:
                names.append(str(host))
    if "localhost" not in names:
        names.append("localhost")
    if not (cert.is_file() and key.is_file()):
        if not (_with_cryptography(cert, key, names, ips)
                or _with_openssl(cert, key, names, ips)):
            return None
    return cert, key, fingerprint(cert)
