"""
Generates a self-signed CA + a server certificate/key for securing
the Flower client/server gRPC connection with TLS (step 22, closes
the NFR-02 "unauthorised access" gap).

Run once:  python scripts/generate_certs.py
Then set USE_TLS = True in config/config.py.

This is a prototype-grade self-signed setup (fine for a simulated
FL demo on localhost) - not a production PKI.
"""

import datetime
import ipaddress
import os
import sys

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import NameOID

sys.path.insert(
    0,
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..")),
)

from config.config import (
    TLS_CA_CERT_PATH,
    TLS_SERVER_CERT_PATH,
    TLS_SERVER_KEY_PATH,
)


def generate_key():
    return rsa.generate_private_key(public_exponent=65537, key_size=2048)


def build_ca():
    ca_key = generate_key()

    subject = issuer = x509.Name([
        x509.NameAttribute(NameOID.COMMON_NAME, "FYP Fraud Detection CA"),
    ])

    ca_cert = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(issuer)
        .public_key(ca_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(datetime.datetime.now(datetime.timezone.utc))
        .not_valid_after(
            datetime.datetime.now(datetime.timezone.utc)
            + datetime.timedelta(days=825)
        )
        .add_extension(
            x509.BasicConstraints(ca=True, path_length=None), critical=True,
        )
        .sign(ca_key, hashes.SHA256())
    )

    return ca_key, ca_cert


def build_server_cert(ca_key, ca_cert):
    server_key = generate_key()

    subject = x509.Name([
        x509.NameAttribute(NameOID.COMMON_NAME, "127.0.0.1"),
    ])

    server_cert = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(ca_cert.subject)
        .public_key(server_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(datetime.datetime.now(datetime.timezone.utc))
        .not_valid_after(
            datetime.datetime.now(datetime.timezone.utc)
            + datetime.timedelta(days=825)
        )
        .add_extension(
            x509.SubjectAlternativeName([
                x509.DNSName("localhost"),
                x509.IPAddress(ipaddress.ip_address("127.0.0.1")),
            ]),
            critical=False,
        )
        .sign(ca_key, hashes.SHA256())
    )

    return server_key, server_cert


def main():
    certs_dir = os.path.dirname(TLS_CA_CERT_PATH)
    os.makedirs(certs_dir, exist_ok=True)

    ca_key, ca_cert = build_ca()
    server_key, server_cert = build_server_cert(ca_key, ca_cert)

    with open(TLS_CA_CERT_PATH, "wb") as f:
        f.write(ca_cert.public_bytes(serialization.Encoding.PEM))

    with open(TLS_SERVER_CERT_PATH, "wb") as f:
        f.write(server_cert.public_bytes(serialization.Encoding.PEM))

    with open(TLS_SERVER_KEY_PATH, "wb") as f:
        f.write(
            server_key.private_bytes(
                encoding=serialization.Encoding.PEM,
                format=serialization.PrivateFormat.TraditionalOpenSSL,
                encryption_algorithm=serialization.NoEncryption(),
            )
        )

    print(f"CA certificate:     {TLS_CA_CERT_PATH}")
    print(f"Server certificate: {TLS_SERVER_CERT_PATH}")
    print(f"Server key:         {TLS_SERVER_KEY_PATH}")
    print("\nSet USE_TLS = True in config/config.py to enable.")


if __name__ == "__main__":
    main()
