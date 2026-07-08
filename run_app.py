"""Launcher: patches Windows cert-store loading (skips malformed certs), then starts Streamlit."""
import ssl
import sys


def _load_windows_store_certs(self, storename, purpose):
    try:
        for cert, encoding, trust in ssl.enum_certificates(storename):
            if encoding == "x509_asn" and (trust is True or purpose.oid in trust):
                try:
                    self.load_verify_locations(cadata=cert)
                except ssl.SSLError:
                    pass   # skip the malformed certificate instead of dying
    except PermissionError:
        pass


ssl.SSLContext._load_windows_store_certs = _load_windows_store_certs

from streamlit.web import cli

sys.argv = ["streamlit", "run", "app.py"]
sys.exit(cli.main())