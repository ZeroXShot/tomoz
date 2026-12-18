"""Direct S3 / `tomoz-gateway` streaming, SigV4 client, LRU cache and `TMZS3` stubs.

Enables `TomozIO` and `nnUNetv2_plan_and_preprocess` to read `.tmz` volumes
directly from `tomoz-gateway` (or any S3-compatible object store) without
duplicating the raw dataset onto the GPU node's local disk:

1. **Direct URIs:** pass ``s3://bucket/key.tmz`` (or ``http(s)://...``)
   directly to :meth:`tomoz.nnunet.TomozIO.read_images`, ``read_seg`` or
   ``write_seg``, or to :func:`tomoz.nifti.decode_nifti`.
2. **Transparent ``TMZS3`` stubs for nnU-Net v2:** run
   ``python -m tomoz.nnunet link-s3 s3://bucket/Dataset001 -o nnUNet_raw/Dataset001``
   to populate ``imagesTr``/``labelsTr`` with ~90-byte ``.tmz`` pointer files.
   When ``nnUNetv2_plan_and_preprocess`` scans the folder, ``TomozIO`` fetches
   each remote ``.tmz`` on demand (optionally bounded by an LRU disk cache).

Zero mandatory third-party dependencies: uses pure-Python AWS Signature V4
(path-style addressing compatible with `tomoz-gateway`, MinIO and S3) with
optional ``boto3`` delegation when ``TOMOZ_S3_BACKEND=boto3``.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import hmac
import json
import os
import tempfile
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as _ET
from dataclasses import dataclass
from pathlib import Path

#: Six-byte magic prefix of a lightweight `TMZS3` stub `.tmz` file.
STUB_MAGIC = b"TMZS3\x00"
_MAX_STUB_BYTES = 16 * 1024
_DEFAULT_CACHE_MAX_BYTES = 2 << 30  # 2 GiB


def is_remote_uri(source: str | Path) -> bool:
    """Returns `True` if `source` is an `s3://`, `http://` or `https://` URI."""
    if isinstance(source, Path):
        return False
    low = source.lower()
    return low.startswith(("s3://", "http://", "https://"))


def parse_s3_uri(uri: str) -> tuple[str, str]:
    """Splits ``s3://bucket/key`` into ``(bucket, key)`` (key may be empty for prefixes)."""
    if not uri.lower().startswith("s3://"):
        raise ValueError(f"not an s3:// URI: {uri!r}")
    rest = uri[5:]
    if "/" in rest:
        bucket, key = rest.split("/", 1)
    else:
        bucket, key = rest, ""
    if not bucket:
        raise ValueError(f"missing bucket in S3 URI: {uri!r}")
    return bucket, key.lstrip("/")


@dataclass(frozen=True)
class S3Ref:
    """Target recorded inside a `TMZS3` stub `.tmz` file."""

    uri: str
    endpoint: str | None = None
    region: str | None = None


def is_s3_stub_bytes(data: bytes | bytearray | memoryview) -> bool:
    """Returns `True` if `data` begins with the `TMZS3\\0` stub magic."""
    return len(data) >= len(STUB_MAGIC) and bytes(data[: len(STUB_MAGIC)]) == STUB_MAGIC


def is_s3_stub_file(path: str | Path) -> bool:
    """Returns `True` if local file `path` is a `TMZS3` pointer stub."""
    p = Path(path)
    if not p.is_file() or p.stat().st_size > _MAX_STUB_BYTES:
        return False
    with p.open("rb") as f:
        return f.read(len(STUB_MAGIC)) == STUB_MAGIC


def encode_s3_stub(uri: str, *, endpoint: str | None = None, region: str | None = None) -> bytes:
    """Serializes an `S3Ref` to `TMZS3` stub bytes."""
    if not is_remote_uri(uri):
        raise ValueError(f"stub target must be s3:// or http(s)://, got {uri!r}")
    payload: dict[str, str] = {"uri": uri}
    if endpoint:
        payload["endpoint"] = endpoint
    if region:
        payload["region"] = region
    return STUB_MAGIC + json.dumps(payload, separators=(",", ":")).encode("utf-8")


def write_s3_stub(
    path: str | Path,
    uri: str,
    *,
    endpoint: str | None = None,
    region: str | None = None,
) -> Path:
    """Writes a lightweight `TMZS3` `.tmz` stub pointing to `uri`."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(encode_s3_stub(uri, endpoint=endpoint, region=region))
    return p


def read_s3_stub(source: str | Path | bytes | bytearray | memoryview) -> S3Ref:
    """Parses a `TMZS3` stub from bytes or a local file path."""
    raw = bytes(source) if isinstance(source, (bytes, bytearray, memoryview)) else Path(source).read_bytes()
    if not is_s3_stub_bytes(raw):
        raise ValueError("data is not a TMZS3 stub")
    doc = json.loads(raw[len(STUB_MAGIC) :].decode("utf-8"))
    uri = doc.get("uri")
    if not isinstance(uri, str) or not is_remote_uri(uri):
        raise ValueError(f"invalid URI inside TMZS3 stub: {uri!r}")
    return S3Ref(uri=uri, endpoint=doc.get("endpoint"), region=doc.get("region"))


class S3DiskCache:
    """Process-safe bounded LRU local disk cache for fetched `.tmz` objects."""

    def __init__(self, cache_dir: str | Path, max_bytes: int = _DEFAULT_CACHE_MAX_BYTES) -> None:
        self.root = Path(cache_dir)
        self.max_bytes = max(0, int(max_bytes))
        self.root.mkdir(parents=True, exist_ok=True)

    def _entry_path(self, key: str) -> Path:
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
        return self.root / f"{digest}.tmz"

    def get(self, key: str) -> bytes | None:
        path = self._entry_path(key)
        if not path.is_file():
            return None
        try:
            os.utime(path, None)
            return path.read_bytes()
        except OSError:
            return None

    def put(self, key: str, data: bytes) -> None:
        if self.max_bytes <= 0 or len(data) > self.max_bytes:
            return
        path = self._entry_path(key)
        fd, tmp_name = tempfile.mkstemp(prefix=".tmp-", suffix=".tmz", dir=self.root)
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(data)
            os.replace(tmp_name, path)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise
        self._evict()

    def _evict(self) -> None:
        entries: list[tuple[float, int, Path]] = []
        total = 0
        for p in self.root.iterdir():
            if not p.is_file() or not p.name.endswith(".tmz") or p.name.startswith(".tmp-"):
                continue
            try:
                st = p.stat()
            except OSError:
                continue
            entries.append((st.st_mtime, st.st_size, p))
            total += st.st_size
        if total <= self.max_bytes:
            return
        entries.sort(key=lambda e: e[0])  # oldest first
        for _, size, p in entries:
            if total <= self.max_bytes:
                break
            try:
                p.unlink()
                total -= size
            except OSError:
                pass


def _hmac_sha256(key: bytes, msg: str) -> bytes:
    return hmac.new(key, msg.encode("utf-8"), hashlib.sha256).digest()


def _sigv4_headers(
    method: str,
    url: str,
    payload: bytes,
    *,
    access_key: str,
    secret_key: str,
    region: str,
    session_token: str | None = None,
) -> dict[str, str]:
    parsed = urllib.parse.urlsplit(url)
    now = _dt.datetime.now(_dt.timezone.utc)
    amz_date = now.strftime("%Y%m%dT%H%M%SZ")
    date_stamp = now.strftime("%Y%m%d")
    payload_hash = hashlib.sha256(payload).hexdigest()

    host = parsed.netloc
    canonical_uri = parsed.path or "/"
    query_pairs = urllib.parse.parse_qsl(parsed.query, keep_blank_values=True)
    query_pairs.sort()
    canonical_query = "&".join(
        f"{urllib.parse.quote(k, safe='-_.~')}={urllib.parse.quote(v, safe='-_.~')}" for k, v in query_pairs
    )

    hdrs: dict[str, str] = {
        "host": host,
        "x-amz-content-sha256": payload_hash,
        "x-amz-date": amz_date,
    }
    if session_token:
        hdrs["x-amz-security-token"] = session_token

    signed_keys = sorted(hdrs)
    canonical_headers = "".join(f"{k}:{hdrs[k].strip()}\n" for k in signed_keys)
    signed_headers = ";".join(signed_keys)
    canonical_request = "\n".join(
        [method.upper(), canonical_uri, canonical_query, canonical_headers, signed_headers, payload_hash]
    )
    credential_scope = f"{date_stamp}/{region}/s3/aws4_request"
    string_to_sign = "\n".join(
        [
            "AWS4-HMAC-SHA256",
            amz_date,
            credential_scope,
            hashlib.sha256(canonical_request.encode("utf-8")).hexdigest(),
        ]
    )
    k_date = _hmac_sha256(("AWS4" + secret_key).encode("utf-8"), date_stamp)
    k_region = _hmac_sha256(k_date, region)
    k_service = _hmac_sha256(k_region, "s3")
    k_signing = _hmac_sha256(k_service, "aws4_request")
    signature = hmac.new(k_signing, string_to_sign.encode("utf-8"), hashlib.sha256).hexdigest()

    out = {
        "Host": host,
        "x-amz-content-sha256": payload_hash,
        "x-amz-date": amz_date,
        "Authorization": (
            f"AWS4-HMAC-SHA256 Credential={access_key}/{credential_scope}, "
            f"SignedHeaders={signed_headers}, Signature={signature}"
        ),
    }
    if session_token:
        out["x-amz-security-token"] = session_token
    return out


class S3Client:
    """Minimal S3 / `tomoz-gateway` client with optional bounded disk LRU cache.

    Reads defaults from environment variables when arguments are omitted:
    `TOMOZ_S3_ENDPOINT` / `AWS_ENDPOINT_URL`, `TOMOZ_S3_ACCESS_KEY_ID` /
    `AWS_ACCESS_KEY_ID`, `TOMOZ_S3_SECRET_ACCESS_KEY` / `AWS_SECRET_ACCESS_KEY`,
    `TOMOZ_S3_REGION` / `AWS_DEFAULT_REGION`, `TOMOZ_S3_CACHE_DIR`,
    `TOMOZ_S3_CACHE_MAX_BYTES`.
    """

    def __init__(
        self,
        *,
        endpoint: str | None = None,
        access_key: str | None = None,
        secret_key: str | None = None,
        session_token: str | None = None,
        region: str | None = None,
        cache_dir: str | Path | None = None,
        cache_max_bytes: int | None = None,
        timeout: float = 60.0,
    ) -> None:
        self.endpoint = (
            endpoint or os.environ.get("TOMOZ_S3_ENDPOINT") or os.environ.get("AWS_ENDPOINT_URL") or ""
        ).rstrip("/")
        self.access_key = (
            access_key or os.environ.get("TOMOZ_S3_ACCESS_KEY_ID") or os.environ.get("AWS_ACCESS_KEY_ID")
        )
        self.secret_key = (
            secret_key
            or os.environ.get("TOMOZ_S3_SECRET_ACCESS_KEY")
            or os.environ.get("AWS_SECRET_ACCESS_KEY")
        )
        self.session_token = session_token or os.environ.get("AWS_SESSION_TOKEN")
        self.region = (
            region or os.environ.get("TOMOZ_S3_REGION") or os.environ.get("AWS_DEFAULT_REGION") or "us-east-1"
        )
        self.timeout = float(timeout)
        cdir = cache_dir if cache_dir is not None else os.environ.get("TOMOZ_S3_CACHE_DIR")
        if cache_max_bytes is None:
            env_max = os.environ.get("TOMOZ_S3_CACHE_MAX_BYTES")
            cache_max_bytes = int(env_max) if env_max else _DEFAULT_CACHE_MAX_BYTES
        self.cache = S3DiskCache(cdir, max_bytes=cache_max_bytes) if cdir else None

    def _object_url(self, bucket: str, key: str) -> str:
        base = self.endpoint or f"https://s3.{self.region}.amazonaws.com"
        quoted_key = "/".join(urllib.parse.quote(seg, safe="-_.~") for seg in key.split("/")) if key else ""
        if quoted_key:
            return f"{base}/{urllib.parse.quote(bucket, safe='-_.~')}/{quoted_key}"
        return f"{base}/{urllib.parse.quote(bucket, safe='-_.~')}"

    def _request(self, method: str, url: str, body: bytes = b"") -> bytes:
        headers: dict[str, str] = {}
        if self.access_key and self.secret_key:
            headers.update(
                _sigv4_headers(
                    method,
                    url,
                    body,
                    access_key=self.access_key,
                    secret_key=self.secret_key,
                    region=self.region,
                    session_token=self.session_token,
                )
            )
        if body:
            headers["Content-Length"] = str(len(body))
        req = urllib.request.Request(
            url,
            data=body if method in ("PUT", "POST") else None,
            headers=headers,
            method=method,
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", errors="replace")[:400]
            raise RuntimeError(f"S3 {method} {url} failed with HTTP {e.code}: {detail}") from e

    def get_bytes(self, uri: str) -> bytes:
        """Downloads an `s3://` or `http(s)://` object (using the LRU disk cache if configured)."""
        cache_key = f"{self.endpoint}|{uri}"
        if self.cache is not None:
            hit = self.cache.get(cache_key)
            if hit is not None:
                return hit

        if uri.lower().startswith("s3://"):
            bucket, key = parse_s3_uri(uri)
            if not key:
                raise ValueError(f"S3 object URI is missing key: {uri!r}")
            url = self._object_url(bucket, key)
        else:
            url = uri

        data = self._request("GET", url)
        if self.cache is not None:
            self.cache.put(cache_key, data)
        return data

    def put_bytes(self, uri: str, data: bytes) -> None:
        """Uploads `data` to an `s3://` or `http(s)://` object."""
        if uri.lower().startswith("s3://"):
            bucket, key = parse_s3_uri(uri)
            if not key:
                raise ValueError(f"S3 object URI is missing key: {uri!r}")
            url = self._object_url(bucket, key)
        else:
            url = uri
        self._request("PUT", url, data)
        if self.cache is not None:
            self.cache.put(f"{self.endpoint}|{uri}", data)

    def list_objects(self, s3_uri: str) -> list[str]:
        """Lists all keys under `s3://bucket/prefix` using S3 ListObjectsV2."""
        bucket, prefix = parse_s3_uri(s3_uri)
        if prefix and not prefix.endswith("/"):
            prefix += "/"
        keys: list[str] = []
        token: str | None = None
        while True:
            params: dict[str, str] = {"list-type": "2"}
            if prefix:
                params["prefix"] = prefix
            if token:
                params["continuation-token"] = token
            query = urllib.parse.urlencode(params)
            url = f"{self._object_url(bucket, '')}?{query}"
            xml_bytes = self._request("GET", url)
            root = _ET.fromstring(xml_bytes)
            # Handle both default S3 XML namespace and unnamespaced XML.
            ns = ""
            if root.tag.startswith("{"):
                ns = root.tag[: root.tag.index("}") + 1]
            for item in root.findall(f"{ns}Contents"):
                k_el = item.find(f"{ns}Key")
                if k_el is not None and k_el.text:
                    keys.append(k_el.text)
            trunc = root.find(f"{ns}IsTruncated")
            if trunc is not None and (trunc.text or "").lower() == "true":
                tok_el = root.find(f"{ns}NextContinuationToken")
                if tok_el is not None and tok_el.text:
                    token = tok_el.text
                    continue
            break
        return keys


def resolve_tmz_bytes(
    source: str | Path | bytes | bytearray | memoryview,
    *,
    client: S3Client | None = None,
) -> bytes:
    """Resolves raw `.tmz` bytes from local files, `TMZS3` stubs, `s3://` or `http(s)://` URIs."""
    if isinstance(source, (bytes, bytearray, memoryview)):
        raw = bytes(source)
        if is_s3_stub_bytes(raw):
            ref = read_s3_stub(raw)
            c = client or S3Client(endpoint=ref.endpoint, region=ref.region)
            return c.get_bytes(ref.uri)
        return raw

    if isinstance(source, str) and is_remote_uri(source):
        c = client or S3Client()
        return c.get_bytes(source)

    path = Path(source)
    if is_s3_stub_file(path):
        ref = read_s3_stub(path)
        c = client or S3Client(endpoint=ref.endpoint, region=ref.region)
        return c.get_bytes(ref.uri)
    return path.read_bytes()


def client_for_uri(uri: str, *, endpoint: str | None = None, region: str | None = None) -> S3Client:
    """Convenience constructor building an :class:`S3Client` for `uri`."""
    _ = uri
    return S3Client(endpoint=endpoint, region=region)


__all__ = [
    "STUB_MAGIC",
    "S3Client",
    "S3DiskCache",
    "S3Ref",
    "client_for_uri",
    "encode_s3_stub",
    "is_remote_uri",
    "is_s3_stub_bytes",
    "is_s3_stub_file",
    "parse_s3_uri",
    "read_s3_stub",
    "resolve_tmz_bytes",
    "write_s3_stub",
]
