"""Read-only imports, immutable image copies, and a transactional ingestion index."""

import hashlib
import os
import sqlite3
import tempfile
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path, PureWindowsPath
from urllib.parse import urlsplit
from urllib.request import url2pathname
from uuid import uuid4

import boto3
from botocore.config import Config
from boto3.exceptions import S3UploadFailedError
from botocore.exceptions import BotoCoreError, ClientError
from PIL import Image, ImageOps

from .http_models import Accepted, AssetResponse, IngestItem, IngestRequest, IngestResponse, MediaURLs, Rejected
from .models import CanonicalAssetRecordV2

MIN_SIDE = 768
MAX_BYTES = 128 * 1024 * 1024
MAX_PIXELS = 48_000_000
FORMATS = {"JPEG": ("jpg", "image/jpeg"), "PNG": ("png", "image/png"), "WEBP": ("webp", "image/webp"),
           "TIFF": ("tif", "image/tiff"), "BMP": ("bmp", "image/bmp")}


class InvalidImage(ValueError):
    """The individual input could not be decoded within image import limits."""


class ServiceError(Exception):
    def __init__(self, status: int, code: str, message: str, **details):
        super().__init__(message)
        self.status = status
        self.code = code
        self.details = details


@dataclass(frozen=True)
class StorageConfig:
    import_root: Path
    data_root: Path
    s3_endpoint: str | None = None
    s3_public_endpoint: str | None = None
    bucket: str = "agm-assets"

    @classmethod
    def from_env(cls):
        return cls(Path(os.getenv("AGM_IMPORT_ROOT", "imports")),
                   Path(os.getenv("AGM_DATA_ROOT", "state")),
                   os.getenv("AGM_S3_ENDPOINT") or None,
                   os.getenv("AGM_S3_PUBLIC_ENDPOINT") or None,
                   os.getenv("AGM_S3_BUCKET", "agm-assets"))


class S3Objects:
    def __init__(self, config: StorageConfig):
        kwargs = dict(region_name=os.getenv("AWS_DEFAULT_REGION", "us-east-1"),
                      config=Config(signature_version="s3v4", s3={"addressing_style": "path"},
                                    connect_timeout=3, read_timeout=30, retries={"max_attempts": 2}))
        self.bucket = config.bucket
        self.internal = boto3.client("s3", endpoint_url=config.s3_endpoint, **kwargs)
        self.public = boto3.client("s3", endpoint_url=config.s3_public_endpoint or config.s3_endpoint, **kwargs)

    def publish(self, source: Path, key: str, mime: str) -> str:
        try:
            self.internal.upload_file(str(source), self.bucket, key, ExtraArgs={"ContentType": mime})
        except (BotoCoreError, ClientError, S3UploadFailedError) as err:
            raise ServiceError(503, "ERR_SERVICE_UNAVAILABLE", "Object storage upload failed.",
                               service="object_storage") from err
        return f"s3://{self.bucket}/{key}"

    def signed(self, key: str) -> str:
        return self.public.generate_presigned_url("get_object", Params={"Bucket": self.bucket, "Key": key},
                                                  ExpiresIn=3600)


class AssetStore:
    def __init__(self, config: StorageConfig):
        self.import_root = config.import_root.resolve()
        self.data_root = config.data_root.resolve()
        if self.data_root.is_relative_to(self.import_root) or self.import_root.is_relative_to(self.data_root):
            raise ValueError("AGM_IMPORT_ROOT and AGM_DATA_ROOT must be disjoint")
        self.data_root.mkdir(parents=True, exist_ok=True)
        self.index = self.data_root / "ingest.sqlite3"
        self.objects = S3Objects(config) if config.s3_endpoint else None
        with closing(self.connect()) as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("""CREATE TABLE IF NOT EXISTS imports (
                asset_id TEXT PRIMARY KEY, raw_key TEXT NOT NULL, preview_key TEXT NOT NULL,
                record_json TEXT NOT NULL)""")

    def connect(self):
        return sqlite3.connect(self.index, timeout=45)

    def source_path(self, value: str) -> Path:
        try:
            uri = urlsplit(value)
            if uri.scheme == "file" and uri.netloc in ("", "localhost") and not (uri.query or uri.fragment):
                value = url2pathname(uri.path)
            elif uri.scheme and not (os.name == "nt" and len(uri.scheme) == 1 and PureWindowsPath(value).drive):
                raise InvalidImage("only mounted files can be imported")
            if value.startswith(("//", "\\\\")):
                raise InvalidImage("network shares cannot be imported by URI")
            path = (self.import_root / value).resolve(strict=True)
            if not path.is_relative_to(self.import_root) or not path.is_file():
                raise InvalidImage("file outside the import directory")
            return path
        except (OSError, ValueError, RuntimeError) as err:
            raise InvalidImage("invalid import path") from err

    @staticmethod
    def stage(source: Path, staged: Path) -> str:
        digest = hashlib.sha256()
        size = 0
        try:
            infile = source.open("rb")
        except OSError as err:
            raise InvalidImage("unreadable image") from err
        with infile, staged.open("xb") as out:
            while True:
                chunk = infile.read(1024 * 1024)
                if not chunk:
                    break
                size += len(chunk)
                if size > MAX_BYTES:
                    raise InvalidImage("input byte limit exceeded")
                digest.update(chunk)
                out.write(chunk)
        return digest.hexdigest()

    @staticmethod
    def inspect(staged: Path, preview: Path):
        try:
            with Image.open(staged) as header:
                fmt = header.format
                width, height = header.size
                if fmt not in FORMATS or min(width, height) < MIN_SIDE or width * height > MAX_PIXELS:
                    raise InvalidImage("unsupported format or image dimensions")
                if getattr(header, "n_frames", 1) != 1:
                    raise InvalidImage("multi-frame inputs must be separated before import")
                header.verify()
            with Image.open(staged) as image:
                image.load()
                display = ImageOps.exif_transpose(image)
                width, height = display.size
                display.thumbnail((1280, 1280), Image.Resampling.LANCZOS)
                small = display.convert("RGBA" if "A" in display.getbands() else "RGB")
        except (ValueError, OSError, SyntaxError, Image.DecompressionBombError) as err:
            raise InvalidImage("incomplete or unsupported image") from err
        small.save(preview, format="WEBP", quality=87, method=4)
        return width, height, FORMATS[fmt]

    def publish(self, source: Path, key: str, mime: str) -> str:
        if self.objects:
            return self.objects.publish(source, key, mime)
        target = self.data_root / key
        target.parent.mkdir(parents=True, exist_ok=True)
        os.replace(source, target)
        return target.as_uri()

    def ingest_one(self, item: IngestItem) -> tuple[str, bool]:
        original = self.source_path(item.source_uri)
        with tempfile.TemporaryDirectory(prefix=".tmp.ingest.", dir=self.data_root) as temporary:
            staged, preview = Path(temporary) / "input", Path(temporary) / "preview"
            digest = self.stage(original, staged)
            asset_id = "sha256:" + digest
            # Reserve the writer lock before the existence check. No acknowledged record can
            # point at unpublished objects, and simultaneous retries preserve first lineage.
            with closing(self.connect()) as db, db:
                db.execute("BEGIN IMMEDIATE")
                if db.execute("SELECT 1 FROM imports WHERE asset_id = ?", (asset_id,)).fetchone():
                    return asset_id, False
                width, height, (ext, mime) = self.inspect(staged, preview)
                stem = f"{digest[:2]}/{digest[2:4]}/{digest}"
                raw_key, preview_key = f"raw/{stem}.{ext}", f"previews/{stem}.webp"
                uri = self.publish(staged, raw_key, mime)
                self.publish(preview, preview_key, "image/webp")
                record = CanonicalAssetRecordV2.model_validate({
                    "schema_version": "agm.asset.v2.0", "asset_id": asset_id,
                    "lineage": {"source_type": item.source_type, "shoot_id": item.shoot_id,
                                "photographer_id": item.photographer_id, "created_at_utc": datetime.now(timezone.utc)},
                    "media_meta": {"uri_original": uri, "width": width, "height": height,
                                   "megapixels": width * height / 1_000_000}})
                db.execute("INSERT INTO imports VALUES (?, ?, ?, ?)",
                           (asset_id, raw_key, preview_key, record.model_dump_json()))
                return asset_id, True

    def ingest(self, payload: IngestRequest) -> IngestResponse:
        result = IngestResponse(batch_id=f"batch_{uuid4().hex}", accepted=[], duplicates=[], rejected=[])
        for item in payload.items:
            try:
                asset_id, new = self.ingest_one(item)
            except InvalidImage:
                result.rejected.append(Rejected(uri=item.source_uri, error_code="ERR_INVALID_IMAGE"))
                continue
            if new:
                result.accepted.append(Accepted(asset_id=asset_id, status="INGESTED"))
            else:
                result.duplicates.append(asset_id)
        return result

    def get(self, asset_id: str, include_signed_urls: bool) -> AssetResponse:
        with closing(self.connect()) as db:
            row = db.execute("SELECT record_json, raw_key, preview_key FROM imports WHERE asset_id=?",
                             (asset_id,)).fetchone()
        if row is None:
            raise ServiceError(404, "ERR_NOT_FOUND", "asset has not been ingested")
        urls = MediaURLs()
        if include_signed_urls:
            if not self.objects:
                raise ServiceError(503, "ERR_SERVICE_UNAVAILABLE",
                                   "Signed media requires MinIO. Use include_signed_urls=false for local records.",
                                   service="signed_media")
            urls = MediaURLs(preview_webp=self.objects.signed(row[2]), original=self.objects.signed(row[1]))
        return AssetResponse(record=CanonicalAssetRecordV2.model_validate_json(row[0]), media_urls=urls)
