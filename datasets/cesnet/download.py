"""
Download utility for the CESNET-TimeSeries24 (CTTS24) dataset hosted on Zenodo.

The script resolves a DOI or explicit record ID, enumerates all files exposed by
the Zenodo REST API, streams them to the local ``data/cesnet/raw`` directory, and, when
checksums are provided, verifies file integrity. A manifest is written to assist
with reproducibility and provenance tracking.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import logging
import tarfile
import sys
import time
import zipfile
from pathlib import Path
from typing import Iterable, Optional
from urllib import error, parse, request


LOGGER = logging.getLogger("cesnet.download")


ZENODO_API = "https://zenodo.org/api"


@dataclasses.dataclass
class DownloadConfig:
    """Runtime configuration for the downloader."""

    doi: Optional[str] = None
    record_id: Optional[str] = None
    access_token: Optional[str] = None
    raw_root: Path = Path("data/cesnet/raw/ctts24")
    target_version: Optional[str] = None
    chunk_size: int = 1048576  # 1 MiB
    max_retries: int = 3
    timeout: int = 60
    api_retries: int = 5
    api_backoff: int = 5
    skip_existing: bool = True
    verify_checksums: bool = True
    manifest_name: str = "download_manifest.json"
    auto_extract: bool = True


def configure_logging(level: str = "INFO") -> None:
    """Configure root logging."""
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


def build_api_url(path: str, params: Optional[dict[str, str]] = None) -> str:
    """Compose a Zenodo REST API URL."""
    url = f"{ZENODO_API.rstrip('/')}/{path.lstrip('/')}"
    if not params:
        return url
    return f"{url}?{parse.urlencode(params)}"


def fetch_json(url: str, timeout: int, access_token: Optional[str], retries: int = 3, backoff: int = 5) -> dict:
    """Fetch JSON content from the given URL with retry/backoff."""
    headers = {"User-Agent": "cesnet-downloader/0.1"}
    if access_token:
        url = f"{url}&access_token={parse.quote(access_token)}" if "?" in url else f"{url}?access_token={parse.quote(access_token)}"
    req = request.Request(url, headers=headers)
    for attempt in range(1, retries + 1):
        try:
            with request.urlopen(req, timeout=timeout) as resp:
                data = resp.read()
                return json.loads(data.decode("utf-8"))
        except error.HTTPError as exc:
            if exc.code >= 500 and attempt < retries:
                LOGGER.warning("Zenodo API returned %s on attempt %d; retrying in %ds", exc.code, attempt, backoff * attempt)
                time.sleep(backoff * attempt)
                continue
            raise RuntimeError(f"Zenodo API request failed ({exc.code}): {exc.reason}") from exc
        except error.URLError as exc:
            if attempt < retries:
                LOGGER.warning("Zenodo API unreachable (%s) on attempt %d; retrying in %ds", exc.reason, attempt, backoff * attempt)
                time.sleep(backoff * attempt)
                continue
            raise RuntimeError(f"Unable to reach Zenodo API: {exc.reason}") from exc
    raise RuntimeError("Exceeded maximum retries for Zenodo API request.")


def resolve_record(config: DownloadConfig) -> dict:
    """Resolve a Zenodo record from either DOI or record_id."""
    if not config.doi and not config.record_id:
        raise ValueError("Either doi or record_id must be provided.")

    if config.record_id:
        url = build_api_url(f"records/{config.record_id}")
        record = fetch_json(url, config.timeout, config.access_token, retries=config.api_retries, backoff=config.api_backoff)
    else:
        query = build_api_url("records", {"q": f'doi:"{config.doi}"', "all_versions": "1"})
        response = fetch_json(query, config.timeout, config.access_token, retries=config.api_retries, backoff=config.api_backoff)
        hits = response.get("hits", {}).get("hits", [])
        if not hits:
            raise RuntimeError(f"No Zenodo record found for DOI {config.doi!r}.")
        if config.target_version:
            for hit in hits:
                if hit.get("metadata", {}).get("version") == config.target_version:
                    record = hit
                    break
            else:
                raise RuntimeError(f"No record version {config.target_version!r} found for DOI {config.doi}.")
        else:
            record = hits[0]

    if "files" not in record:
        # Deposits newer than 2020 store files under 'files'
        # while older versions store under 'links'. Handle gracefully.
        files_link = record.get("links", {}).get("files")
        if files_link:
            files_response = fetch_json(files_link, config.timeout, config.access_token, retries=config.api_retries, backoff=config.api_backoff)
            record["files"] = files_response.get("entries", [])
        else:
            raise RuntimeError("Resolved record does not expose files collection.")
    return record


def iterate_files(record: dict, filter_suffixes: Optional[Iterable[str]] = None) -> Iterable[dict]:
    """Yield file descriptors from the record, optionally filtering by suffix."""
    for file_info in record.get("files", []):
        if not filter_suffixes:
            yield file_info
            continue
        if any(file_info.get("key", "").endswith(suffix) for suffix in filter_suffixes):
            yield file_info


def stream_download(url: str, destination: Path, chunk_size: int, timeout: int) -> None:
    """Download a file from ``url`` to ``destination`` using streamed IO."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    req = request.Request(url, headers={"User-Agent": "cesnet-downloader/0.1"})
    with request.urlopen(req, timeout=timeout) as resp, destination.open("wb") as fh:
        while True:
            chunk = resp.read(chunk_size)
            if not chunk:
                break
            fh.write(chunk)


def compute_digest(path: Path, algorithm: str = "sha256") -> str:
    """Compute a hexadecimal digest for ``path`` using the requested algorithm."""
    try:
        digest = hashlib.new(algorithm)
    except ValueError as exc:
        raise ValueError(f"Unsupported digest algorithm: {algorithm}") from exc
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_checksum(path: Path, expected: str) -> bool:
    """Return True if file checksum matches expected SHA256 hex digest."""
    actual = compute_digest(path, "sha256")
    if actual.lower() != expected.lower():
        LOGGER.error("Checksum mismatch for %s (expected %s, got %s)", path, expected, actual)
        return False
    LOGGER.info("Checksum OK for %s", path)
    return True


def _is_within_directory(directory: Path, target: Path) -> bool:
    """Ensure target is within directory to avoid path traversal."""
    try:
        directory = directory.resolve()
        target = target.resolve()
    except FileNotFoundError:
        return False
    return str(target).startswith(str(directory))


def maybe_extract(archive_path: Path, target_root: Path) -> bool:
    """Extract supported archive types into target_root; return True if extracted."""
    if not archive_path.exists():
        return False
    suffixes = "".join(archive_path.suffixes[-2:])
    try:
        if archive_path.suffix == ".zip":
            with zipfile.ZipFile(archive_path) as zf:
                for member in zf.namelist():
                    dest = target_root / member
                    if not _is_within_directory(target_root, dest.parent):
                        raise RuntimeError(f"Unsafe archive member: {member}")
                zf.extractall(target_root)
            LOGGER.info("Extracted %s", archive_path.name)
            return True
        if suffixes in {".tar.gz", ".tgz"} or archive_path.suffix == ".tar":
            with tarfile.open(archive_path, "r:*") as tf:
                for member in tf.getmembers():
                    dest = target_root / member.name
                    if not _is_within_directory(target_root, dest.parent):
                        raise RuntimeError(f"Unsafe archive member: {member.name}")
                tf.extractall(target_root)
            LOGGER.info("Extracted %s", archive_path.name)
            return True
    except (tarfile.TarError, zipfile.BadZipFile, RuntimeError, EOFError, OSError) as exc:
        LOGGER.error("Failed to extract %s: %s", archive_path, exc)
        try:
            archive_path.unlink()
            LOGGER.warning("Removed corrupted archive %s; it will be re-downloaded.", archive_path)
        except OSError as removal_error:
            LOGGER.warning("Unable to remove corrupted archive %s: %s", archive_path, removal_error)
    return False


def download_file(file_info: dict, target_root: Path, config: DownloadConfig) -> dict:
    """Download a single file, retrying on transient failures."""
    rel_path = Path(file_info.get("key", file_info.get("filename", "")))
    if not rel_path:
        raise RuntimeError("File information missing 'key' or 'filename'.")
    destination = target_root / rel_path
    url = file_info.get("links", {}).get("self") or file_info.get("download_url")
    if not url:
        raise RuntimeError(f"File {rel_path} lacks download link.")

    redownload_attempted = False

    while True:
        if config.skip_existing and destination.exists() and not redownload_attempted:
            LOGGER.info("Skipping existing file %s", destination)
            status = "skipped"
        else:
            for attempt in range(1, config.max_retries + 1):
                try:
                    LOGGER.info("Downloading %s (attempt %d)", rel_path, attempt)
                    stream_download(url, destination, config.chunk_size, config.timeout)
                    status = "downloaded"
                    break
                except Exception as exc:  # pylint: disable=broad-except
                    LOGGER.warning("Attempt %d failed for %s: %s", attempt, rel_path, exc)
                    time.sleep(min(5 * attempt, 30))
            else:
                raise RuntimeError(f"Failed to download {rel_path} after {config.max_retries} attempts.")

        checksum = file_info.get("checksum", "")
        checksum_valid = None
        if checksum and config.verify_checksums and status != "skipped":
            if checksum.startswith("md5:"):
                checksum = checksum.partition(":")[2]
                checksum_valid = compute_digest(destination, "md5") == checksum.lower()
            elif checksum.startswith("sha256:"):
                checksum_valid = verify_checksum(destination, checksum.partition(":")[2])
            else:
                checksum_valid = compute_digest(destination, "sha256") == checksum.lower()

        extracted = False
        if config.auto_extract and destination.exists():
            extracted = maybe_extract(destination, target_root)
            if config.auto_extract and not destination.exists() and not redownload_attempted:
                LOGGER.info("Re-downloading %s after extraction failure.", rel_path)
                redownload_attempted = True
                continue
        break

    return {
        "path": str(destination),
        "bytes": file_info.get("size"),
        "checksum": checksum or None,
        "checksum_valid": checksum_valid,
        "status": status,
        "extracted": extracted,
    }


def write_manifest(manifest_path: Path, record: dict, file_entries: list[dict]) -> None:
    """Persist download metadata to JSON for reproducibility."""
    manifest = {
        "record": {
            "id": record.get("id"),
            "doi": record.get("doi") or record.get("metadata", {}).get("doi"),
            "title": record.get("metadata", {}).get("title"),
            "version": record.get("metadata", {}).get("version"),
            "source": record.get("links", {}).get("self"),
        },
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "files": file_entries,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    LOGGER.info("Wrote manifest to %s", manifest_path)


def parse_args(argv: Optional[Iterable[str]] = None) -> argparse.Namespace:
    """CLI argument parser."""
    parser = argparse.ArgumentParser(description="Download CESNET-TimeSeries24 dataset from Zenodo.")
    parser.add_argument("--doi", type=str, help="Zenodo DOI (e.g., 10.5281/zenodo.xxxxx).")
    parser.add_argument("--record-id", type=str, help="Zenodo record ID (overrides DOI lookup).")
    parser.add_argument("--access-token", type=str, default=None, help="Zenodo access token if required.")
    parser.add_argument("--raw-root", type=Path, default=Path("data/cesnet/raw/ctts24"), help="Directory to store raw files.")
    parser.add_argument("--target-version", type=str, default=None, help="Specific record version tag to download.")
    parser.add_argument("--chunk-size", type=int, default=1048576, help="Download chunk size in bytes.")
    parser.add_argument("--max-retries", type=int, default=3, help="Number of retries per file.")
    parser.add_argument("--timeout", type=int, default=60, help="HTTP timeout in seconds.")
    parser.add_argument("--no-skip-existing", action="store_true", help="Redownload files even if present.")
    parser.add_argument("--no-verify", action="store_true", help="Skip checksum verification.")
    parser.add_argument("--manifest-name", type=str, default="download_manifest.json", help="Manifest file name.")
    parser.add_argument("--api-retries", type=int, default=5, help="Number of retries for Zenodo API calls.")
    parser.add_argument("--api-backoff", type=int, default=5, help="Backoff base seconds for API retries.")
    parser.add_argument("--no-extract", action="store_true", help="Do not extract downloaded archives.")
    parser.add_argument("--log-level", type=str, default="INFO", help="Logging level.")
    return parser.parse_args(argv)


def main(argv: Optional[Iterable[str]] = None) -> int:
    """Entrypoint."""
    args = parse_args(argv)
    configure_logging(args.log_level)

    config = DownloadConfig(
        doi=args.doi,
        record_id=args.record_id,
        access_token=args.access_token,
        raw_root=args.raw_root,
        target_version=args.target_version,
        chunk_size=args.chunk_size,
        max_retries=args.max_retries,
        timeout=args.timeout,
        api_retries=args.api_retries,
        api_backoff=args.api_backoff,
        skip_existing=not args.no_skip_existing,
        verify_checksums=not args.no_verify,
        manifest_name=args.manifest_name,
        auto_extract=not args.no_extract,
    )

    config.raw_root.mkdir(parents=True, exist_ok=True)
    LOGGER.info("Resolving Zenodo record (doi=%s, record_id=%s)", config.doi, config.record_id)
    record = resolve_record(config)
    file_entries: list[dict] = []
    files = list(iterate_files(record))
    LOGGER.info("Found %d files in record.", len(files))

    for file_info in files:
        entry = download_file(file_info, config.raw_root, config)
        file_entries.append(entry)

    manifest_path = config.raw_root / config.manifest_name
    write_manifest(manifest_path, record, file_entries)
    LOGGER.info("Download complete.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
