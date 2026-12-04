"""Resumable certificate backfill for legacy (v1) snapshots.

A v1 snapshot stores per-block payloads but no per-block error certificates: it
only records a single global absolute threshold.  This module computes a
certificate for every verified block and publishes a v2 snapshot, leaving the
block payloads byte-for-byte untouched so the decoded values are unchanged.

v1 material does not retain the pre-quantization source activations, so a
backfilled certificate can only attest what is recoverable from the snapshot:
the reconstruction compared with itself, plus the observable interval and
finite-value count.  The stored block is never re-encoded, which is what
guarantees that decoding the produced v2 yields exactly the values the v1
loader produced.

Progress is persisted block by block in a sidecar journal.  A retry validates
the journal against the unchanged source bytes and continues from the verified
entries, so blocks are neither computed twice nor skipped.  The source is only
ever opened for reading; the destination is verified through the ordinary
``SnapshotCodec.load`` entry point and published atomically.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any, Callable

from ..budget import BudgetDecision, BudgetPolicy, ErrorCertificate
from ..budget.policy import BudgetResult
from ..codec import BlockCodec, CodecConfig, EncodedBlock, EncodedTensor
from ..errors import SnapshotError
from .snapshot import SnapshotCodec

MIGRATED = "migrated"
CORRUPTED = "corrupted"
UNPROCESSED = "unprocessed"

_JOURNAL_FORMAT = "cadencepool-backfill-journal"
_JOURNAL_VERSION = 1
_V1_REASONS = ("v1-import",)
_V1_POLICY_VERSION = "budget-v1-import"


@dataclass(frozen=True, slots=True)
class BlockStatus:
    """Final classification of one source block."""

    activation_index: int
    activation_id: str
    block_index: int
    content_id: str
    mode: str
    status: str
    reason: str | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "activation_index": self.activation_index,
            "activation_id": self.activation_id,
            "block_index": self.block_index,
            "content_id": self.content_id,
            "mode": self.mode,
            "status": self.status,
            "reason": self.reason,
        }


@dataclass(frozen=True, slots=True)
class BackfillResult:
    source: str
    destination: str
    journal: str
    published: bool
    already_completed: bool
    certificates_computed: int
    blocks: tuple[BlockStatus, ...]

    def counts(self) -> dict[str, int]:
        result = {MIGRATED: 0, CORRUPTED: 0, UNPROCESSED: 0}
        for block in self.blocks:
            result[block.status] += 1
        result["total"] = len(self.blocks)
        return result

    def to_dict(self) -> dict[str, object]:
        return {
            "source": self.source,
            "destination": self.destination,
            "journal": self.journal,
            "published": self.published,
            "already_completed": self.already_completed,
            "certificates_computed": self.certificates_computed,
            "counts": self.counts(),
            "blocks": [block.to_dict() for block in self.blocks],
        }


@dataclass(slots=True)
class _BlockScan:
    index: int
    content_id: str
    checksum: str
    mode: str
    block: EncodedBlock | None
    error: str | None


@dataclass(slots=True)
class _ActivationScan:
    index: int
    activation_id: str
    microbatch: str
    tensor: EncodedTensor | None
    blocks: list[_BlockScan]
    decode_error: str | None
    decoded_values: list[float] | None

    @property
    def publishable(self) -> bool:
        return self.decode_error is None and self.tensor is not None


class SnapshotBackfiller:
    """Compute per-block certificates for a v1 snapshot and emit v2."""

    def __init__(
        self,
        source: str | Path,
        destination: str | Path,
        *,
        journal_path: str | Path | None = None,
        report_path: str | Path | None = None,
        codec_config: CodecConfig | None = None,
        policy: BudgetPolicy | None = None,
        fault_hook: Callable[[str], None] | None = None,
    ) -> None:
        self.source = Path(source)
        self.destination = Path(destination)
        self.journal_path = (
            Path(journal_path)
            if journal_path is not None
            else self.destination.with_name(self.destination.name + ".journal")
        )
        self.report_path = Path(report_path) if report_path is not None else None
        self.codec_config = codec_config or CodecConfig()
        self._codec = BlockCodec(self.codec_config)
        self.policy = policy
        self.fault_hook = fault_hook
        self.certificates_computed = 0

    # -- public entry point -------------------------------------------------

    def run(self) -> BackfillResult:
        source_path = self.source.resolve()
        destination = self.destination.resolve()
        journal_path = self.journal_path.resolve()
        if source_path == destination:
            raise SnapshotError("destination must not be the source snapshot")
        if journal_path in (source_path, destination):
            raise SnapshotError("journal path must differ from source and destination")

        source_bytes = source_path.read_bytes()
        source_digest = sha256(source_bytes).hexdigest()
        document = self._read_v1(source_bytes)

        policy = self.policy or self._v1_policy(document)
        journal = self._load_journal(journal_path, source_digest)

        scans = [self._scan_activation(index, item) for index, item in enumerate(document["activations"])]

        certificates: dict[tuple[int, int], ErrorCertificate] = {}
        for scan in scans:
            if not scan.publishable:
                continue
            for block_scan in scan.blocks:
                assert block_scan.block is not None
                key = (scan.index, block_scan.index)
                stored = journal["entries"].get(self._journal_key(*key))
                if stored is not None and self._entry_matches(stored, block_scan):
                    try:
                        certificates[key] = ErrorCertificate.from_dict(stored["certificate"])
                    except (KeyError, TypeError, ValueError):
                        pass
                    else:
                        continue
                certificate = self._compute_certificate(block_scan.block)
                certificates[key] = certificate
                self.certificates_computed += 1
                journal["entries"][self._journal_key(*key)] = {
                    "content_id": block_scan.content_id,
                    "checksum": block_scan.checksum,
                    "certificate": certificate.to_dict(),
                }
                self._write_journal(journal_path, journal)
                self._fault("after-block-migrated")

        # The source is declared immutable: refuse to publish if it changed.
        if sha256(source_path.read_bytes()).hexdigest() != source_digest:
            raise SnapshotError("source snapshot changed during backfill")

        statuses = self._classify(scans)
        publishable = sum(1 for scan in scans if scan.publishable)
        # Refuse to publish an empty v2 for a source whose activations all failed:
        # that would look like a successful migration while dropping everything.
        should_publish = publishable > 0 or not scans
        v2_digest: str | None = None
        published = False
        if should_publish:
            v2_text = json.dumps(
                self._build_v2(document, scans, certificates, policy, statuses),
                indent=2, sort_keys=True, allow_nan=True,
            ) + "\n"
            v2_digest = sha256(v2_text.encode("utf-8")).hexdigest()

            already_completed = (
                destination.is_file()
                and sha256(destination.read_bytes()).hexdigest() == v2_digest
            )
            if not already_completed:
                self._publish(v2_text, destination, scans)
                published = True

            if journal.get("destination_digest") != v2_digest:
                journal["destination_digest"] = v2_digest
                self._write_journal(journal_path, journal)
        else:
            already_completed = False

        result = BackfillResult(
            source=str(source_path),
            destination=str(destination),
            journal=str(journal_path),
            published=published,
            already_completed=already_completed,
            certificates_computed=self.certificates_computed,
            blocks=tuple(statuses),
        )
        if self.report_path is not None:
            self._atomic_write(
                self.report_path.resolve(),
                json.dumps(result.to_dict(), indent=2, sort_keys=True, allow_nan=True) + "\n",
            )
        return result

    # -- input and policy ---------------------------------------------------

    @staticmethod
    def _read_v1(document_bytes: bytes) -> dict[str, Any]:
        try:
            document = json.loads(document_bytes.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            raise SnapshotError(f"cannot read source snapshot: {exc}") from exc
        if not isinstance(document, dict):
            raise SnapshotError("source snapshot must be a JSON object")
        if document.get("format") != "cadencepool-snapshot":
            raise SnapshotError("not a CadencePool snapshot")
        try:
            version = int(document.get("version", 0))
        except (TypeError, ValueError) as exc:
            raise SnapshotError("source snapshot has an invalid version") from exc
        if version != 1:
            raise SnapshotError(f"backfill requires a v1 snapshot, got version {version}")
        if not isinstance(document.get("activations"), list):
            raise SnapshotError("source snapshot has no activation list")
        return document

    @staticmethod
    def _v1_policy(document: dict[str, Any]) -> BudgetPolicy:
        absolute = max(
            (float(item.get("absolute_budget", 0.08)) for item in document["activations"]),
            default=0.08,
        )
        return BudgetPolicy(max_absolute=absolute, version=_V1_POLICY_VERSION)

    # -- scanning -----------------------------------------------------------

    def _scan_activation(self, index: int, item: Any) -> _ActivationScan:
        if not isinstance(item, dict):
            raise SnapshotError(f"activation {index} is not an object")
        activation_id = str(item.get("id", f"legacy-{index}"))
        microbatch = str(item.get("batch", "legacy"))
        tensor_raw = item.get("tensor")
        if not isinstance(tensor_raw, dict):
            raise SnapshotError(f"activation {activation_id} has no tensor payload")

        raw_blocks = tensor_raw.get("blocks", [])
        if not isinstance(raw_blocks, list):
            raise SnapshotError(f"activation {activation_id} has a malformed block list")
        blocks = [self._scan_block(block_index, raw) for block_index, raw in enumerate(raw_blocks)]

        tensor: EncodedTensor | None = None
        decode_error: str | None = None
        decoded_values: list[float] | None = None
        if any(block.error is not None for block in blocks):
            decode_error = "tensor contains a block that fails integrity verification"
        else:
            try:
                tensor = EncodedTensor.from_dict(tensor_raw)
                decoded_values = self._codec.decode_tensor(tensor).values
            except Exception as exc:  # ordering, layout or count problems
                decode_error = str(exc)
        return _ActivationScan(index, activation_id, microbatch, tensor, blocks, decode_error, decoded_values)

    @staticmethod
    def _scan_block(block_index: int, raw_block: Any) -> _BlockScan:
        if not isinstance(raw_block, dict):
            return _BlockScan(block_index, "", "", "", None, "block entry is not an object")
        content_id = str(raw_block.get("content_id", ""))
        checksum = str(raw_block.get("checksum", ""))
        mode = str(raw_block.get("mode", ""))
        try:
            block = EncodedBlock.from_dict(raw_block)
        except Exception as exc:
            return _BlockScan(block_index, content_id, checksum, mode, None, str(exc))
        return _BlockScan(block_index, block.content_id, block.checksum, block.mode, block, None)

    # -- certificate computation -------------------------------------------

    def _compute_certificate(self, block: EncodedBlock) -> ErrorCertificate:
        decoded = self._codec.decode_block(block)
        # v1 retained no source activations, so the certificate attests the
        # reconstruction itself.  The payload is never re-encoded.
        return ErrorCertificate.compare(decoded, decoded)

    # -- classification -----------------------------------------------------

    @staticmethod
    def _classify(scans: list[_ActivationScan]) -> list[BlockStatus]:
        statuses: list[BlockStatus] = []
        for scan in scans:
            for block in scan.blocks:
                if block.error is not None:
                    status, reason = CORRUPTED, block.error
                elif scan.decode_error is not None:
                    status, reason = UNPROCESSED, scan.decode_error
                else:
                    status, reason = MIGRATED, None
                statuses.append(
                    BlockStatus(
                        scan.index, scan.activation_id, block.index,
                        block.content_id, block.mode, status, reason,
                    )
                )
        return statuses

    # -- v2 document --------------------------------------------------------

    def _build_v2(
        self,
        document: dict[str, Any],
        scans: list[_ActivationScan],
        certificates: dict[tuple[int, int], ErrorCertificate],
        policy: BudgetPolicy,
        statuses: list[BlockStatus],
    ) -> dict[str, Any]:
        counts = {MIGRATED: 0, CORRUPTED: 0, UNPROCESSED: 0}
        for status in statuses:
            counts[status.status] += 1
        activations = []
        for scan in scans:
            if not scan.publishable:
                continue
            assert scan.tensor is not None
            assert scan.decoded_values is not None
            decisions = []
            for block in scan.blocks:
                assert block.block is not None
                decision = (
                    BudgetDecision.QUANTIZED
                    if block.block.mode == "quantized"
                    else BudgetDecision.LOSSLESS_FALLBACK
                )
                decisions.append(
                    BudgetResult(
                        block.block,
                        certificates[(scan.index, block.index)],
                        decision,
                        _V1_REASONS if decision is BudgetDecision.LOSSLESS_FALLBACK else (),
                        policy.version,
                    ).to_dict()
                )
            activations.append(
                {
                    "activation_id": scan.activation_id,
                    "encoded": scan.tensor.to_dict(),
                    "microbatch": scan.microbatch,
                    "policy_version": policy.version,
                    "storage_generation": 0,
                    "decisions": decisions,
                }
            )
        return {
            "format": "cadencepool-snapshot",
            "version": SnapshotCodec.CURRENT_VERSION,
            "policy": policy.to_dict(),
            "codec": {
                "block_size": self.codec_config.block_size,
                "codebook_size": self.codec_config.codebook_size,
                "outlier_sigma": self.codec_config.outlier_sigma,
                "refinement_rounds": self.codec_config.refinement_rounds,
            },
            "activations": activations,
            "backfill": {
                "source_version": 1,
                "source_activations": len(document["activations"]),
                "migrated_activations": len(activations),
                "block_counts": counts,
            },
        }

    # -- publication --------------------------------------------------------

    def _publish(self, v2_text: str, destination: Path, scans: list[_ActivationScan]) -> None:
        destination.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary = tempfile.mkstemp(
            dir=destination.parent, prefix=destination.name + ".", suffix=".partial"
        )
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                handle.write(v2_text)
                handle.flush()
                os.fsync(handle.fileno())
            self._verify_published(Path(temporary), scans)
            self._fault("before-publish")
            os.replace(temporary, destination)
            temporary = ""
            self._fsync_directory(destination.parent)
        finally:
            if temporary:
                Path(temporary).unlink(missing_ok=True)

    def _verify_published(self, path: Path, scans: list[_ActivationScan]) -> None:
        """Read the candidate back through the ordinary loader before publishing."""
        try:
            pool = SnapshotCodec.load(path)
        except Exception as exc:
            raise SnapshotError(f"candidate v2 snapshot is not loadable: {exc}") from exc
        expected = 0
        for scan in scans:
            if not scan.publishable:
                continue
            expected += 1
            assert scan.decoded_values is not None
            try:
                with pool.lease(scan.activation_id) as decoded:
                    actual = decoded.values
            except Exception as exc:
                raise SnapshotError(f"candidate v2 cannot decode {scan.activation_id}: {exc}") from exc
            if not _values_equal(actual, scan.decoded_values):
                raise SnapshotError(f"candidate v2 decoded values changed for {scan.activation_id}")
        if expected != len(pool.active_activation_ids()):
            raise SnapshotError("candidate v2 activation count differs from migrated set")
        self._fault("after-verify")

    # -- journal ------------------------------------------------------------

    @staticmethod
    def _journal_key(activation_index: int, block_index: int) -> str:
        return f"{activation_index}:{block_index}"

    def _load_journal(self, path: Path, source_digest: str) -> dict[str, Any]:
        empty = {
            "format": _JOURNAL_FORMAT,
            "version": _JOURNAL_VERSION,
            "source_digest": source_digest,
            "entries": {},
            "destination_digest": None,
        }
        if not path.is_file():
            self._write_journal(path, empty)
            return empty
        try:
            candidate = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise SnapshotError(f"cannot read backfill journal: {exc}") from exc
        if (
            not isinstance(candidate, dict)
            or candidate.get("format") != _JOURNAL_FORMAT
            or int(candidate.get("version", -1)) != _JOURNAL_VERSION
            or candidate.get("source_digest") != source_digest
            or not isinstance(candidate.get("entries"), dict)
        ):
            # An unrelated or stale journal belongs to a different source; start clean.
            self._write_journal(path, empty)
            return empty
        candidate.setdefault("destination_digest", None)
        return candidate

    @staticmethod
    def _entry_matches(entry: Any, block: _BlockScan) -> bool:
        return (
            isinstance(entry, dict)
            and entry.get("content_id") == block.content_id
            and entry.get("checksum") == block.checksum
            and isinstance(entry.get("certificate"), dict)
        )

    def _write_journal(self, path: Path, journal: dict[str, Any]) -> None:
        self._atomic_write(
            path, json.dumps(journal, indent=2, sort_keys=True, allow_nan=True) + "\n"
        )

    # -- helpers ------------------------------------------------------------

    def _fault(self, point: str) -> None:
        if self.fault_hook is not None:
            self.fault_hook(point)

    @staticmethod
    def _atomic_write(path: Path, text: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary = tempfile.mkstemp(
            dir=path.parent, prefix=path.name + ".", suffix=".partial"
        )
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                handle.write(text)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, path)
            temporary = ""
            SnapshotBackfiller._fsync_directory(path.parent)
        finally:
            if temporary:
                Path(temporary).unlink(missing_ok=True)

    @staticmethod
    def _fsync_directory(path: Path) -> None:
        try:
            descriptor = os.open(path, os.O_RDONLY)
        except OSError:
            return
        try:
            os.fsync(descriptor)
        except OSError:
            pass
        finally:
            os.close(descriptor)


def _values_equal(left: list[float], right: list[float]) -> bool:
    if len(left) != len(right):
        return False
    for a, b in zip(left, right):
        if math.isnan(a) and math.isnan(b):
            continue
        if a != b:
            return False
    return True
