"""Local event and array storage for Goggles."""

import json
import logging
import threading
from collections.abc import Mapping
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, ClassVar, TypeAlias, cast
from uuid import uuid4
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from ruamel.yaml import YAML
from typing_extensions import Self

from goggles.media import (
    save_numpy_gif,
    save_numpy_image,
    save_numpy_mp4,
    save_numpy_trajectories_visualization,
    save_numpy_vector_field_visualization,
    yaml_dump,
)
from goggles.types import Event, Kind

from ._step_guard import StepGuard

JSONScalar: TypeAlias = str | int | float | bool | None
JSONValue: TypeAlias = JSONScalar | list["JSONValue"] | dict[str, "JSONValue"]


class LocalStorageHandler:
    """Write events to a structured directory locally.

    This handler creates a directory structure:
    - {base_path}/log.jsonl: Main JSONL log file with all events
    - {base_path}/images/: Directory for image files
    - {base_path}/videos/: Directory for video files
    - {base_path}/artifacts/: Directory for other artifact files

    For media events (image, video, artifact), the binary data is saved to
    the appropriate subdirectory and the relative path is logged in the
    JSONL file instead of the raw data.

    Out-of-order steps (``event.step`` strictly less than the highest step
    previously seen on the same scope) are dropped with a warning, so the
    JSONL stream is non-decreasing within a scope and downstream replay
    tools can rely on monotonic step. Events with ``step is None`` are
    always written.

    Thread-safe and line-buffered, ensuring atomic writes per event.

    Attributes:
        name (str): Stable handler identifier.
        capabilities (set[str]): Supported event kinds.

    """

    name: str = "jsonl"
    capabilities: ClassVar[frozenset[Kind]] = frozenset(
        {
            "log",
            "metric",
            "image",
            "video",
            "artifact",
            "vector_field",
            "trajectories",
            "histogram",
        }
    )

    def __init__(self, path: Path, name: str = "jsonl") -> None:
        """Initialize the handler with a base directory.

        Args:
            path: Base directory for logs and media files.
                Will be created if it doesn't exist.
            name: Handler identifier (for logging diagnostics).

        """
        self.name = name
        self._base_path = Path(path)
        self._log_file = self._base_path / "log.jsonl"
        self._step_guard = StepGuard()

    def open(self) -> None:
        """Create directory structure and open the JSONL file for appending."""
        self._lock = threading.Lock()

        # Create directory structure
        self._images_dir = self._base_path / "images"
        self._videos_dir = self._base_path / "videos"
        self._artifacts_dir = self._base_path / "artifacts"
        self._vector_fields_dir = self._base_path / "vector_fields"
        self._trajectories_dir = self._base_path / "trajectories"
        self._histograms_dir = self._base_path / "histograms"
        self._base_path.mkdir(parents=True, exist_ok=True)
        self._images_dir.mkdir(exist_ok=True)
        self._videos_dir.mkdir(exist_ok=True)
        self._artifacts_dir.mkdir(exist_ok=True)
        self._vector_fields_dir.mkdir(exist_ok=True)
        self._trajectories_dir.mkdir(exist_ok=True)
        self._histograms_dir.mkdir(exist_ok=True)

        # Open log file
        self._fp = open(self._log_file, "a", encoding="utf-8", buffering=1)

        # Open logger for diagnostics
        self._logger = logging.getLogger(self.name)
        # Ensure that Goggles logs are not propagated to the root logger
        # to avoid duplicates
        self._logger.propagate = False

    def close(self) -> None:
        """Flush and close the JSONL file."""
        if self._fp and not self._fp.closed:
            with self._lock:
                self._fp.flush()
                self._fp.close()

    def can_handle(self, kind: Kind) -> bool:
        """Return True if this handler supports the given event kind.

        Args:
            kind: Kind of event ("log", "metric", "image", "artifact").

        Returns:
            True if the kind is supported, False otherwise.

        """
        return kind in self.capabilities

    def handle(self, event: Event) -> None:
        """Write a single event to the JSONL file.

        Args:
            event: The event to serialize.

        """
        if self._step_guard.check(event.scope, event.step):
            self._logger.warning(
                "Dropping out-of-order event (scope=%s, step=%s) — "
                "step regressed below previously seen max",
                event.scope,
                event.step,
            )
            return

        event_dict = event.to_dict()

        # Handle media events by saving files and updating payload
        kind = event_dict["kind"]
        if kind == "image":
            event_dict = self._save_image_to_file(event_dict)
        elif kind == "video":
            event_dict = self._save_video_to_file(event_dict)
        elif kind == "artifact":
            event_dict = self._save_artifact_to_file(event_dict)
        elif kind == "vector_field":
            event_dict = self._save_vector_field_to_file(event_dict)
        elif kind == "trajectories":
            event_dict = self._save_trajectories_to_file(event_dict)
        elif kind == "histogram":
            event_dict = self._save_histogram_to_file(event_dict)

        if event_dict is None:
            self._logger.warning(
                "Skipping event logging due to unsupported media format."
            )
            return

        try:
            with self._lock:
                json.dump(
                    event_dict,
                    self._fp,
                    ensure_ascii=False,
                    default=self._json_serializer,
                )
                self._fp.write("\n")
                self._fp.flush()
        except Exception:
            logging.getLogger(self.name).exception(
                "Failed to write JSONL event"
            )

    def read_events(self) -> list[Event]:
        """Read stored events in delivery order without opening the handler.

        Returns:
            Events with file references as media payloads, or an empty list
            if the recording has no event log.

        """
        try:
            stream = self._log_file.open(encoding="utf-8")
        except FileNotFoundError:
            return []
        with stream:
            return [Event.from_dict(json.loads(line)) for line in stream]

    def read_artifact(self, name: str) -> Any:
        """Load the last recorded artifact with the given name.

        Args:
            name: Exact artifact name recorded by the logger.

        Returns:
            Decoded JSON or YAML data, or raw text for TXT and CSV.

        Raises:
            FileNotFoundError: If the artifact or its file is missing.
            ValueError: If the path escapes the recording directory or the
                recorded format is unsupported.

        """
        for event in reversed(self.read_events()):
            extra = event.extra or {}
            if event.kind != "artifact" or extra.get("name") != name:
                continue
            root = self._base_path.resolve()
            path = (root / event.payload).resolve()
            if not path.is_relative_to(root):
                raise ValueError(f"Artifact path is outside {root}: {path}")

            format_ = extra.get("format", "txt")
            contents = path.read_text()
            if format_ == "json":
                return json.loads(contents)
            if format_ == "yaml":
                return YAML(typ="safe", pure=True).load(contents)
            if format_ in {"txt", "csv"}:
                return contents
            raise ValueError(f"Unsupported artifact format: {format_!r}")

        raise FileNotFoundError(
            f"No recorded artifact {name!r} in {self._base_path}"
        )

    def to_dict(self) -> dict:
        """Serialize handler configuration to a dictionary.

        Returns:
            dict: Dictionary containing the handler class and its configuration.
        """
        """Serialize handler configuration to dictionary."""
        return {
            "cls": self.__class__.__name__,
            "data": {
                "path": str(self._base_path),
                "name": self.name,
            },
        }

    @classmethod
    def from_dict(cls, serialized: dict) -> Self:
        """Reconstruct a handler from its serialized representation.

        Args:
            serialized: Serialized handler dictionary.

        Returns:
            Reconstructed LocalStorageHandler instance.
        """
        data = serialized.get("data", serialized)
        return cls(
            path=Path(data["path"]),
            name=data["name"],
        )

    def _json_serializer(self, obj: object) -> JSONValue:
        """Serialize object to JSON-compatible format.

        Args:
            obj: Object to serialize.

        Returns:
            JSON-serializable representation of the object.
        """
        if isinstance(obj, np.ndarray):
            return cast(JSONValue, obj.tolist())
        if isinstance(obj, (np.integer, np.floating)):
            return cast(JSONValue, obj.item())

        # For other non-serializable objects, convert to string.
        return str(obj)

    def _save_image_to_file(self, event: dict) -> dict | None:
        """Save image data to file and update event with file path.

        Args:
            event: Event dictionary.

        Returns:
            Updated event with file path instead of raw data.
            None if the image could not be saved.

        """
        image_format = "png"
        if "extra.format" in event:
            image_format = event["extra.format"]

        image_path = self._make_media_name(
            event, self._images_dir, image_format
        )
        try:
            save_numpy_image(
                event["payload"],
                str(image_path),
                format=image_format,
            )
        except Exception:
            return None

        event["payload"] = str(image_path.relative_to(self._base_path))
        return event

    def _save_video_to_file(self, event: dict) -> dict | None:
        """Save video data to file and update event with file path.

        Args:
            event: Event dictionary.

        Returns:
            Updated event with file path instead of raw data.
            None if the video could not be saved.

        """
        video_format = "mp4"
        if "extra.format" in event:
            video_format = event["extra.format"]
        if video_format not in {"mp4", "gif"}:
            self._logger.warning(
                f"Unknown video format '{video_format}'. "
                "Supported formats are: 'mp4', 'gif'. "
                "The video will not be saved."
            )
            return None

        video_path = self._make_media_name(
            event, self._videos_dir, video_format
        )

        fps = 1.0
        if "extra.fps" in event:
            fps = float(event["extra.fps"])

        if video_format == "gif":
            video_data = event["payload"]
            loop = 0
            if "extra.loop" in event:
                loop = event["extra.loop"]
            save_numpy_gif(video_data, str(video_path), fps=int(fps), loop=loop)
            event["payload"] = str(video_path.relative_to(self._base_path))
        elif video_format == "mp4":
            video_data: np.ndarray = event["payload"]
            video_codec = "libx264"
            pix_fmt = "yuv420p"
            bitrate = None
            crf = 18
            convert_gray_to_rgb = True
            preset = "medium"
            if "extra.codec" in event:
                video_codec = event["extra.codec"]
            if "extra.pix_fmt" in event:
                pix_fmt = event["extra.pix_fmt"]
            if "extra.bitrate" in event:
                bitrate = event["extra.bitrate"]
            if "extra.crf" in event:
                crf = event["extra.crf"]
            if "extra.convert_gray_to_rgb" in event:
                convert_gray_to_rgb = event["extra.convert_gray_to_rgb"]
            if "extra.preset" in event:
                preset = event["extra.preset"]

            save_numpy_mp4(
                video_data,
                video_path,
                fps=int(fps),
                codec=video_codec,
                pix_fmt=pix_fmt,
                bitrate=bitrate,
                crf=crf,
                convert_gray_to_rgb=convert_gray_to_rgb,
                preset=preset,
            )
            event["payload"] = str(video_path.relative_to(self._base_path))
        return event

    def _save_artifact_to_file(self, event: dict) -> dict | None:
        """Save artifact data to file and update event with file path.

        Args:
            event: Event dictionary.

        Returns:
            Updated event with file path instead of raw data.
            If the artifact format is unknown, returns None.

        """
        artifact_format = "txt"
        if "extra.format" in event:
            artifact_format = event["extra.format"]

        artifact_path = self._make_media_name(
            event, self._artifacts_dir, artifact_format
        )

        if artifact_format not in {"txt", "csv", "json", "yaml"}:
            self._logger.warning(
                f"Unknown artifact format '{artifact_format}'."
                " Supported formats are: 'txt', 'csv', 'json', 'yaml'."
                " The artifact will not be saved."
            )
            return None

        if artifact_format == "json":
            event["payload"] = json.dumps(event["payload"], indent=2)

        if artifact_format == "yaml":
            event["payload"] = yaml_dump(event["payload"])

        with open(artifact_path, "w") as f:
            f.write(event["payload"])

        event["payload"] = str(artifact_path.relative_to(self._base_path))
        return event

    def _save_vector_field_to_file(self, event: dict) -> dict | None:
        """Save vector field data to file and update event with file path.

        Args:
            event: Event dictionary.

        Returns:
            dict | None: Updated event with file path instead of raw data.

        """
        vector_field_path = self._make_media_name(
            event, self._vector_fields_dir, "npy"
        )

        if "extra.store_visualization" in event:
            add_colorbar = False
            if "extra.add_colorbar" in event:
                add_colorbar = event["extra.add_colorbar"]

            mode = "magnitude"
            if "extra.mode" in event:
                mode = event["extra.mode"]

            if mode not in {"vorticity", "magnitude"}:
                self._logger.warning(
                    f"Unknown vector field visualization mode '{mode}'."
                    " Supported modes are: 'vorticity', 'magnitude'."
                    " The vector field visualization will not be saved."
                )
            else:
                save_numpy_vector_field_visualization(
                    event["payload"],
                    dir=vector_field_path.parent / Path("visualizations"),
                    name=vector_field_path.stem,
                    mode=mode,
                    add_colorbar=add_colorbar,
                )

        np.save(vector_field_path, event["payload"])

        event["payload"] = str(vector_field_path.relative_to(self._base_path))
        return event

    def _save_trajectories_to_file(self, event: dict) -> dict | None:
        """Save trajectories data to file and update event with file path.

        Args:
            event: Event dictionary.

        Returns:
            dict | None: Updated event with file path instead of raw data.
        """
        trajectories_path = self._make_media_name(
            event, self._trajectories_dir, "npy"
        )

        if event.get("extra.store_visualization"):
            try:
                save_numpy_trajectories_visualization(
                    event["payload"],
                    dir=trajectories_path.parent / Path("visualizations"),
                    name=trajectories_path.stem,
                )
            except ValueError as exc:
                self._logger.warning(
                    "Skipping trajectories visualization: %s", exc
                )

        np.save(trajectories_path, event["payload"])

        event["payload"] = str(trajectories_path.relative_to(self._base_path))
        return event

    def _save_histogram_to_file(self, event: dict) -> dict | None:
        """Save histogram data to file and update event with file path.

        Args:
            event: Event dictionary.

        Returns:
            dict: Updated event with file path instead of raw data.

        """
        histogram_path = self._make_media_name(
            event, self._histograms_dir, "npy"
        )
        np.save(histogram_path, event["payload"])

        event["payload"] = str(histogram_path.relative_to(self._base_path))
        return event

    def _make_media_name(self, event: dict, media_dir: Path, ext: str) -> Path:
        """Get the name of the media from the event extra, or generate a UUID.

        Args:
            event: Event dictionary.
            media_dir: Directory to save the media file.
            ext: File extension for the media file.

        Returns:
            Path: Path to the media file.
        """
        media_name = str(uuid4())
        if "extra.name" in event:
            media_name = event["extra.name"]
        if "step" in event and event["step"] is not None:
            media_name += f"_{event['step']}"
        path = media_dir / Path(f"{media_name}.{ext}")
        path.parent.mkdir(parents=True, exist_ok=True)
        return path


def save_arrays(path: str | Path, arrays: Mapping[str, np.ndarray]) -> None:
    """Atomically write named numeric arrays as a compressed NPZ archive.

    Args:
        path: Exact destination path. Its parent directory must exist.
        arrays: Arrays keyed by name, including boolean arrays.

    Raises:
        ValueError: If a name contains a null character or a value is not
            a NumPy array with a boolean, integer, float, or complex dtype.

    """
    destination = Path(path)
    temporary = NamedTemporaryFile(dir=destination.parent, delete=False)
    temporary_path = Path(temporary.name)
    try:
        with temporary, ZipFile(temporary, "w", ZIP_DEFLATED) as archive:
            for name, array in arrays.items():
                if "\0" in name:
                    raise ValueError(f"Invalid array name: {name!r}")
                if (
                    not isinstance(array, np.ndarray)
                    or array.dtype.kind not in "buifc"
                ):
                    raise ValueError(f"Expected a numeric array for {name!r}")
                # Write NPY members directly to allow names such as "file"
                # and "allow_pickle", which can be NumPy writer parameters.
                with archive.open(
                    f"{name}.npy", "w", force_zip64=True
                ) as entry:
                    np.save(entry, array, allow_pickle=False)
        temporary_path.replace(destination)
    finally:
        temporary_path.unlink(missing_ok=True)


def load_arrays(path: str | Path) -> dict[str, np.ndarray]:
    """Load named numeric arrays from a NumPy NPZ archive without pickle.

    Args:
        path: Path to the archive.

    Returns:
        Arrays keyed by their original names.

    Raises:
        ValueError: If a member is not a uniquely named numeric NPY array.

    """
    arrays: dict[str, np.ndarray] = {}
    with ZipFile(path) as archive:
        for member in archive.infolist():
            name = member.filename.removesuffix(".npy")
            if name == member.filename or name in arrays:
                raise ValueError(f"Invalid NPZ member: {member.filename!r}")
            with archive.open(member) as entry:
                array = np.lib.format.read_array(entry, allow_pickle=False)
            if array.dtype.kind not in "buifc":
                raise ValueError(f"Expected a numeric array for {name!r}")
            arrays[name] = array
    return arrays
