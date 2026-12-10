"""Format, preview, and page through notebook cell outputs."""

import re
from copy import deepcopy
from dataclasses import dataclass, field
from hashlib import blake2s
from html.parser import HTMLParser
from json import JSONEncoder, dumps

from nbformat import NotebookNode

from .file_store import CellReference, cell_identifier

DEFAULT_MAX_OUTPUT_CHARS = 1000
_output_encoder = JSONEncoder(ensure_ascii=False, separators=(",", ":"))
_audio_tag = re.compile(r"<audio(?=[\s/>])", re.IGNORECASE)
_audio_data_uri = re.compile(r"data:(audio/[^;,\s]+);base64,", re.IGNORECASE)


@dataclass(frozen=True)
class ReadCellOutput(CellReference):
    output_index: int = field(metadata={"description": "Original zero-based position in the saved outputs."})
    output: dict[str, object] | None = field(
        metadata={"description": "Text, error text, and image or audio descriptors. Null if no preview is available."},
    )
    offset: int = field(metadata={"description": "Requested zero-based text character offset before JSON escaping."})
    next_offset: int | None = field(metadata={"description": "Offset for the next page, or null at the end of the text."})
    text_mime_types: list[str] = field(
        default_factory=list, metadata={"description": "Saved textual MIME types available for explicit retrieval."},
    )
    output_hash: str | None = field(
        default=None, metadata={"description": "Hash of the selected output text. Pass it when continuing a page."},
    )


@dataclass(frozen=True)
class CellOutputPreview:
    outputs: list[dict[str, object]]
    output_indices: list[int]
    output_count: int
    outputs_truncated: bool = False
    outputs_filtered: bool = False


def cell_outputs(cell: NotebookNode) -> list[NotebookNode]:
    return cell.get("outputs", [])


def _clip_output_text(text: str, limit: int) -> str:
    low, high = 0, min(len(text), limit)
    while low < high:
        middle = (low + high + 1) // 2
        if len(_output_encoder.encode(text[:middle])) - 2 <= limit:
            low = middle
        else:
            high = middle - 1
    return text[:low]


def cell_output_at(cell: NotebookNode, index: int, output_index: int) -> NotebookNode:
    outputs = cell_outputs(cell)
    count = len(outputs)
    if not 0 <= output_index < count:
        if not outputs:
            raise ValueError(
                f"Output index out of range: {output_index}. Cell at index {index} has no saved outputs."
            )
        raise ValueError(
            f"Output index out of range: {output_index}. For cell at index {index}, "
            f"the saved output count is {count}. Valid output indices satisfy 0 <= output_index < {count}. "
            "Use read_cell with include_outputs=true to check the current output_indices."
        )
    return outputs[output_index]


def error_output_text(output: NotebookNode) -> str:
    traceback: list[str] = output["traceback"]
    return "\n".join([f"{output['ename']}: {output['evalue']}", *traceback])


def _is_json_mime(mime_type: str) -> bool:
    return mime_type == "application/json" or (
        mime_type.endswith("+json") and not mime_type.startswith(("image/", "audio/", "video/"))
    )


def textual_output_mime_types(data: dict[str, object]) -> list[str]:
    return [
        mime for mime, value in data.items()
        if _is_json_mime(mime) or (mime.startswith("text/") and isinstance(value, str))
    ]


def textual_output_mime(mime_type: str, value: object) -> str:
    if _is_json_mime(mime_type):
        return dumps(value, ensure_ascii=False, indent=2)
    if isinstance(value, str):
        return value
    raise ValueError(f"Expected text for MIME type {mime_type!r}")


class _EmbeddedAudioParser(HTMLParser):
    def __init__(self, audio: dict[str, list[str]]) -> None:
        super().__init__()
        self.audio = audio
        self.in_audio = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "audio":
            self.in_audio = True
        if self.in_audio and tag in {"audio", "source"}:
            src = dict(attrs).get("src") or ""
            match = _audio_data_uri.match(src)
            if match and len(src) > match.end():
                self.audio.setdefault(match[1].lower(), []).append(src[match.end():])

    def handle_endtag(self, tag: str) -> None:
        if tag == "audio":
            self.in_audio = False


def saved_audio_data(data: dict[str, object]) -> dict[str, list[str]]:
    audio = {
        mime: [value] for mime, value in data.items()
        if mime.startswith("audio/") and isinstance(value, str) and value
    }
    # IPython.display.Audio wraps an embedded clip in HTML.
    html = data.get("text/html")
    if isinstance(html, str) and _audio_tag.search(html):
        parser = _EmbeddedAudioParser(audio)
        try:
            parser.feed(html)
            parser.close()
        except AssertionError:
            # Older HTMLParser versions can reject malformed declarations.
            pass
    return audio


def _previewable_output(output: NotebookNode, mime_type: str | None = None) -> dict[str, object] | None:
    output_type = output["output_type"]
    if output_type == "stream":
        return {"output_type": output_type, "name": output["name"], "text": output["text"]}
    if output_type == "error":
        return {
            "output_type": output_type, "ename": output["ename"],
            "evalue": output["evalue"], "traceback": output["traceback"],
        }
    if output_type not in {"display_data", "execute_result"}:
        return None

    data: dict[str, object] = output["data"]
    media: dict[str, object] = {}
    if mime_type is None:
        mime_type = "text/plain"
        text = data.get(mime_type)
        images = [
            {"mime_type": mime} for mime, value in data.items()
            if mime.startswith("image/") and isinstance(value, str) and value
        ]
        if images:
            media["images"] = images
        audio = saved_audio_data(data)
        if audio:
            media["audio"] = [
                {"mime_type": mime, "clip_count": len(clips)} if len(clips) > 1 else {"mime_type": mime}
                for mime, clips in audio.items()
            ]
    else:
        text = textual_output_mime(mime_type, data[mime_type])
    if not isinstance(text, str) and not media:
        return None
    preview: dict[str, object] = {
        "output_type": output_type,
        "data": {mime_type: text} if isinstance(text, str) else {},
        "metadata": {},
    }
    if output_type == "execute_result":
        preview["execution_count"] = output["execution_count"]
    preview.update(media)
    return preview


def cell_output_page(
    index: int,
    cell: NotebookNode,
    output_index: int,
    offset: int,
    length: int | None,
    max_output_chars: int,
    mime_type: str | None = None,
    output_hash: str | None = None,
) -> ReadCellOutput:
    output = cell_output_at(cell, index, output_index)
    data: dict[str, object] = output.get("data", {})
    text_mime_types = textual_output_mime_types(data)
    if mime_type is not None and mime_type not in text_mime_types:
        if output["output_type"] == "stream":
            raise ValueError(
                f"Output {output_index} is a {output['name']} stream. "
                f"Omit mime_type to read its text (received {mime_type!r})."
            )
        raise ValueError(f"Output {output_index} has no saved textual representation for {mime_type!r}")
    preview = _previewable_output(output, mime_type)
    cell_id = cell_identifier(cell)
    stale_message = "Saved output changed. Read it again from offset 0."
    if preview is None:
        if output_hash is not None:
            raise ValueError(stale_message)
        return ReadCellOutput(
            index=index,
            cell_id=cell_id,
            output_index=output_index,
            output=None,
            offset=offset,
            next_offset=None,
            text_mime_types=text_mime_types,
        )

    output_type = preview["output_type"]
    if output_type == "error":
        preview = {"output_type": output_type, "text": error_output_text(output)}
        fields, key = preview, "text"
    elif output_type == "stream":
        fields, key = preview, "text"
    else:
        fields = preview["data"]
        assert isinstance(fields, dict)
        key = mime_type or "text/plain"

    text = fields.get(key)
    assert text is None or isinstance(text, str)
    current_hash = None
    if text is not None:
        fields[key] = ""
        identity = _output_encoder.encode([cell_id, output_index, mime_type, preview])
        digest = blake2s(identity.encode("utf-8"), digest_size=16)
        digest.update(text.encode("utf-8"))
        current_hash = digest.hexdigest()
    if output_hash is not None and output_hash != current_hash:
        raise ValueError(stale_message)
    available = max_output_chars - len(_output_encoder.encode(preview))
    if available < 0:
        raise ValueError("max_output_chars is too small for the output preview")

    next_offset = None
    if text is not None:
        window = available if length is None else min(length, available)
        page = _clip_output_text(text[offset:offset + window], available)
        fields[key] = page
        end = offset + len(page)
        if end < len(text):
            if not page:
                raise ValueError("max_output_chars is too small to include any output text")
            next_offset = end
    return ReadCellOutput(
        index=index,
        cell_id=cell_id,
        output_index=output_index,
        output=preview,
        offset=offset,
        next_offset=next_offset,
        text_mime_types=text_mime_types,
        output_hash=current_hash,
    )


def _output_preview(output: dict[str, object], limit: int) -> dict[str, object] | None:
    output_type = output["output_type"]
    preview: dict[str, object]
    fields: dict[str, object]
    if output_type == "stream":
        preview = {"output_type": output_type, "name": output["name"], "text": ""}
        fields, key, text = preview, "text", output["text"]
    elif output_type == "error":
        preview = {"output_type": output_type, "ename": output["ename"], "evalue": "", "traceback": []}
        fields, key, text = preview, "evalue", output["evalue"]
    else:
        data = output["data"]
        assert isinstance(data, dict)
        key = "text/plain"
        text = data.get(key)
        if not isinstance(text, str):
            return None
        fields = {key: ""}
        preview = {**output, "data": fields}

    available = limit - len(_output_encoder.encode(preview))
    if available < 0:
        return None
    assert isinstance(text, str)
    fields[key] = _clip_output_text(text, available)
    if output_type == "error":
        remaining = limit - len(_output_encoder.encode(preview))
        frames: list[str] = []
        traceback = output["traceback"]
        assert isinstance(traceback, list)
        for frame in reversed(traceback):
            separator = 1 if frames else 0
            budget = remaining - separator - 2  # The frame's quotation marks.
            if budget < 0:
                break
            clipped = _clip_output_text(frame, budget)
            if frame and not clipped:
                break
            frames.append(clipped)
            remaining -= len(_output_encoder.encode(clipped)) + separator
            if clipped != frame:
                break
        preview["traceback"] = frames[::-1]
    return preview


def _output_size(output: dict[str, object], limit: int) -> int:
    size = 0
    for part in _output_encoder.iterencode(output):
        size += len(part)
        if size > limit:
            break
    return size


def _fit_output(
    output: dict[str, object], size: int, budget: int
) -> tuple[dict[str, object] | None, int]:
    if size < budget:
        return deepcopy(output), size + 1
    preview = _output_preview(output, budget - 1)
    if preview is None:
        return None, 0
    return preview, len(_output_encoder.encode(preview)) + 1


def _limit_outputs(
    outputs: list[dict[str, object]], max_output_chars: int
) -> tuple[list[dict[str, object]], list[int], bool]:
    if not outputs:
        return [], [], False

    # Charge each output for a comma. The first output's unused comma covers one bracket.
    remaining = max_output_chars - 1
    sizes = [_output_size(output, remaining) for output in outputs]
    final_output, final_size = outputs[-1], sizes[-1]
    final_budget = remaining
    if final_output["output_type"] != "error":
        # Reserve up to a quarter for all earlier outputs combined.
        earlier_size = sum(size + 1 for size in sizes[:-1])
        final_budget -= min(earlier_size, remaining // 4)
    final_preview, final_cost = _fit_output(final_output, final_size, final_budget)
    remaining -= final_cost

    order = sorted(range(len(outputs) - 1), key=sizes.__getitem__)
    previews: list[dict[str, object] | None] = [None] * len(outputs)
    truncated = False
    for offset, index in enumerate(order):
        # Give any unused share of a smaller output to the outputs that follow.
        budget = remaining // (len(order) - offset)
        previews[index], cost = _fit_output(outputs[index], sizes[index], budget)
        remaining -= cost
        truncated |= cost != sizes[index] + 1

    if remaining and final_cost != final_size + 1:
        final_preview, final_cost = _fit_output(final_output, final_size, final_cost + remaining)
    previews[-1] = final_preview
    retained: list[dict[str, object]] = []
    output_indices: list[int] = []
    for index, preview in enumerate(previews):
        if preview is not None:
            retained.append(preview)
            output_indices.append(index)
    return retained, output_indices, truncated or final_cost != final_size + 1


def cell_output_preview(
    cell: NotebookNode, max_output_chars: int = DEFAULT_MAX_OUTPUT_CHARS
) -> CellOutputPreview:
    outputs = cell_outputs(cell)
    candidates: list[dict[str, object]] = []
    original_indices: list[int] = []
    filtered = False
    for index, output in enumerate(outputs):
        candidate = _previewable_output(output)
        filtered |= candidate != output
        if candidate is not None:
            candidates.append(candidate)
            original_indices.append(index)
    previews, indices, truncated = _limit_outputs(candidates, max_output_chars)
    return CellOutputPreview(previews, [original_indices[index] for index in indices], len(outputs), truncated, filtered)
