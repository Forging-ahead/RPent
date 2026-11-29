# Copyright 2026 The RPent Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Zero-Base64 binary HTTP framing for SimPool open/execute responses."""

from __future__ import annotations

import json
import struct
from collections.abc import Sequence
from typing import Any

BINARY_EXECUTE_MEDIA_TYPE = "application/vnd.rpent.execute+octet-stream"


def pack_execute_response(meta: dict[str, Any], images: Sequence[bytes]) -> bytes:
    """Pack execute metadata JSON + raw PNG byte payloads without Base64."""
    meta_bytes = json.dumps(meta, separators=(",", ":"), ensure_ascii=False).encode(
        "utf-8"
    )
    parts = [
        struct.pack("!I", len(meta_bytes)),
        meta_bytes,
        struct.pack("!I", len(images)),
    ]
    for img in images:
        parts.append(struct.pack("!I", len(img)))
        parts.append(img)
    return b"".join(parts)


def peek_execute_meta(payload: bytes) -> dict[str, Any]:
    """Decode only the leading JSON metadata frame without copying PNG payloads."""
    mv = memoryview(payload)
    if len(mv) < 4:
        raise ValueError("Truncated binary execute response")
    (meta_len,) = struct.unpack_from("!I", mv, 0)
    if len(mv) < 4 + meta_len:
        raise ValueError("Truncated binary execute metadata")
    return json.loads(bytes(mv[4 : 4 + meta_len]).decode("utf-8"))


def unpack_execute_response(payload: bytes) -> tuple[dict[str, Any], list[bytes]]:
    """Unpack binary execute payload into ``(meta_dict, raw_png_images)``."""
    mv = memoryview(payload)
    total = len(mv)
    if total < 8:
        raise ValueError("Truncated binary execute response")
    try:
        (meta_len,) = struct.unpack_from("!I", mv, 0)
        pos = 4 + meta_len
        if pos + 4 > total:
            raise ValueError(
                f"Truncated binary execute metadata: need {pos + 4} bytes, got {total}"
            )
        meta = json.loads(bytes(mv[4:pos]).decode("utf-8"))
        (n_images,) = struct.unpack_from("!I", mv, pos)
        pos += 4
        images: list[bytes] = []
        for idx in range(n_images):
            if pos + 4 > total:
                raise ValueError(
                    f"Truncated binary execute image header {idx}/{n_images}"
                )
            (img_len,) = struct.unpack_from("!I", mv, pos)
            pos += 4
            if pos + img_len > total:
                raise ValueError(
                    f"Truncated binary execute image {idx}/{n_images}: "
                    f"need {img_len} bytes, have {total - pos}"
                )
            images.append(bytes(mv[pos : pos + img_len]))
            pos += img_len
        if pos != total:
            raise ValueError(
                f"Malformed binary execute response: {total - pos} trailing bytes"
            )
        return meta, images
    except (struct.error, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Malformed binary execute response: {exc}") from exc
