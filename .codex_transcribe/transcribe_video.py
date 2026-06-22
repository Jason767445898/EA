"""本地视频转写工具。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from faster_whisper import WhisperModel


def format_ts(seconds: float) -> str:
    total = int(round(seconds))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("video", type=Path)
    parser.add_argument("--model", default="small")
    parser.add_argument("--language", default="zh")
    parser.add_argument("--output-dir", type=Path, default=Path("output_video"))
    parser.add_argument("--beam-size", type=int, default=1)
    parser.add_argument("--vad-filter", action="store_true")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    model = WhisperModel(args.model, device="cpu", compute_type="int8")
    segments_iter, info = model.transcribe(
        str(args.video),
        language=args.language,
        beam_size=args.beam_size,
        vad_filter=args.vad_filter,
        vad_parameters={"min_silence_duration_ms": 500},
    )

    segments = []
    lines = []
    for seg in segments_iter:
        item = {
            "start": seg.start,
            "end": seg.end,
            "start_text": format_ts(seg.start),
            "end_text": format_ts(seg.end),
            "text": seg.text.strip(),
        }
        segments.append(item)
        lines.append(f"[{item['start_text']} - {item['end_text']}] {item['text']}")

    payload = {
        "video": str(args.video),
        "model": args.model,
        "language": args.language,
        "detected_language": info.language,
        "language_probability": info.language_probability,
        "duration": info.duration,
        "duration_text": format_ts(info.duration),
        "segments": segments,
    }

    (args.output_dir / "video_transcript.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (args.output_dir / "video_transcript.txt").write_text(
        "\n".join(lines),
        encoding="utf-8",
    )
    print(f"wrote {len(segments)} segments to {args.output_dir}")


if __name__ == "__main__":
    main()
