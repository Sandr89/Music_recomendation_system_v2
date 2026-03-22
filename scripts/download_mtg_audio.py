from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

EXTS = [".mp3", ".m4a", ".webm", ".wav", ".ogg", ".opus", ".flac"]


def _has_any_audio(path: Path) -> bool:
    if path.exists():
        return True
    return any(path.with_suffix(ext).exists() for ext in EXTS)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download MTG-Jamendo tracks from track_url list.")
    parser.add_argument("--subset_csv", type=Path, required=True, help="Subset CSV with track_id,track_url,audio_path")
    parser.add_argument("--max_tracks", type=int, default=500, help="Safety limit per run")
    parser.add_argument(
        "--target_downloaded",
        type=int,
        default=0,
        help="Stop when at least this many files exist locally (0 disables).",
    )
    parser.add_argument("--skip_existing", action="store_true", default=True)
    parser.add_argument("--socket_timeout", type=int, default=25, help="Network timeout per request in seconds.")
    parser.add_argument("--retries", type=int, default=1, help="Retries per track download.")
    return parser.parse_args()


def main() -> None:
    try:
        import yt_dlp
    except Exception as exc:
        raise RuntimeError("Please install yt-dlp: pip install yt-dlp") from exc

    args = parse_args()
    df = pd.read_csv(args.subset_csv)
    required = {"track_id", "track_url", "audio_path"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in subset CSV: {sorted(missing)}")

    existing_before = int(df["audio_path"].astype(str).apply(lambda p: _has_any_audio(Path(p))).sum())
    attempts = 0
    downloaded_now = 0
    for row in df.itertuples(index=False):
        if attempts >= args.max_tracks:
            break
        if args.target_downloaded > 0:
            current_existing = existing_before + downloaded_now
            if current_existing >= args.target_downloaded:
                break

        url = str(row.track_url) if isinstance(row.track_url, str) else ""
        if not url or url.lower() == "nan":
            continue
        out_path = Path(str(row.audio_path))
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if args.skip_existing and _has_any_audio(out_path):
            continue

        attempts += 1
        ydl_opts = {
            "format": "bestaudio/best",
            "outtmpl": str(out_path.with_suffix(".%(ext)s")),
            "quiet": True,
            "noplaylist": True,
            "nopart": True,
            "socket_timeout": args.socket_timeout,
            "retries": args.retries,
        }
        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                ydl.download([url])
            if _has_any_audio(out_path):
                downloaded_now += 1
        except Exception:
            continue

    total_existing = int(df["audio_path"].astype(str).apply(lambda p: _has_any_audio(Path(p))).sum())
    print(
        f"Downloaded now: {downloaded_now}; attempted: {attempts}; "
        f"total local files: {total_existing}/{len(df)}"
    )


if __name__ == "__main__":
    main()
