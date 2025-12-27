import argparse
import csv
import logging
import subprocess
import sys
import time
from pathlib import Path
import shutil


def collect_audio_files(input_dir: Path) -> list[Path]:
    # Only pass actual audio files to demucs CLI (avoid passing a directory).
    exts = {".wav", ".mp3", ".flac", ".m4a", ".aac", ".ogg", ".wma", ".alac", ".aiff", ".aif"}
    return sorted([p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in exts])


def expected_outputs(stems_mode: str) -> list[str]:
    if stems_mode == "vocals":
        return ["vocals.wav", "no_vocals.wav"]
    return ["vocals.wav", "drums.wav", "bass.wav", "other.wav"]


def should_skip(output_dir: Path, track_stem: str, expected: list[str], skip_mode: str) -> bool:
    # Demucs writes to output_dir/<model_name>/<track_stem>/<stem>.wav
    for model_dir in output_dir.iterdir():
        if not model_dir.is_dir():
            continue
        track_dir = model_dir / track_stem
        if not track_dir.exists():
            continue
        if skip_mode == "vocals":
            if (track_dir / "vocals.wav").exists():
                return True
        elif skip_mode == "any":
            if any((track_dir / name).exists() for name in expected):
                return True
        elif skip_mode == "all":
            if all((track_dir / name).exists() for name in expected):
                return True
    return False


def build_demucs_command(
    input_files: list[Path], output_dir: Path, device: str, workers: int, stems_mode: str
) -> list[str]:
    # Use demucs CLI for robust CUDA usage and audio handling.
    cmd = [
        sys.executable,
        "-m",
        "demucs",
        "-d",
        device,
        "-o",
        str(output_dir),
        "--jobs",
        str(workers),
    ]
    if stems_mode == "vocals":
        cmd.extend(["--two-stems", "vocals"])
    cmd.extend([str(p) for p in input_files])
    return cmd


def run_with_heartbeat(cmd: list[str], heartbeat_sec: int, logger: logging.Logger) -> int:
    start = time.time()
    proc = subprocess.Popen(cmd)
    next_beat = start + heartbeat_sec
    while True:
        ret = proc.poll()
        if ret is not None:
            return ret
        now = time.time()
        if now >= next_beat:
            elapsed = int(now - start)
            logger.info("Still running... elapsed=%ss", elapsed)
            next_beat = now + heartbeat_sec
        time.sleep(1)


def write_csv_row(csv_path: Path, row: dict[str, str]) -> None:
    is_new = not csv_path.exists()
    with csv_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "timestamp",
                "status",
                "path",
                "stem",
                "duration_sec",
                "elapsed_sec",
                "exit_code",
                "message",
            ],
        )
        if is_new:
            writer.writeheader()
        writer.writerow(row)


def load_failed_from_csv(csv_path: Path) -> list[Path]:
    if not csv_path.exists():
        return []
    failed = []
    with csv_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get("status") == "failed":
                path = row.get("path", "")
                if path:
                    failed.append(Path(path))
    return failed


def get_ffprobe_path() -> str | None:
    found = shutil.which("ffprobe")
    if found:
        return found
    fallback = (
        r"C:\Users\Owner\AppData\Local\Microsoft\WinGet\Packages"
        r"\Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe"
        r"\ffmpeg-8.0.1-full_build\bin\ffprobe.exe"
    )
    return fallback if Path(fallback).exists() else None


def get_duration_sec(ffprobe_path: str | None, audio_path: Path) -> float:
    if not ffprobe_path:
        return 0.0
    cmd = [
        ffprobe_path,
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(audio_path),
    ]
    try:
        out = subprocess.check_output(cmd, text=True).strip()
        return float(out) if out else 0.0
    except Exception:
        return 0.0


def main() -> int:
    parser = argparse.ArgumentParser(description="Batch run Demucs on a directory.")
    parser.add_argument("--input_dir", required=True, help="Input folder with audio files")
    parser.add_argument("--output_dir", required=True, help="Output folder for stems")
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"], help="Device to use")
    parser.add_argument("--workers", type=int, default=1, help="Number of parallel jobs")
    parser.add_argument("--log_path", default="", help="Log file path (default: output_dir/demucs_batch.log)")
    parser.add_argument("--heartbeat_sec", type=int, default=300, help="Progress log interval in seconds")
    parser.add_argument("--csv_path", default="", help="CSV log path (default: output_dir/demucs_batch.csv)")
    parser.add_argument("--stems", default="vocals", choices=["vocals", "all"], help="Output stems mode")
    parser.add_argument(
        "--skip_mode",
        default="all",
        choices=["all", "any", "vocals"],
        help="Skip rule when outputs exist",
    )
    parser.add_argument("--max_retries", type=int, default=10, help="Max retries per file on failure")
    parser.add_argument("--retry_delay_sec", type=int, default=5, help="Delay between retries in seconds")
    parser.add_argument(
        "--retry_failed",
        action="store_true",
        help="Process only files marked failed in the CSV log",
    )
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)

    if not input_dir.exists():
        print(f"Input directory not found: {input_dir}")
        return 1

    output_dir.mkdir(parents=True, exist_ok=True)

    log_path = Path(args.log_path) if args.log_path else output_dir / "demucs_batch.log"
    csv_path = Path(args.csv_path) if args.csv_path else output_dir / "demucs_batch.csv"
    logger = logging.getLogger("demucs_batch")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setFormatter(formatter)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(formatter)
    logger.addHandler(fh)
    logger.addHandler(sh)

    if args.retry_failed:
        input_files = [p for p in load_failed_from_csv(csv_path) if p.exists()]
        if not input_files:
            logger.info("No failed entries found in CSV: %s", csv_path)
            return 0
        logger.info("Retrying %s failed files from CSV: %s", len(input_files), csv_path)
    else:
        input_files = collect_audio_files(input_dir)

    if not input_files:
        logger.error("No supported audio files found in: %s", input_dir)
        return 1

    total = len(input_files)
    logger.info("Found %s audio files", total)

    ffprobe_path = get_ffprobe_path()
    if not ffprobe_path:
        logger.warning("ffprobe not found; duration logging will be skipped")

    expected = expected_outputs(args.stems)
    completed = 0
    failed = 0
    skipped = 0
    start_all = time.time()
    total_audio_sec = 0.0

    for idx, audio in enumerate(input_files, start=1):
        duration_sec = get_duration_sec(ffprobe_path, audio)
        total_audio_sec += duration_sec
        if should_skip(output_dir, audio.stem, expected, args.skip_mode):
            skipped += 1
            logger.info("Skip %s/%s (output exists): %s", idx, total, audio.name)
            write_csv_row(
                csv_path,
                {
                    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "status": "skipped",
                    "path": str(audio),
                    "stem": audio.stem,
                    "duration_sec": f"{duration_sec:.2f}",
                    "elapsed_sec": "0",
                    "exit_code": "",
                    "message": "output exists",
                },
            )
            continue

        cmd = build_demucs_command([audio], output_dir, args.device, args.workers, args.stems)
        logger.info("Start %s/%s: %s", idx, total, audio.name)
        logger.info("Running: %s", " ".join(cmd))

        start_one = time.time()
        final_ret: int | None = None
        final_msg = ""
        for attempt in range(1, args.max_retries + 1):
            try:
                logger.info("Attempt %s/%s for %s", attempt, args.max_retries, audio.name)
                ret = run_with_heartbeat(cmd, args.heartbeat_sec, logger)
                if ret == 0:
                    final_ret = 0
                    break
                final_ret = ret
                final_msg = "non-zero exit"
            except Exception as exc:
                final_ret = None
                final_msg = str(exc)
                logger.error("Attempt %s failed: %s", attempt, exc)

            if attempt < args.max_retries:
                logger.info("Retrying in %ss", args.retry_delay_sec)
                time.sleep(args.retry_delay_sec)

        if final_ret == 0:
            completed += 1
            elapsed_one = int(time.time() - start_one)
            logger.info("Done %s/%s: %s", idx, total, audio.name)
            write_csv_row(
                csv_path,
                {
                    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "status": "completed",
                    "path": str(audio),
                    "stem": audio.stem,
                    "duration_sec": f"{duration_sec:.2f}",
                    "elapsed_sec": str(elapsed_one),
                    "exit_code": "0",
                    "message": f"attempts={attempt}",
                },
            )
        else:
            failed += 1
            logger.error("Failed %s/%s: %s (exit=%s)", idx, total, audio.name, final_ret)
            write_csv_row(
                csv_path,
                {
                    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "status": "failed",
                    "path": str(audio),
                    "stem": audio.stem,
                    "duration_sec": f"{duration_sec:.2f}",
                    "elapsed_sec": "0",
                    "exit_code": "" if final_ret is None else str(final_ret),
                    "message": final_msg or f"attempts={attempt}",
                },
            )

    elapsed_all = int(time.time() - start_all)
    total_audio_min = total_audio_sec / 60.0
    speed = (total_audio_sec / elapsed_all) if elapsed_all > 0 else 0.0
    logger.info(
        "Total audio duration: %.2fs (%.2f min)", total_audio_sec, total_audio_min
    )
    logger.info("Processing time: %ss (speed=%.2fx)", elapsed_all, speed)
    logger.info(
        "Summary: completed=%s skipped=%s failed=%s total=%s elapsed=%ss",
        completed,
        skipped,
        failed,
        total,
        elapsed_all,
    )
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
