#!/usr/bin/env python3
"""
Skrypt do transkrypcji wideo z YouTube.

Użycie:
    python transcribe_yt.py <youtube_url> [--model MODEL] [--output OUTPUT] [--groq]

Wymagane pakiety:
    pip install yt-dlp faster-whisper pydub requests

Dla Groq API ustaw zmienną środowiskową:
    export GROQ_API_KEY="twój_klucz"

Przykład:
    python transcribe_yt.py "https://www.youtube.com/watch?v=XXXXX" --groq
"""

import argparse
import os
import re
import sys
import tempfile
from pathlib import Path


def sanitize_filename(title: str) -> str:
    """Usuwa niedozwolone znaki z nazwy pliku."""
    sanitized = re.sub(r'[<>:"/\\|?*]', '', title)
    sanitized = sanitized.strip()
    return sanitized[:100]


def download_audio(url: str, output_path: str) -> tuple[str, str]:
    """Pobiera audio z YouTube i zwraca ścieżkę do pliku oraz tytuł."""
    import yt_dlp
    import glob

    ydl_opts = {
        'format': 'bestaudio/best',
        'postprocessors': [{
            'key': 'FFmpegExtractAudio',
            'preferredcodec': 'mp3',
            'preferredquality': '192',
        }],
        'outtmpl': os.path.join(output_path, '%(title)s.%(ext)s'),
        'quiet': False,
        'no_warnings': False,
    }

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        title = info.get('title', 'video')

    # Znajdź rzeczywisty plik MP3 (unika problemów z Unicode w nazwach)
    mp3_files = glob.glob(os.path.join(output_path, "*.mp3"))
    if not mp3_files:
        raise FileNotFoundError(f"Nie znaleziono pliku MP3 w {output_path}")
    audio_file = mp3_files[0]  # Powinien być tylko jeden

    return audio_file, title


def format_timestamp(seconds: float) -> str:
    """Konwertuje sekundy na format HH:MM:SS."""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def get_audio_duration(audio_path: str) -> float:
    """Pobiera długość audio w sekundach za pomocą ffprobe."""
    import subprocess
    import json

    result = subprocess.run(
        ['ffprobe', '-v', 'quiet', '-print_format', 'json', '-show_format', audio_path],
        capture_output=True, text=True
    )
    info = json.loads(result.stdout)
    return float(info['format']['duration'])


def split_audio_for_groq(audio_path: str, chunk_duration_sec: int = 600) -> list[tuple[str, float]]:
    """
    Dzieli audio na kawałki dla Groq API (limit 25MB) używając ffmpeg.
    Zwraca listę (ścieżka_do_chunka, offset_w_sekundach).
    """
    import subprocess

    print("Dzielenie audio na kawałki...")

    total_duration = get_audio_duration(audio_path)
    print(f"Całkowita długość: {format_timestamp(total_duration)}")

    chunks = []
    temp_dir = tempfile.mkdtemp()

    i = 0
    start_sec = 0
    while start_sec < total_duration:
        chunk_path = os.path.join(temp_dir, f"chunk_{i:04d}.mp3")
        end_sec = min(start_sec + chunk_duration_sec, total_duration)

        # Użyj ffmpeg do wycięcia kawałka
        subprocess.run([
            'ffmpeg', '-y', '-i', audio_path,
            '-ss', str(start_sec),
            '-t', str(chunk_duration_sec),
            '-acodec', 'libmp3lame', '-ab', '128k',
            '-v', 'quiet',
            chunk_path
        ], check=True)

        chunks.append((chunk_path, start_sec))
        print(f"  Chunk {i+1}: {format_timestamp(start_sec)} - {format_timestamp(end_sec)}")

        start_sec += chunk_duration_sec
        i += 1

    print(f"Podzielono na {len(chunks)} kawałków")
    return chunks


def transcribe_with_groq(audio_path: str, api_key: str) -> list[dict]:
    """Transkrybuje audio za pomocą Groq API."""
    import requests

    # Podziel audio na kawałki (10 min)
    chunks = split_audio_for_groq(audio_path, chunk_duration_sec=600)

    all_segments = []

    for i, (chunk_path, offset_seconds) in enumerate(chunks):
        print(f"Transkrybuję kawałek {i+1}/{len(chunks)}...")

        with open(chunk_path, 'rb') as audio_file:
            response = requests.post(
                "https://api.groq.com/openai/v1/audio/transcriptions",
                headers={
                    "Authorization": f"Bearer {api_key}",
                },
                files={
                    "file": (os.path.basename(chunk_path), audio_file, "audio/mpeg"),
                },
                data={
                    "model": "whisper-large-v3",
                    "language": "pl",
                    "response_format": "verbose_json",
                },
            )

        if response.status_code != 200:
            print(f"Błąd API: {response.status_code} - {response.text}")
            continue

        result = response.json()

        # Przetwórz segmenty z offsetem
        if 'segments' in result:
            for seg in result['segments']:
                all_segments.append({
                    'start': seg['start'] + offset_seconds,
                    'end': seg['end'] + offset_seconds,
                    'text': seg['text'].strip()
                })
        elif 'text' in result:
            # Jeśli brak segmentów, użyj całego tekstu
            all_segments.append({
                'start': offset_seconds,
                'end': offset_seconds + 600,
                'text': result['text'].strip()
            })

        # Usuń chunk po przetworzeniu
        os.remove(chunk_path)

    return all_segments


def transcribe_with_faster_whisper(audio_path: str, model_size: str = "large-v3") -> list[dict]:
    """Transkrybuje audio za pomocą faster-whisper (lokalnie)."""
    from faster_whisper import WhisperModel

    print(f"Ładowanie modelu {model_size}...")
    model = WhisperModel(model_size, device="auto", compute_type="auto")

    print("Rozpoczynam transkrypcję...")
    segments, info = model.transcribe(
        audio_path,
        language="pl",
        beam_size=5,
        word_timestamps=False,
        vad_filter=True,
    )

    print(f"Wykryty język: {info.language} (pewność: {info.language_probability:.2%})")

    results = []
    for segment in segments:
        results.append({
            'start': segment.start,
            'end': segment.end,
            'text': segment.text.strip()
        })
        print(f"[{format_timestamp(segment.start)}] {segment.text.strip()[:50]}...")

    return results


def save_to_markdown(segments: list[dict], title: str, output_path: str, url: str):
    """Zapisuje transkrypcję do pliku Markdown."""
    filename = sanitize_filename(title) + ".md"
    filepath = os.path.join(output_path, filename)

    with open(filepath, 'w', encoding='utf-8') as f:
        f.write(f"# {title}\n\n")
        f.write(f"**Źródło:** {url}\n\n")
        f.write("---\n\n")
        f.write("## Transkrypcja\n\n")

        for segment in segments:
            timestamp = format_timestamp(segment['start'])
            f.write(f"**[{timestamp}]** {segment['text']}\n\n")

    print(f"\nTranskrypcja zapisana do: {filepath}")
    return filepath


def main():
    parser = argparse.ArgumentParser(
        description="Transkrypcja wideo z YouTube do pliku Markdown"
    )
    parser.add_argument("url", help="Link do wideo na YouTube")
    parser.add_argument(
        "--groq",
        action="store_true",
        help="Użyj Groq API (szybkie, darmowe, wymaga GROQ_API_KEY)"
    )
    parser.add_argument(
        "--model",
        default="large-v3",
        choices=["tiny", "base", "small", "medium", "large-v2", "large-v3"],
        help="Rozmiar modelu dla lokalnego Whisper (domyślnie: large-v3)"
    )
    parser.add_argument(
        "--output",
        default=".",
        help="Katalog wyjściowy dla pliku MD (domyślnie: bieżący katalog)"
    )
    parser.add_argument(
        "--keep-audio",
        action="store_true",
        help="Zachowaj pobrany plik audio"
    )

    args = parser.parse_args()

    # Sprawdź Groq API key jeśli wybrano --groq
    groq_api_key = None
    if args.groq:
        groq_api_key = os.environ.get("GROQ_API_KEY")
        if not groq_api_key:
            print("Błąd: Ustaw zmienną GROQ_API_KEY")
            print("  export GROQ_API_KEY='twój_klucz'")
            print("  Klucz możesz uzyskać na: https://console.groq.com/keys")
            sys.exit(1)

    # Sprawdź URL
    if "youtube.com" not in args.url and "youtu.be" not in args.url:
        print("Ostrzeżenie: URL nie wygląda na link do YouTube")

    os.makedirs(args.output, exist_ok=True)

    if args.keep_audio:
        audio_dir = args.output
    else:
        temp_dir = tempfile.mkdtemp()
        audio_dir = temp_dir

    try:
        # 1. Pobierz audio
        print(f"Pobieram audio z: {args.url}")
        audio_path, title = download_audio(args.url, audio_dir)
        print(f"Audio pobrane: {audio_path}")

        # 2. Transkrybuj
        if args.groq:
            print("\nUżywam Groq API (whisper-large-v3)...")
            segments = transcribe_with_groq(audio_path, groq_api_key)
        else:
            print(f"\nUżywam lokalnego faster-whisper ({args.model})...")
            segments = transcribe_with_faster_whisper(audio_path, args.model)

        if not segments:
            print("Błąd: Nie udało się uzyskać transkrypcji")
            sys.exit(1)

        # 3. Zapisz do MD
        save_to_markdown(segments, title, args.output, args.url)

        print(f"\nGotowe! Przetworzono {len(segments)} segmentów.")

    finally:
        if not args.keep_audio and 'temp_dir' in locals():
            import shutil
            shutil.rmtree(temp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
