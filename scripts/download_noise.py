
import csv
import urllib.request
from pathlib import Path

# ESC-50 official GitHub repository
BASE_URL = "https://raw.githubusercontent.com/karolpiczak/ESC-50/master"

# Project directories
PROJECT_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_DIR / "data" / "noise" / "audio"

# Required environmental noise categories
REQUIRED_CATEGORIES = {"wind", "rain", "sea_waves", "engine"}

METADATA_URL = f"{BASE_URL}/meta/esc50.csv"


def download_file(url, destination):
    if destination.exists():
        print(f"Already downloaded: {destination.name}")
        return

    try:
        urllib.request.urlretrieve(url, destination)
        print(f"Downloaded: {destination.name}")
    except Exception as e:
        print(f"Failed: {destination.name} - {e}")


def main():
    print("Downloading ESC-50 metadata...")

    metadata_path = PROJECT_DIR / "data" / "noise" / "esc50.csv"
    metadata_path.parent.mkdir(parents=True, exist_ok=True)

    download_file(METADATA_URL, metadata_path)

    if not metadata_path.exists():
        raise RuntimeError("Could not download ESC-50 metadata.")

    with open(metadata_path, "r", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    selected_rows = [
        row for row in rows
        if row["category"] in REQUIRED_CATEGORIES
    ]

    print(f"\nSelected audio clips: {len(selected_rows)}")

    successful = 0
    failed = 0

    for row in selected_rows:
        category = row["category"]
        filename = row["filename"]

        category_dir = OUTPUT_DIR / category
        category_dir.mkdir(parents=True, exist_ok=True)

        destination = category_dir / filename
        audio_url = f"{BASE_URL}/audio/{filename}"

        if destination.exists():
            print(f"Already exists: {filename}")
            successful += 1
            continue

        try:
            urllib.request.urlretrieve(audio_url, destination)
            print(f"Downloaded: {category}/{filename}")
            successful += 1
        except Exception as e:
            print(f"Failed: {filename} - {e}")
            failed += 1

    print("\nDownload summary")
    print("----------------")
    print(f"Selected clips: {len(selected_rows)}")
    print(f"Successful: {successful}")
    print(f"Failed: {failed}")
    print(f"Output directory: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
