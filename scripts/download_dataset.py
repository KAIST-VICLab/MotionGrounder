"""Download and unpack the MotionGrounder benchmark (502 MB)."""

import argparse
import os
import shutil
import zipfile

# https://drive.google.com/file/d/1jBkU7AoOmeFdcYeSCzrK1cvcf_o0D5oK/view
FILE_ID = "1jBkU7AoOmeFdcYeSCzrK1cvcf_o0D5oK"
ARCHIVE_NAME = "MotionGrounder_dataset.zip"
ARCHIVE_ROOT = "dataset"
DATASET_DIR = "MotionGrounder-Dataset"
EXPECTED = ["frames", "masks", "videos", "prompts/caption.json", "prompts/subject.json",
            "prompts/scene.json", "metadata.json"]


def download(archive_path):
    try:
        import gdown
    except ImportError:
        raise SystemExit(
            "gdown is required to fetch the dataset from Google Drive.\n"
            "  pip install gdown\n"
            f"Or download it manually from\n"
            f"  https://drive.google.com/file/d/{FILE_ID}/view\n"
            f"and place it at {archive_path}"
        )
    gdown.download(id=FILE_ID, output=archive_path, quiet=False)


def verify(dataset_path):
    missing = [p for p in EXPECTED if not os.path.exists(os.path.join(dataset_path, p))]
    if missing:
        raise SystemExit(f"Dataset at {dataset_path} is missing: {missing}")
    videos = len(os.listdir(os.path.join(dataset_path, "frames")))
    print(f"Dataset ready at {dataset_path} ({videos} videos)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output_dir", default=".", help=f"directory to extract {DATASET_DIR}/ into")
    parser.add_argument("--keep_archive", action="store_true", help="keep the downloaded .zip")
    parser.add_argument("--force", action="store_true", help="download and extract again")
    args = parser.parse_args()

    dataset_path = os.path.join(args.output_dir, DATASET_DIR)
    archive_path = os.path.join(args.output_dir, ARCHIVE_NAME)

    if os.path.isdir(dataset_path) and not args.force:
        print(f"{dataset_path} already exists, skipping download (use --force to redo)")
        verify(dataset_path)
        return

    os.makedirs(args.output_dir, exist_ok=True)
    if os.path.exists(archive_path) and not args.force:
        print(f"Using existing archive {archive_path}")
    else:
        print(f"Downloading {ARCHIVE_NAME} (502 MB) ...")
        download(archive_path)

    print(f"Extracting into {dataset_path} ...")
    extracted = os.path.join(args.output_dir, ARCHIVE_ROOT)
    if os.path.exists(extracted):
        raise SystemExit(f"{extracted} already exists; move it away and run again")
    with zipfile.ZipFile(archive_path) as zf:
        zf.extractall(args.output_dir)
    if os.path.isdir(dataset_path):
        shutil.rmtree(dataset_path)
    os.rename(extracted, dataset_path)

    if not args.keep_archive:
        os.remove(archive_path)
        print(f"Removed {archive_path}")

    verify(dataset_path)


if __name__ == "__main__":
    main()
