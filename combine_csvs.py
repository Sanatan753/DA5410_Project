"""Combine all CSV files from the organized_fruit_csvs subfolders into one CSV."""

from pathlib import Path


def combine_csvs(
    input_dir: Path = Path("organized_fruit_csvs"),
    output_file: Path = Path("combined_fruits.csv"),
    folders: tuple[str, ...] = ("Guava", "Mango", "reference"),
) -> tuple[int, int]:
    """Read all CSV files from the given subfolders and stack their rows into one CSV.

    Writes the header once from the first file, then appends the remaining rows
    from every CSV file verbatim without modifying formatting.

    Returns:
        A tuple of (files_processed, data_rows_written).
    """
    csv_files: list[Path] = []
    for folder in folders:
        folder_path = input_dir / folder
        if folder_path.is_dir():
            csv_files.extend(sorted(folder_path.glob("*.csv")))

    if not csv_files:
        raise FileNotFoundError(f"No CSV files found under {input_dir.resolve()}")

    files_processed = 0
    rows_written = 0
    header_written = False

    with output_file.open("w", encoding="utf-8", newline="") as out_f:
        for csv_path in csv_files:
            with csv_path.open("r", encoding="utf-8", newline="") as in_f:
                lines = in_f.readlines()

            if not lines:
                continue

            if not header_written:
                out_f.writelines(lines)
                header_written = True
                rows_written += len(lines) - 1
            else:
                # Skip the header line for subsequent files
                data_lines = lines[1:]
                out_f.writelines(data_lines)
                rows_written += len(data_lines)

            files_processed += 1

    return files_processed, rows_written


if __name__ == "__main__":
    base_dir = Path(__file__).resolve().parent
    input_directory = base_dir / "organized_fruit_csvs"
    output_csv = base_dir / "combined_fruits.csv"

    total_files, total_rows = combine_csvs(input_directory, output_csv)
    print(f"Combined {total_files} CSV files ({total_rows} data rows) into {output_csv}")
