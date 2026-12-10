"""Small filesystem helpers shared by the independent dataset converters."""

from pathlib import Path


def prepare_output(input_dir: str | Path, output_dir: str | Path) -> Path:
    """Create a new destination outside the input tree; never reuse an existing run.

    Converters read the input tree and write only below the returned directory.
    Resolved paths also reject an output symlink pointing back into the input.
    """
    source = Path(input_dir).expanduser().resolve()
    destination = Path(output_dir).expanduser().resolve()
    if not source.is_dir():
        raise FileNotFoundError(f"Input directory not found: {source}")
    if destination == source or destination.is_relative_to(source) or source.is_relative_to(destination):
        raise ValueError("output_dir must be outside the input tree and cannot contain it")
    if destination.exists():
        raise FileExistsError(f"Output directory already exists: {destination}. Choose a new path.")
    destination.mkdir(parents=True, exist_ok=False)
    return destination
