"""Verify repository data and code against the published SHA-256 manifest."""
from hashlib import sha256
from pathlib import Path

root = Path(__file__).resolve().parent
rows = (root / "SHA256SUMS.txt").read_text().splitlines()
for row in rows:
    expected, name = row.split("  ", 1)
    actual = sha256((root / name).read_bytes()).hexdigest()
    if actual != expected:
        raise SystemExit(f"Checksum mismatch: {name}")
print(f"Verified {len(rows)} files.")
