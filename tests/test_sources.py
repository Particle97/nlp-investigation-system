import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from check_sources import check

def test_sources_complete():
    """Passes on a fresh clone (gitignored 'Restrictive' files may be absent) and after fetching."""
    rows, formats, errs = check()
    assert not errs, errs
    assert len(formats) >= 3
    assert 25 <= len(rows) <= 40
