"""Where SecureEye keeps its data: photos, face database, models, logs and snapshots."""
import os
from pathlib import Path

# Set SECUREEYE_HOME to use another folder.
BASE = Path(os.environ.get("SECUREEYE_HOME") or Path.home() / "Desktop" / "FaceSystem")
