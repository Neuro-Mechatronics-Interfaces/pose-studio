"""Compatibility alias for pose_studio.gap_motion."""
import sys
from pose_studio import gap_motion as _implementation

sys.modules[__name__] = _implementation
