"""Compatibility alias for attackers.world_model.wm_training; use the new module path."""
import sys
from attackers.world_model import wm_training as _implementation
if __name__ == '__main__':
    _implementation.main()
else:
    sys.modules[__name__] = _implementation
