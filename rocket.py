"""Compatibility entry point. Preferred: python -m backend.cli."""
from pathlib import Path
import sys
from backend.cli import main

if __name__ == '__main__':
    # Keep previously supplied model commands working after the folder move.
    if '--model' in sys.argv:
        position = sys.argv.index('--model') + 1
        if position < len(sys.argv):
            old = Path(sys.argv[position])
            relocated = Path('model') / old
            if not old.exists() and old.parts and old.parts[0] == 'runs' and relocated.exists():
                sys.argv[position] = str(relocated)
    main()
