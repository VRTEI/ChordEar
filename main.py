import sys

if '--selftest' in sys.argv:
    from chordear.selftest import main as _selftest
    sys.exit(_selftest())

from chordear.ui import run

if __name__ == '__main__':
    run()
