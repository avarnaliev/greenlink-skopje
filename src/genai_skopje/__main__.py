import os
import sys

from genai_skopje.cli import main
from genai_skopje.config import DEFAULT_CONFIG_FILE

raise SystemExit(main(sys.argv[1:], os.environ, DEFAULT_CONFIG_FILE, sys.stdout))
