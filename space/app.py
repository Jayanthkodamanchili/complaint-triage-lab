"""Front door for the Hugging Face Space: point Python at src/, then start the app."""

import sys

# Part 1: tell Python where our code lives (the src folder)
sys.path.insert(0, "src")

# Part 2: open the stadium (our 4-tab page) and start it
from complaint_triage.app import demo  # noqa: E402

demo.launch()