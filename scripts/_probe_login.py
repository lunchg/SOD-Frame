"""call openxlab's token exchange directly with a hard timeout, to see where it hangs."""
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import inspect

import openxlab
from openxlab.xlab.handler.user_token import get_token_via_api

AK = "dvzdy9bebapzpomenzjv"
SK = "2x4lzpwowqq5dbj1b2plmwmld1yag0kampbngexz"

print("=== get_token_via_api source ===")
src = inspect.getsource(get_token_via_api)
print(src[:1500])
