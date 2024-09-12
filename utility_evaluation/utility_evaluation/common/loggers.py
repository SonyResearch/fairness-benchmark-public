# ©2024 Sony AI America, Inc.
# All rights reserved.

import logging
from typing import Optional


########################################
## Colored Console output for Logging ##
########################################
class colors:
    RED = "\033[91m"
    GREEN = "\033[92m"
    YELLOW = "\033[93m"
    BLUE = "\033[96m"
    PURPLE = "\033[95m"
    WHITE = "\033[97m"
    GRAY = "\033[90m"
    RESET = "\033[0m"


class ColorFormatter(logging.Formatter):
    STRING_FORMAT = "[%(levelname)s]:%(filename)s:%(lineno)d: %(message)s"
    COLOR_FORMATS = {
        logging.DEBUG: colors.GRAY + STRING_FORMAT + colors.RESET,
        logging.INFO: colors.BLUE + STRING_FORMAT + colors.RESET,
        logging.WARNING: colors.YELLOW + STRING_FORMAT + colors.RESET,
        logging.ERROR: colors.RED + STRING_FORMAT + colors.RESET,
        logging.CRITICAL: colors.RED + STRING_FORMAT + colors.RESET,
    }

    def format(self, record):
        log_fmt = self.COLOR_FORMATS.get(record.levelno, self.STRING_FORMAT)
        formatter = logging.Formatter(log_fmt)
        return formatter.format(record)


class ColoredStreamHander(logging.StreamHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.formatter = ColorFormatter()


###########################################
## All-in-one Setup function for Logging ##
###########################################
def setup_logging(level: Optional[str | int] = "debug"):
    LOGGING_LEVELS = {
        "debug": logging.DEBUG,
        "info": logging.INFO,
        "warning": logging.WARNING,
        "error": logging.ERROR,
        "critial": logging.CRITICAL,
    }
    if isinstance(level, str):
        level = LOGGING_LEVELS.get(level.lower(), logging.DEBUG)

    logging.basicConfig(
        # format="[%(levelname)s]:%(filename)s:%(lineno)d: %(message)s",
        level=level,
        handlers=[ColoredStreamHander()],
    )
