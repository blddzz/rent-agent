from typing import Annotated

from pydantic import StringConstraints

ShortText = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=40)
]
Address = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)
]
