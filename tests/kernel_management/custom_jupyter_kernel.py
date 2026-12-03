"""Jupyter test kernel that accepts JSON documents as cell source."""

import json
import os
import sys

from ipykernel.kernelapp import IPKernelApp
from ipykernel.kernelbase import Kernel


class JsonKernel(Kernel):
    implementation = "test-json"
    implementation_version = "1.0"
    language_info = {"name": "json", "mimetype": "application/json", "file_extension": ".json"}
    banner = "JSON test kernel"

    async def do_execute(
        self,
        code: str,
        silent: bool,
        store_history: bool = True,
        user_expressions: dict[str, str] | None = None,
        allow_stdin: bool = False,
        *,
        cell_meta: dict[str, object] | None = None,
        cell_id: str | None = None,
    ) -> dict[str, object]:
        formatted = json.dumps(json.loads(code), sort_keys=True)
        if not silent:
            self.send_response(self.iopub_socket, "stream", {
                "name": "stdout",
                "text": os.environ["TEST_JSON_KERNEL_PREFIX"] + formatted + "\n",
            })
        return {"status": "ok", "execution_count": self.execution_count, "payload": [], "user_expressions": {}}


if __name__ == "__main__":
    # The launcher uses -m as its own option so it cannot be mistaken for Python's -m.
    mode, language, *args = sys.argv[1:]
    if (mode, language) != ("-m", "json"):
        raise SystemExit("Expected -m json")
    IPKernelApp.launch_instance(argv=args, kernel_class=JsonKernel)
