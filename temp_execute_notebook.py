import asyncio
import pathlib

import nbformat
from nbclient import NotebookClient

if hasattr(asyncio, "WindowsSelectorEventLoopPolicy"):
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

nb_path = pathlib.Path("Egyptian_Money_Classifier_CNN.ipynb")
out_path = pathlib.Path("Egyptian_Money_Classifier_CNN.executed.ipynb")

nb = nbformat.read(nb_path.open(encoding="utf-8"), as_version=4)
client = NotebookClient(nb, timeout=3600, kernel_name="python3")
client.execute()

nbformat.write(nb, out_path.open("w", encoding="utf-8"))
print("EXECUTED_NOTEBOOK_CELLS", len(nb.cells))
print("SAVED_TO", out_path)
