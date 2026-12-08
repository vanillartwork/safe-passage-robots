# Labelled photographs

The 30 photographs come from COCO train2017. `labels.txt` contains the team's STOP or GO decision for each filename stem. The [source manifest](sources.csv) lists the COCO download, Flickr photo page, license recorded in the official COCO annotations and SHA-256 digest of each original JPEG. Photo rights belong to the individual photographers. Consult the linked photo and license for attribution and reuse. [COCO terms of use](https://cocodataset.org/#termsofuse)

To restore the exact images locally, run the following Python code from the repository root:

```python
import csv
import hashlib
from pathlib import Path
from urllib.request import urlopen

folder = Path("final_test")
with (folder / "sources.csv").open(newline="") as manifest:
    for row in csv.DictReader(manifest):
        with urlopen(row["download_url"], timeout=30) as response:
            image = response.read()
        if hashlib.sha256(image).hexdigest() != row["sha256"]:
            raise ValueError(f"Checksum mismatch for {row['filename']}")
        (folder / row["filename"]).write_bytes(image)
```

The [fusion results](../results/fused/) report how each branch performed against these labels.
