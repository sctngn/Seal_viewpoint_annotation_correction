# Seal viewpoint annotation correction

## Run the app locally

Download `app.py` and `viewpoint_annotation_correction.py` from GitHub and save them in the same folder. Install Python 3.12 if you need Python. Open a terminal in that folder. Run the first command once to install the packages, then use the second command each time you want to open the app.

```powershell
python -m pip install pandas numpy matplotlib Pillow scikit-learn
python app.py
```

If your terminal uses `python3`, use that command on both lines. The app opens a desktop window. If it reports a Tkinter error, run `python -m tkinter` to check that your Python installation includes a working Tcl/Tk runtime.

## Classify a dataset for manual review

1. Open **Datasets → Add a dataset → Upload files and classify**.
2. Select `seals_annotations.csv` in **Annotations CSV**, `seal_laplacian_embedding.npz` in **Embeddings NPZ**, and the `images_original` folder in **Image folder**. Give the dataset a name to distinguish it from other runs.
3. Click **Classify dataset**.
4. Use **Review dataset** to reopen the dataset and **Export corrected CSV** to save your manual corrections to a file. The app creates a `datasets/` folder beside `app.py` for classification results and corrections. It reads images directly from the folder you chose, so keep that folder in the same location to resume your work later.

The CSV needs `annotation_uuid`, `viewpoint`, and `path` columns. Set each `path` to the corresponding file in `images_original/`, such as `images_original/seal.png`. Add `bbox` as `[x, y, width, height]` to show bounding boxes and `identity` to show the seal identifier. The NPZ needs a numeric `embedding` array with one row per UUID and an `annotation_uuids` array in the same row order. Classification uses labeled annotations whose UUIDs appear in both files. It needs at least two matching annotations for each of at least two viewpoint labels.

## Review and correct annotations


1. In the **Controls** panel on the right, use **Prev** and **Next** to browse the queue, or choose an annotation by UUID from the dropdown. A check mark identifies an annotation you have already reviewed.
2. Compare the photo with the bold **Original label** and, when available, **KNN predicted** viewpoint. Under **Select the correct label**, click the viewpoint you see in the photo. Click the original viewpoint if it is already correct. Each click saves your choice locally and advances to the next unreviewed annotation when one is available.
3. For a viewpoint between left and right, move the **Left/Right ratio** slider and click **Save soft label**. The displayed value is the right-hand share: 0.00 means fully left, 0.50 means equal parts, and 1.00 means fully right.
4. To revise a saved decision, select its UUID and choose the replacement label. Use **Export corrected CSV** to save a copy of your decisions. In a short window, use the scrollbar on the right edge of **Controls** to reach the export button.

