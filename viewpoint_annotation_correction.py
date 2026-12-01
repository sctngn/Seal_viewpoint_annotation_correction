"""Viewpoint classification, dataset storage, and review data."""

from argparse import ArgumentParser
from contextlib import contextmanager
from datetime import datetime
from hashlib import file_digest, sha256
from os import getenv
from os.path import normcase
from pathlib import Path, PurePosixPath, PureWindowsPath
from shutil import copyfile, copyfileobj, rmtree
from tempfile import NamedTemporaryFile
from threading import Lock
from uuid import uuid4
from zipfile import BadZipFile, Path as ZipPath, ZipFile

import numpy as np
import pandas as pd
from PIL import Image


ANNOTATIONS = ("metadata/seals_annotations.csv", "seals_annotations.csv", "annotations.csv")
ANOMALIES = ("anomalies.csv",)
EMBEDDINGS = (
    "viewpoint_embeddings/seal_laplacian_embedding.npz",
    "seal_laplacian_embedding.npz",
)
LABELS = ("labels.txt",)
UUID = "annotation_uuid"
COORDINATES = ["embedding_0", "embedding_1"]
APP_DIR = Path(__file__).resolve().parent
DATASETS_DIR = APP_DIR / "datasets"
CORRECTED_CSV = "corrected_annotations.csv"
IMAGE_ROOT_FILE = "image_root.txt"
CORRECTION_COLUMNS = [UUID, "original_viewpoint", "pred_viewpoint", "corrected_viewpoint",
                      "timestamp", "corrected_viewpoint_soft"]
DATA_ERRORS = (ValueError, OSError, BadZipFile, RuntimeError, EOFError)
CORRECTION_LOCK = Lock()


# Viewpoint classification

K_NEIGHBORS = 11
MAX_CV_SPLITS = 10
SUSPICION_PERCENTILE = 80


def score_viewpoints(annotations, embeddings):
    if "viewpoint" not in annotations:
        raise ValueError("The annotations CSV needs a viewpoint column with the existing labels.")
    # Keep the embedding order so cross-validation matches the standalone workflow.
    metadata = annotations.drop(columns=embeddings.columns, errors="ignore")
    scored = embeddings.join(metadata, how="inner")
    viewpoints = scored["viewpoint"].astype("string").str.strip()
    scored = scored.loc[viewpoints.notna() & viewpoints.ne("")].copy()
    scored["viewpoint"] = viewpoints.reindex(scored.index)
    counts = scored["viewpoint"].value_counts()
    if len(counts) < 2 or counts.min() < 2:
        raise ValueError(
            "Classification needs at least two viewpoint labels with at least two matching "
            "annotation UUIDs per label. Check the CSV labels and the NPZ annotation_uuids."
        )

    features = scored[embeddings.columns].to_numpy()
    if features.dtype.kind not in "iuf" or not np.isfinite(features).all():
        raise ValueError("Embedding coordinates must be finite numbers for all labeled annotations.")

    try:
        from sklearn.model_selection import StratifiedKFold, cross_val_predict
        from sklearn.neighbors import KNeighborsClassifier
        from sklearn.preprocessing import LabelEncoder
    except ModuleNotFoundError as error:
        raise RuntimeError("The classifier needs scikit-learn. Install the project dependencies and restart the app.") from error

    encoder = LabelEncoder()
    encoded = encoder.fit_transform(scored["viewpoint"])
    cv = StratifiedKFold(n_splits=min(MAX_CV_SPLITS, counts.min()), shuffle=True, random_state=1)
    folds = list(cv.split(features, encoded))
    neighbors = min(K_NEIGHBORS, min(len(train) for train, _ in folds))
    knn = KNeighborsClassifier(neighbors, metric="euclidean", weights="distance")
    probabilities = cross_val_predict(knn, features, encoded, cv=folds, method="predict_proba")
    predictions = probabilities.argmax(axis=1)
    rows = np.arange(len(scored))
    scored["pred_viewpoint"] = encoder.inverse_transform(predictions)
    scored["suspicion_score"] = probabilities[rows, predictions] - probabilities[rows, encoded]
    return scored, encoder.classes_.tolist()


def flagged_anomalies(scored):
    disagreements = scored.loc[scored["viewpoint"] != scored["pred_viewpoint"]]
    threshold = disagreements["suspicion_score"].quantile(SUSPICION_PERCENTILE / 100) if len(disagreements) else 0.0
    flagged = disagreements.loc[disagreements["suspicion_score"] >= threshold]
    return flagged.sort_values("suspicion_score", ascending=False), threshold


# Dataset files and persistence

def first_file(root, paths):
    for path in paths:
        candidate = root.joinpath(*path.split("/"))
        if candidate.is_file():
            return candidate
    return None


@contextmanager
def dataset_root(source):
    if source.is_dir():
        yield source
        return

    with ZipFile(source) as archive:
        if all(entry.is_dir() for entry in archive.infolist()):
            raise ValueError("The ZIP contains no files. Include the annotation CSV and image files inside it.")
        root = ZipPath(archive)
        if first_file(root, ANNOTATIONS + ANOMALIES):
            yield root
            return

        candidates = [child for child in root.iterdir()
                      if child.is_dir() and first_file(child, ANNOTATIONS + ANOMALIES)]
        if len(candidates) != 1:
            raise ValueError(
                "Include annotations.csv, seals_annotations.csv, metadata/seals_annotations.csv, "
                "or anomalies.csv at the ZIP root or inside a single top-level dataset folder."
            )
        yield candidates[0]


def read_table(path):
    with path.open("rb") as stream:
        table = pd.read_csv(stream, dtype={UUID: str})
    if UUID not in table or table[UUID].isna().any() or table[UUID].str.strip().eq("").any():
        raise ValueError(f"{path.name} must have a nonempty {UUID} for every row.")
    if table[UUID].duplicated().any():
        raise ValueError(f"{path.name} contains duplicate {UUID} values.")
    return table.set_index(UUID)


def read_embeddings(path, dimensions=2):
    with path.open("rb") as stream:
        data = np.load(stream, allow_pickle=False)
        if not isinstance(data, np.lib.npyio.NpzFile):
            raise ValueError(f"{path.name} must be an NPZ archive.")
        with data:
            if not {"embedding", "annotation_uuids"}.issubset(data.files):
                raise ValueError(f"{path.name} needs embedding and annotation_uuids arrays.")
            embedding = data["embedding"]
            uuids = data["annotation_uuids"].astype(str)
    if (embedding.ndim != 2 or embedding.shape[1] < 2
            or uuids.ndim != 1 or len(embedding) != len(uuids)):
        raise ValueError(f"{path.name} needs at least two coordinates per annotation UUID.")
    embedding = embedding[:, :dimensions]
    columns = [f"embedding_{index}" for index in range(embedding.shape[1])]
    coordinates = pd.DataFrame(embedding, index=pd.Index(uuids, name=UUID), columns=columns)
    if coordinates.index.has_duplicates:
        raise ValueError(f"{path.name} contains duplicate annotation UUIDs.")
    return coordinates


def relative_image_parts(value):
    path = PurePosixPath(str(value).replace("\\", "/"))
    if path.is_absolute() or PureWindowsPath(str(value)).drive or ".." in path.parts:
        raise ValueError("Image paths in uploaded CSVs must be relative to the dataset.")
    return path.parts


def read_review_data(source):
    with dataset_root(source) as root:
        annotations_file = first_file(root, ANNOTATIONS)
        anomalies_file = first_file(root, ANOMALIES)
        if annotations_file is None and anomalies_file is None:
            raise ValueError("No annotations or anomalies CSV was found.")

        annotations = read_table(annotations_file) if annotations_file else None
        anomalies = read_table(anomalies_file) if anomalies_file else None
        review = anomalies if anomalies is not None else annotations
        data = annotations if annotations is not None else anomalies
        if annotations is not None and anomalies is not None:
            data = annotations.combine_first(anomalies)
        if "path" not in data:
            raise ValueError("The CSV needs a path column with the image path for each annotation.")
        if isinstance(root, ZipPath):
            for path in data["path"].dropna().unique():
                relative_image_parts(path)

        embeddings_file = first_file(root, EMBEDDINGS)
        if embeddings_file:
            coordinates = read_embeddings(embeddings_file).reindex(data.index)
            data = data.assign(**coordinates.combine_first(data.reindex(columns=COORDINATES)))
        for column in COORDINATES:
            if column in data:
                data[column] = pd.to_numeric(data[column], errors="coerce").replace([np.inf, -np.inf], np.nan)

        label_file = first_file(root, LABELS)
        labels = []
        if label_file:
            lines = label_file.read_text(encoding="utf-8-sig").splitlines()
            labels = list(dict.fromkeys(line.strip() for line in lines if line.strip()))
        if not labels:
            observed = {str(value) for column in ("viewpoint", "pred_viewpoint") if column in data
                        for value in data[column].dropna() if str(value).strip()}
            labels = ["left", "right"] if observed <= {"left", "right"} else sorted(observed)

    return data, review, labels, "anomalies" if anomalies is not None else "annotations"


def read_image(source, value):
    if not isinstance(value, str) or not value.strip():
        raise FileNotFoundError("No image path is listed for this annotation.")
    with dataset_root(source) as root:
        if isinstance(root, Path) and (root / IMAGE_ROOT_FILE).is_file():
            image_root = Path((root / IMAGE_ROOT_FILE).read_text(encoding="utf-8"))
            path = image_in_folder(image_root, value)
        elif isinstance(root, Path) and Path(value).is_absolute():
            path = Path(value)
        else:
            parts = relative_image_parts(value)
            path = root.joinpath(*parts)
            if not path.is_file():
                path = root.joinpath("miewid__norppa", *parts)
        with path.open("rb") as stream, Image.open(stream) as image:
            return image.convert("RGB")


def saved_datasets(storage, *, on_error=None):
    try:
        folders = list(storage.iterdir())
    except FileNotFoundError:
        return []
    except OSError as error:
        if on_error is not None:
            on_error(error)
        return []

    entries = []
    for folder in folders:
        if folder.name.startswith("."):
            continue
        try:
            if not any((folder / marker).is_file() for marker in ("dataset.zip", "source.txt", IMAGE_ROOT_FILE)):
                continue
            name_file = folder / "name.txt"
            name = name_file.read_text(encoding="utf-8")
            entries.append((name_file.stat().st_mtime_ns, folder, name))
        except FileNotFoundError:
            continue
        except (OSError, UnicodeError) as error:
            if on_error is not None:
                on_error(error)
    entries.sort(key=lambda entry: entry[0], reverse=True)
    return [(folder, name) for _, folder, name in entries]


def registered_source(folder):
    if (folder / IMAGE_ROOT_FILE).is_file():
        return folder
    reference = folder / "source.txt"
    if not reference.is_file():
        return folder / "dataset.zip"
    source = Path(reference.read_text(encoding="utf-8"))
    if not source.is_dir():
        raise FileNotFoundError(f"The registered dataset folder is unavailable: {source}")
    return source


@contextmanager
def stage_dataset(destination, name):
    destination.parent.mkdir(parents=True, exist_ok=True)
    parent = destination.parent.resolve()
    destination = parent / destination.name
    staged = parent / f".import-{uuid4().hex}"
    # The published directory keeps its ACL after a rename on Windows.
    staged.mkdir()
    try:
        yield staged
        (staged / "name.txt").write_text(name, encoding="utf-8")
        try:
            staged.rename(destination)
        except OSError:
            if not destination.is_dir():
                raise
    finally:
        if staged.exists() and staged.resolve().parent == parent:
            rmtree(staged)


def save_dataset(storage, archive_path):
    with archive_path.open("rb") as stream:
        dataset_id = file_digest(stream, "sha256").hexdigest()
    destination = storage / dataset_id
    if destination.is_dir():
        return destination

    with stage_dataset(destination, archive_path.stem or "Imported dataset") as staged:
        archive = staged / "dataset.zip"
        with archive_path.open("rb") as source, archive.open("wb") as stream:
            copyfileobj(source, stream)
        read_review_data(archive)
    return destination


def uploaded_image_name(value):
    parts = relative_image_parts(value)
    if not parts or parts == ("images_original",):
        raise ValueError("Every image path must include a filename.")
    if parts[0] != "images_original":
        parts = ("images_original", *parts)
    return PurePosixPath(*parts).as_posix()


def image_in_folder(image_root, value):
    parts = PurePosixPath(uploaded_image_name(value)).parts[1:]
    image = image_root.joinpath(*parts).resolve()
    if not image.is_relative_to(image_root):
        raise ValueError(f"The CSV image path leads outside the selected folder: {value}")
    return image


def save_classified_dataset(storage, name, annotations_path, embeddings_path, image_root):
    image_root = image_root.resolve(strict=True)
    if not image_root.is_dir():
        raise ValueError("Choose a folder containing the dataset images.")
    annotations = read_table(annotations_path)
    if "path" not in annotations or annotations["path"].isna().any():
        raise ValueError("Every annotation needs a path to its image in the selected folder.")
    annotations["path"] = annotations["path"].map(uploaded_image_name)
    missing = sorted(path for path in annotations["path"].unique()
                     if not image_in_folder(image_root, path).is_file())
    if missing:
        raise ValueError(f"The image folder is missing {len(missing)} referenced files, including {missing[0]}.")

    destination = storage / uuid4().hex
    with stage_dataset(destination, name.strip() or annotations_path.stem) as staged:
        embeddings_copy = staged / "seal_laplacian_embedding.npz"
        copyfile(embeddings_path, embeddings_copy)
        scored, labels = score_viewpoints(annotations, read_embeddings(embeddings_copy, dimensions=None))
        flagged, _ = flagged_anomalies(scored)
        annotations.to_csv(staged / "seals_annotations.csv")
        flagged.to_csv(staged / "anomalies.csv")
        (staged / "labels.txt").write_text("\n".join(labels) + "\n", encoding="utf-8")
        (staged / IMAGE_ROOT_FILE).write_text(str(image_root), encoding="utf-8")
    return destination, len(scored), len(flagged)


def register_directory(storage, source, name):
    source = source.expanduser().resolve(strict=True)
    if not source.is_dir():
        raise ValueError("Choose the directory containing the dataset files.")
    dataset_id = sha256(normcase(str(source)).encode("utf-8")).hexdigest()
    destination = storage / f"local-{dataset_id}"
    if destination.is_dir():
        return destination

    read_review_data(source)
    with stage_dataset(destination, name or source.name) as staged:
        (staged / "source.txt").write_text(str(source), encoding="utf-8")
        corrections = source / CORRECTED_CSV
        if corrections.is_file():
            copyfile(corrections, staged / CORRECTED_CSV)
    return destination


# Saved corrections and review order

def load_corrected(path):
    try:
        corrected = pd.read_csv(path, dtype={UUID: str})
    except (FileNotFoundError, pd.errors.EmptyDataError):
        return pd.DataFrame(columns=CORRECTION_COLUMNS)
    columns = list(dict.fromkeys(CORRECTION_COLUMNS + corrected.columns.tolist()))
    return corrected.reindex(columns=columns)


def save_correction(path, annotation_uuid, original, predicted, corrected, soft=""):
    with CORRECTION_LOCK:
        previous = load_corrected(path)
        previous = previous.loc[previous[UUID] != annotation_uuid]
        row = pd.DataFrame([{
            UUID: annotation_uuid,
            "original_viewpoint": original,
            "pred_viewpoint": predicted,
            "corrected_viewpoint": corrected,
            "timestamp": datetime.now().astimezone().strftime("%d-%m-%Y %H:%M:%S GMT%z"),
            "corrected_viewpoint_soft": soft,
        }])
        updated = pd.concat([previous, row], ignore_index=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as file:
            temporary = Path(file.name)
        try:
            updated.to_csv(temporary, index=False)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    return set(updated[UUID])


def get_next_unreviewed(uuid_list, corrected_uuids, current_uuid):
    start = uuid_list.index(current_uuid) + 1
    return next((uuid for uuid in uuid_list[start:] + uuid_list[:start]
                 if uuid not in corrected_uuids), current_uuid)


def classify_directory(directory):
    from sklearn.metrics import classification_report

    annotations = first_file(directory, ANNOTATIONS)
    embeddings = first_file(directory, EMBEDDINGS)
    if annotations is None or embeddings is None:
        raise SystemExit("The current directory needs the annotations CSV and embeddings NPZ.")
    scored, labels = score_viewpoints(read_table(annotations), read_embeddings(embeddings, dimensions=None))
    flagged, threshold = flagged_anomalies(scored)
    print(classification_report(scored["viewpoint"], scored["pred_viewpoint"], labels=labels, zero_division=0))
    print(f"High-confidence anomalies (score >= {threshold:.3f}): {len(flagged)} / {len(scored)}")
    flagged.to_csv(directory / "anomalies.csv")
    (directory / "labels.txt").write_text("\n".join(labels) + "\n", encoding="utf-8")


def dataset_storage():
    return Path(getenv("SEAL_DATASETS_DIR", str(DATASETS_DIR))).expanduser().resolve()


def main():
    parser = ArgumentParser(description="Classify viewpoint annotations or register a prepared dataset.")
    commands = parser.add_subparsers(dest="command")
    register = commands.add_parser("register-folder", help="Register a dataset already on disk")
    register.add_argument("directory", type=Path, help="Folder containing the metadata and images")
    register.add_argument("--name", help="Name to show in Review dataset")
    args = parser.parse_args()
    if args.command != "register-folder":
        classify_directory(Path.cwd())
        return

    try:
        registered = register_directory(dataset_storage(), args.directory, args.name)
        name = (registered / "name.txt").read_text(encoding="utf-8")
    except DATA_ERRORS as error:
        parser.exit(1, f"Could not register dataset. {error}\n")
    print(f"Registered {name}.")


if __name__ == "__main__":
    main()
