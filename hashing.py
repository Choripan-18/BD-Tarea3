import argparse
import hashlib
import json
import logging
from pathlib import Path
from typing import List
from sentence_transformers import SentenceTransformer


def calculoHash(text: str) -> str:
    h = hashlib.sha256()
    h.update(text.encode("utf-8"))
    return h.hexdigest()


def leerTexto(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def hacerEmbedding(text: str, model: SentenceTransformer) -> List[float]:
    vec = model.encode([text], show_progress_bar=False)
    return vec[0].tolist()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", default="DiscursosOriginales", help="Carpeta con .txt")
    p.add_argument("--model", default="paraphrase-multilingual-MiniLM-L12-v2", help="Modelo de sentence-transformers")
    args = p.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    src = Path(args.src)
    if not src.exists() or not src.is_dir():
        logging.error("La carpeta de origen no existe: %s", src)
        raise SystemExit(1)

    model = None
    if SentenceTransformer is None:
        logging.error("sentence-transformers no está instalado. Instálalo o usa --skip-embed")
        raise SystemExit(1)
    logging.info("Cargando modelo de embeddings: %s", args.model)
    model = SentenceTransformer(args.model)

    out_dir = Path("processed")
    out_dir.mkdir(exist_ok=True)

    files = sorted(src.glob("**/*.txt"))
    logging.info("Encontrados %d archivos .txt en %s", len(files), src)

    docs = []
    for file in files:
        text = leerTexto(file)
        _id = calculoHash(text)
        embedding = None
        try:
            embedding = hacerEmbedding(text, model)
        except Exception as e:
            logging.warning("Error generando embedding para %s: %s", file.name, e)
            embedding = None

        doc = {"_id": _id, "texto": text}
        if embedding is not None:
            doc["embedding"] = embedding

        docs.append(doc)

    out_file = out_dir / "discursos-final_202473019-3_202473017-7.json"
    out_file.write_text(json.dumps(docs, ensure_ascii=False, indent=2), encoding="utf-8")
    logging.info("Archivo JSON generado: %s (contiene %d documentos)", out_file, len(docs))
if __name__ == "__main__":
    main()