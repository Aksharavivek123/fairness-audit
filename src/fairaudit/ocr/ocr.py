"""Image preprocessing + OCR with confidence. Needs the `tesseract` binary (apt-get install tesseract-ocr)."""
import shutil
import numpy as np


def available():
    return shutil.which("tesseract") is not None


def preprocess(img):
    """BGR/gray ndarray -> cleaned grayscale: grayscale, denoise, deskew, adaptive threshold."""
    import cv2
    g = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    g = cv2.fastNlMeansDenoising(g, None, 10, 7, 21)
    th = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    coords = np.column_stack(np.where(th > 0))
    if len(coords) > 50:
        angle = cv2.minAreaRect(coords)[-1]
        angle = -(90 + angle) if angle < -45 else -angle
        if abs(angle) > 0.3 and abs(angle) < 15:
            h, w = g.shape
            M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
            g = cv2.warpAffine(g, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 15)


def ocr_image(img, lang="eng"):
    """Returns (text, mean_word_confidence 0-100)."""
    import pytesseract
    from pytesseract import Output
    d = pytesseract.image_to_data(preprocess(img), lang=lang, output_type=Output.DICT)
    words, confs = [], []
    for t, c in zip(d["text"], d["conf"]):
        if t.strip() and float(c) >= 0:
            words.append(t)
            confs.append(float(c))
    return " ".join(words), (float(np.mean(confs)) if confs else 0.0)


def read_any(path_or_bytes, filename="file"):
    """Text from .txt / .pdf (text layer, else OCR of pages) / image. Returns (text, ocr_conf or None)."""
    import io
    name = filename.lower()
    data = path_or_bytes if isinstance(path_or_bytes, (bytes, bytearray)) else open(path_or_bytes, "rb").read()
    if name.endswith(".txt"):
        return data.decode("utf-8", "ignore"), None
    if name.endswith(".pdf"):
        import pdfplumber
        with pdfplumber.open(io.BytesIO(data)) as pdf:
            txt = "\n".join((p.extract_text() or "") for p in pdf.pages)
            if len(txt.strip()) > 50:
                return txt, None
            texts, confs = [], []
            for p in pdf.pages:
                im = np.array(p.to_image(resolution=200).original.convert("L"))
                t, c = ocr_image(im)
                texts.append(t); confs.append(c)
            return "\n".join(texts), float(np.mean(confs)) if confs else 0.0
    import cv2
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("unsupported file")
    return ocr_image(img)
