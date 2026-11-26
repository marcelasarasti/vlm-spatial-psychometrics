"""Query open-weight VLMs about the spatial relation in each scene.

For every scene the script asks binary questions and records, from a single
forward pass, the probability of answering "yes" (read from the logits of the
first answer token) and the greedy (top-1) answer.

Question types
    positive    : "right of" (horizontal) / "above" (vertical)
    negative    : "left of"  (horizontal) / "below" (vertical)
    recog_target, recog_ref : "Is there a <object> in the image?"
    recog_absent, recog_colorswap, recog_shapeswap : objects that are NOT in the image
        (a colour/shape absent from the scene, or the attributes of the two objects swapped);
        with --controls, so that recognition is measured with balanced positives and negatives
Conditions
    image   : the question is asked together with the scene
    blind   : the same spatial question without any image (language-prior control)
    uniform : the same spatial question with a uniform image of the same size and background
              (visual input without spatial content; with --controls)
    para    : an equivalent natural-language paraphrase (with --paraphrase-levels)
    geom    : a wording that defines the relation explicitly through the object centres
              in image coordinates (geometric-definition control; with --paraphrase-levels)

Usage:
    python src/run_vlm.py --scenes data/scenes --model Qwen/Qwen2.5-VL-3B-Instruct --out results/qwen25vl3b.csv
    python src/run_vlm.py --scenes data/scenes --mock --out results/mock.csv   # pipeline test, no GPU
    # held-out set with all controls
    python src/run_vlm.py --scenes data/conf --model Qwen/Qwen2.5-VL-3B-Instruct --controls \
        --paraphrase-levels 0.035 0.105 0.35 --out results/conf_qwen25vl3b.csv
"""

import argparse
import csv
import math
import os
import random

import pandas as pd

SUFFIX = " Answer with yes or no."
FRAME = "From the viewer's point of view, "

YES_WORDS = ["yes", "Yes", "YES", " yes", " Yes"]
NO_WORDS = ["no", "No", "NO", " no", " No"]
# Spanish: same wording as the human study (src/build_human_study.py), answers "sí" / "no"
YES_WORDS_ES = ["sí", "Sí", "SÍ", " sí", " Sí", "si", "Si"]
NO_WORDS_ES = NO_WORDS
COLOR_ES = {"red": "rojo", "blue": "azul", "green": "verde", "orange": "naranja", "purple": "morado", "yellow": "amarillo"}
SHAPE_ES = {"circle": "círculo", "square": "cuadrado", "triangle": "triángulo"}
ES = {("horizontal", "positive"): "a la derecha del", ("horizontal", "negative"): "a la izquierda del",
      ("vertical", "positive"): "arriba del", ("vertical", "negative"): "abajo del"}


def es_name(obj):
    color, shape = obj.split()
    return f"{SHAPE_ES[shape]} {COLOR_ES[color]}"


def spanish_questions(row):
    t, r = es_name(row["target"]), es_name(row["reference"])
    return {q: f"Desde el punto de vista del observador, ¿el {t} está {ES[(row['axis'], q)]} {r}? Responde con sí o no."
            for q in ("positive", "negative")}


COLORS = ["red", "blue", "green", "orange", "purple", "yellow"]
SHAPES = ["circle", "square", "triangle"]

PARA = {  # natural-language paraphrase
    ("horizontal", "positive"): "Looking at the picture, is the {t} on the right-hand side of the {r}?",
    ("horizontal", "negative"): "Looking at the picture, is the {t} on the left-hand side of the {r}?",
    ("vertical", "positive"): "Looking at the picture, is the {t} higher up than the {r}?",
    ("vertical", "negative"): "Looking at the picture, is the {t} lower down than the {r}?",
}
GEOM = {  # explicit geometric definition (centres, image frame)
    ("horizontal", "positive"): "Consider the centres of the two shapes. Is the centre of the {t} further to the right in the image than the centre of the {r}?",
    ("horizontal", "negative"): "Consider the centres of the two shapes. Is the centre of the {t} further to the left in the image than the centre of the {r}?",
    ("vertical", "positive"): "Consider the centres of the two shapes. Is the centre of the {t} higher in the image (closer to the top edge) than the centre of the {r}?",
    ("vertical", "negative"): "Consider the centres of the two shapes. Is the centre of the {t} lower in the image (closer to the bottom edge) than the centre of the {r}?",
}


def templated_questions(row, table):
    return {q: table[(row["axis"], q)].format(t=row["target"], r=row["reference"]) + SUFFIX
            for q in ("positive", "negative")}


def recognition_questions(row):
    """Balanced recognition check: two present objects and up to three absent ones."""
    tc, ts = row["target"].split()
    rc, rs = row["reference"].split()
    present = {(tc, ts), (rc, rs)}
    absent_color = next(c for c in COLORS if c not in (tc, rc))
    cands = {"recog_target": (tc, ts, "yes"), "recog_ref": (rc, rs, "yes"),
             "recog_absent": (absent_color, ts, "no"),
             "recog_colorswap": (rc, ts, "no"), "recog_shapeswap": (tc, rs, "no")}
    out = {}
    for q, (c, sh, gt) in cands.items():
        if gt == "no" and (c, sh) in present:  # swap equals a real object (same shapes): skip
            continue
        out[q] = (f"Is there a {c} {sh} in the image?{SUFFIX}", gt)
    return out


def uniform_image(scene_dir, row):
    """Uniform image with the same size and background colour as the scene."""
    from PIL import Image
    path = os.path.join(scene_dir, "images", f"uniform_{row['background']}_{int(row['image_size'])}.png")
    if not os.path.exists(path):
        bg = {"white": (255, 255, 255), "lightgray": (225, 225, 225)}[row["background"]]
        Image.new("RGB", (int(row["image_size"]),) * 2, bg).save(path)
    return path


def spatial_questions(row):
    t, r = f"the {row['target']}", f"the {row['reference']}"
    if row["axis"] == "horizontal":
        pos = f"{FRAME}is {t} to the right of {r}?{SUFFIX}"
        neg = f"{FRAME}is {t} to the left of {r}?{SUFFIX}"
    else:
        pos = f"{FRAME}is {t} above {r}?{SUFFIX}"
        neg = f"{FRAME}is {t} below {r}?{SUFFIX}"
    return {"positive": pos, "negative": neg}


def ground_truth(row, qtype):
    if qtype.startswith("recog"):
        return "yes"
    if row["ambiguous"]:
        return "ambiguous"
    positive_true = row["d"] > 0
    if qtype == "positive":
        return "yes" if positive_true else "no"
    return "no" if positive_true else "yes"


class HFModel:
    """Thin wrapper around a Hugging Face image-text-to-text model."""

    def __init__(self, name, dtype="bfloat16", device=None, quant4=False, lang="en"):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        torch_dtype = getattr(torch, dtype) if self.device == "cuda" else torch.float32
        self.processor = AutoProcessor.from_pretrained(name)
        if quant4:  # e.g. a 7B model on a 16 GB T4
            from transformers import BitsAndBytesConfig
            qcfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16,
                                      bnb_4bit_quant_type="nf4")
            self.model = AutoModelForImageTextToText.from_pretrained(
                name, quantization_config=qcfg, device_map="auto").eval()
            self.device = self.model.device
        else:
            self.model = AutoModelForImageTextToText.from_pretrained(
                name, dtype=torch_dtype).to(self.device).eval()
        cfg = self.model.config
        self.image_token_id = getattr(cfg, "image_token_id", None) or getattr(cfg, "image_token_index", None)
        tok = self.processor.tokenizer
        self.tokenizer = tok
        yes_words, no_words = (YES_WORDS_ES, NO_WORDS_ES) if lang == "es" else (YES_WORDS, NO_WORDS)
        self.yes_ids = sorted({tok.encode(w, add_special_tokens=False)[0] for w in yes_words})
        self.no_ids = sorted({tok.encode(w, add_special_tokens=False)[0] for w in no_words})
        clash = set(self.yes_ids) & set(self.no_ids)
        assert not clash, f"yes/no first tokens overlap: {clash}"
        print("yes tokens:", [tok.decode([i]) for i in self.yes_ids], "| no tokens:", [tok.decode([i]) for i in self.no_ids])

    def score(self, question, image_path=None):
        content = []
        if image_path is not None:
            content.append({"type": "image", "image": image_path})
        content.append({"type": "text", "text": question})
        messages = [{"role": "user", "content": content}]
        inputs = self.processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
        ).to(self.device)
        ids = inputs["input_ids"][0]
        n_vis = int((ids == self.image_token_id).sum()) if self.image_token_id is not None else -1
        with self.torch.no_grad():
            logits = self.model(**inputs).logits[0, -1].float()
        logp = self.torch.log_softmax(logits, dim=-1)
        lyes = self.torch.logsumexp(logp[self.yes_ids], 0).item()
        lno = self.torch.logsumexp(logp[self.no_ids], 0).item()
        p_yes = 1.0 / (1.0 + math.exp(lno - lyes))
        top_id = int(logits.argmax())
        if top_id in self.yes_ids:
            answer = "yes"
        elif top_id in self.no_ids:
            answer = "no"
        else:
            answer = "invalid"
        top_token = self.tokenizer.decode([top_id])
        return {"p_yes": p_yes, "logit_margin": lyes - lno, "answer": answer, "top_token": top_token,
                "mass_yes_no": math.exp(lyes) + math.exp(lno),
                "n_visual_tokens": n_vis, "n_input_tokens": int(ids.shape[0])}


class MockModel:
    """Fake model used only to test the pipeline without a GPU."""

    def __init__(self, bias=0.03, slope=25.0, lapse=0.05, seed=0):
        self.rng = random.Random(seed)
        self.bias, self.slope, self.lapse = bias, slope, lapse

    def score(self, question, image_path=None, row=None, qtype=None):
        if qtype is None or qtype.startswith("recog"):
            p = 0.95 if qtype in (None, "recog_target", "recog_ref") else 0.3
        elif image_path is None:
            p = 0.7  # mild "yes" bias without image
        else:
            d = row["d"] if qtype == "positive" else -row["d"]
            p = self.lapse + (1 - 2 * self.lapse) / (1 + math.exp(-self.slope * (d - self.bias)))
            p = min(max(p + self.rng.gauss(0, 0.05), 1e-4), 1 - 1e-4)
        answer = "yes" if p >= 0.5 else "no"
        return {"p_yes": p, "logit_margin": math.log(p / (1 - p)), "answer": answer,
                "top_token": answer, "mass_yes_no": 1.0}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenes", default="data/scenes")
    ap.add_argument("--model", default="Qwen/Qwen2.5-VL-3B-Instruct")
    ap.add_argument("--out", required=True)
    ap.add_argument("--mock", action="store_true", help="use a fake model (pipeline test)")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--quant4", action="store_true", help="load the model in 4-bit (bitsandbytes)")
    ap.add_argument("--label", default=None, help="model label stored in the results (default: model id)")
    ap.add_argument("--limit", type=int, default=None, help="only the first N scenes (debugging)")
    ap.add_argument("--controls", action="store_true",
                    help="balanced recognition negatives and uniform-image control (once per variant/axis)")
    ap.add_argument("--lang", choices=["en", "es"], default="en",
                    help="es: Spanish questions identical to the human study (spatial questions only)")
    ap.add_argument("--max-variant", type=int, default=None,
                    help="only variants with index < N (e.g. 4 = the variants shown to human observers)")
    ap.add_argument("--paraphrase-levels", type=float, nargs="*", default=[],
                    help="|d| values at which the paraphrase and geometric wordings are also asked")
    args = ap.parse_args()

    scenes = pd.read_csv(os.path.join(args.scenes, "scenes.csv"))
    if args.max_variant is not None:
        scenes = scenes[scenes.variant < args.max_variant]
    if args.limit:
        scenes = scenes.head(args.limit)
    model = MockModel() if args.mock else HFModel(args.model, dtype=args.dtype, quant4=args.quant4, lang=args.lang)
    model_name = args.label or ("mock" if args.mock else args.model)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fields = ["model", "scene_set", "image_size", "scene_id", "axis", "variant", "base_variant", "perp_sign",
              "d", "ambiguous", "overlap", "condition", "qtype", "question", "gt", "p_yes", "logit_margin",
              "answer", "top_token", "mass_yes_no", "n_visual_tokens", "n_input_tokens"]
    done = set()
    if os.path.exists(args.out):  # resume after a Colab disconnection
        prev = pd.read_csv(args.out)
        done = set(zip(prev.scene_id, prev.condition, prev.qtype))
    f = open(args.out, "a", newline="")
    writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore", restval="")
    if not done:
        writer.writeheader()

    def run(row, condition, qtype, question, image_path, gt=None):
        if (row["scene_id"], condition, qtype) in done:
            return
        if args.mock:
            res = model.score(question, image_path, row=row, qtype=qtype)
        else:
            res = model.score(question, image_path)
        writer.writerow({
            "model": model_name, "scene_set": os.path.basename(os.path.normpath(args.scenes)),
            "image_size": row.get("image_size", 512), "scene_id": row["scene_id"], "axis": row["axis"],
            "variant": row["variant"], "base_variant": row.get("base_variant", row["variant"]),
            "perp_sign": row.get("perp_sign", ""), "d": row["d"], "ambiguous": row["ambiguous"],
            "overlap": row["overlap"], "condition": condition, "qtype": qtype,
            "question": question,
            "gt": gt if gt is not None else ("n/a" if condition in ("blind", "uniform") else ground_truth(row, qtype)),
            **res,
        })

    for i, row in enumerate(scenes.to_dict("records")):
        img = os.path.join(args.scenes, row["path"])
        questions = spanish_questions(row) if args.lang == "es" else spatial_questions(row)
        for qtype, q in questions.items():
            run(row, "image", qtype, q, img)
        if row["ambiguous"] and args.lang == "en":  # once per variant/axis (scene at d = 0)
            # blind control: the text does not depend on d, so one query per variant is enough
            for qtype, q in questions.items():
                run(row, "blind", qtype, q, None)
            if args.controls:
                for qtype, (q, gt) in recognition_questions(row).items():
                    run(row, "image", qtype, q, img, gt=gt)
                uimg = uniform_image(args.scenes, row)
                for qtype, q in questions.items():
                    run(row, "uniform", qtype, q, uimg)
            else:
                run(row, "image", "recog_target", f"Is there a {row['target']} in the image?{SUFFIX}", img)
                run(row, "image", "recog_ref", f"Is there a {row['reference']} in the image?{SUFFIX}", img)
        if any(abs(abs(row["d"]) - lv) < 1e-6 for lv in args.paraphrase_levels):
            for cond, table in (("para", PARA), ("geom", GEOM)):
                for qtype, q in templated_questions(row, table).items():
                    run(row, cond, qtype, q, img)
        if (i + 1) % 50 == 0:
            f.flush()
            print(f"{i + 1}/{len(scenes)} scenes")
    f.close()
    print(f"Done. Results in {args.out}")


if __name__ == "__main__":
    main()
