"""Report the image size actually processed and the number of visual tokens per input size.

Qwen2.5-VL resizes every image to a multiple of 28 px (dynamic resolution) and merges
2x2 patches of 14 px into one token, so the number of visual tokens is the quantity that
really changes in the resolution experiment. Only the processor is loaded (no GPU needed).

Usage:
    python src/count_tokens.py --model Qwen/Qwen2.5-VL-3B-Instruct --sizes 256 512 1024 --out results/tokens.csv
"""

import argparse
import csv

from PIL import Image


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen2.5-VL-3B-Instruct")
    ap.add_argument("--sizes", type=int, nargs="+", default=[256, 512, 1024])
    ap.add_argument("--out", default="results/tokens.csv")
    args = ap.parse_args()

    from transformers import AutoConfig, AutoProcessor
    proc = AutoProcessor.from_pretrained(args.model)
    cfg = AutoConfig.from_pretrained(args.model)
    tok_id = getattr(cfg, "image_token_id", None) or getattr(cfg, "image_token_index", None)
    rows = []
    for s in args.sizes:
        img = Image.new("RGB", (s, s), (255, 255, 255))
        msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": "hi"}]}]
        inp = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True,
                                       return_dict=True, return_tensors="pt")
        n_vis = int((inp["input_ids"][0] == tok_id).sum())
        grid = inp.get("image_grid_thw")
        processed = "" if grid is None else f"{int(grid[0][1]) * 14}x{int(grid[0][2]) * 14}"
        rows.append({"model": args.model, "input_size": s, "processed_size": processed, "n_visual_tokens": n_vis})
        print(rows[-1])
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
