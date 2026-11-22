# Spatial Reliability of Open-Weight VLMs: A Psychometric Pilot

Code for a controlled pilot study that measures how the spatial answers of
open-weight vision-language models (VLMs) change as the real position of an
object changes. Prepared for a short paper at IEEE LatinIoT 2027 and as a
first step of a master's thesis at Universidad Tecnológica de Pereira.

## Idea

1. **Generate** two-object scenes whose geometry is known exactly. One object
   (the *target*) moves in small steps to the left/right or above/below a fixed
   *reference* object.
2. **Ask** each VLM binary questions ("Is the red circle to the right of the
   blue square?") and read the probability of "yes" directly from the logits.
3. **Fit** a transition (psychometric) curve to those probabilities and report
   the decision boundary, the sensitivity and the bias of each relation.
4. **Control** for shortcuts: mirror pairs (+d / −d), complementary questions
   (right vs. left), questions without the image, and an object-recognition check.

## Repository layout

```
src/generate_scenes.py   synthetic scenes + scenes.csv with exact coordinates
src/run_vlm.py           queries a Hugging Face VLM (or a mock model) and saves answers
src/analyze.py           metrics, LaTeX table and transition-curve figures
src/risk.py              robot-level risk: P(wrong relation) vs separation, minimum safe separation
src/build_human_study.py self-contained HTML test for human observers (same scenes and questions)
notebooks/pilot_colab.ipynb   end-to-end run on Google Colab (GPU)
paper/                   IEEE LaTeX source of the short paper
```

## Quick start

```bash
pip install -r requirements.txt

# 1. scenes: 12 visual variants x 2 axes x 21 displacements = 504 images
python src/generate_scenes.py --out data/scenes --variants 12

# 2. pipeline test without GPU (fake model)
python src/run_vlm.py --scenes data/scenes --mock --out results/mock.csv

# 3. real models (GPU)
python src/run_vlm.py --scenes data/scenes --model Qwen/Qwen2.5-VL-3B-Instruct --out results/qwen25vl3b.csv
python src/run_vlm.py --scenes data/scenes --model HuggingFaceTB/SmolVLM2-2.2B-Instruct --out results/smolvlm2.csv

# 4. analysis
python src/analyze.py --results "results/qwen*.csv" "results/smol*.csv" --out analysis
```

### Additional experiments

```bash
# fine sweep near the boundary at three image sizes (is the blind zone fixed in pixels?)
for s in 256 512 1024; do
  python src/generate_scenes.py --out data/fine_$s --axes horizontal --variants 8 --dmax 0.1 --steps 41 --size $s
done
# larger model in 4-bit on a 16 GB GPU
python src/run_vlm.py --scenes data/scenes --model Qwen/Qwen2.5-VL-7B-Instruct --quant4 --out results/qwen25vl7b.csv
# robot-level risk and minimum safe separation
python src/risk.py --results "results/*.csv" --out analysis --workspace-cm 60
# human observers: open the HTML, each participant downloads human_<ID>.csv into results/
python src/build_human_study.py --sets data/scenes data/fine_512 --variants 4 --out human_study.html
```

`run_vlm.py` appends to its output file and skips scenes already processed, so
it can be resumed after a Colab disconnection.

## Displacement convention

Normalized by the image size, with the image origin at the top-left corner:

- horizontal: `d = (x_target - x_reference) / W`, so `d > 0` means *right of*;
- vertical: `d = (y_reference - y_target) / H`, so `d > 0` means *above*.

Scenes with `d = 0` are marked `ambiguous` and excluded from accuracy. Scenes
where the two objects overlap are flagged in `scenes.csv` (`overlap`).

## Metrics (src/analyze.py)

| Metric | Meaning |
| --- | --- |
| `accuracy`, `acc_near`, `acc_far` | Greedy-answer accuracy, overall and for small (|d| ≤ 0.105) and large (|d| > 0.21) displacements |
| `boundary_b` (+ 95% CI) | Displacement where P(yes) = 0.5; ideal value 0 (decision boundary, not a discrimination threshold) |
| `slope_k`, `width_10_90` | Sensitivity of the transition; width = displacement range between 10% and 90% "yes" |
| `mirror_both_correct` | Fraction of (+d, −d) pairs answered correctly in both cases |
| `contradiction_rate` | Fraction of scenes where "right?" and "left?" get the same answer |
| `monotonicity_viol` | Fraction of steps where the answer goes back from yes to no as the relation becomes more true |
| `blind_yes_rate` | "Yes" rate when the same question is asked without the image |
| `recognition_rate` | Whether the model recognizes both objects at all |

Confidence intervals use a bootstrap over visual variants.
