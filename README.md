# Where Do Vision-Language Models Lose Track of Left and Right?

Code, data and paper for *"Where Do Vision-Language Models Lose Track of Left
and Right? A Psychometric Diagnostic of Spatial Answers for Robot Perception"*
(M. Sarasti, K. Ortega, D. Zapata, G. Holguín, M. Holguín — Universidad
Tecnológica de Pereira), submitted to IEEE LatinIoT 2027.

One of two synthetic objects is moved across the decision boundary of a
spatial relation (left/right, above/below) in controlled steps. The answers of
the VLMs are fitted with a psychometric function (crossing point, transition
width, floor, lapse) and compared with 13 human observers on the same
trials. A decision rule asks each relation together with its complement and
abstains on contradiction.

Models: Qwen2.5-VL-3B-Instruct, Qwen2.5-VL-7B-Instruct (4-bit NF4) and
SmolVLM2-2.2B-Instruct, zero-shot on an NVIDIA T4 (Transformers 5.22.1,
PyTorch 2.14.1, bitsandbytes 0.50.2).

## Repository layout

```
src/generate_scenes.py    synthetic scenes + scenes.csv with exact geometry
src/run_vlm.py            queries a VLM, records the greedy answer and p_yes
src/count_tokens.py       number of visual tokens per input size
src/build_human_study.py  web version of the task for human observers
src/report.py             psychometric fits, hypotheses H1-H3, controls, Fig. 2
src/revision.py           human-model binary comparison, temperature, 4-bit
                          control, decision experiment, Fig. 3
src/method_figure.py      flowchart (Fig. 1)
notebooks/pilot_colab.ipynb   end-to-end run on Google Colab
data/scenes, data/conf    pilot and held-out scene sets (images + scenes.csv)
results/*.csv             raw model outputs
results/human/*.csv       anonymized human responses (16 sessions, 13 included)
analysis/                 tables and figures used in the paper
paper/                    IEEE LaTeX source and PDF
```

## Reproducing the analysis

```bash
pip install -r requirements.txt
# fine sets at three resolutions (not stored; regenerated deterministically)
for s in 256 512 1024; do
  python src/generate_scenes.py --out data/fine_$s --axes horizontal --variants 8 --dmax 0.1 --steps 41 --size $s
done
# held-out set
python src/generate_scenes.py --out data/conf --variants 12 --skip 12 --cross-perp

# model runs (GPU), e.g.
python src/run_vlm.py --scenes data/conf --model Qwen/Qwen2.5-VL-3B-Instruct --controls \
    --paraphrase-levels 0.035 0.105 0.35 --out results/conf_qwen25vl3b.csv

# analysis (2000 cluster-bootstrap resamples)
python src/report.py --results results --out analysis --n-boot 2000
python src/revision.py --results results --scenes data/conf --out analysis
```

## Human data

Participants completed the task anonymously after giving consent. Each file
`results/human/respuestas_<ID>.csv` holds one session (332 trials) with a
random session ID, the display size and the answers; no personal data were
collected. Exclusion rules fixed before analysis: accuracy below 90% on easy
trials (|d| ≥ 0.21) or images displayed below 512 px. Sessions `pwfnufne` and
`2lckd1xc` (easy-trial accuracy) and `uhblvjfb` (phone, 320 px) are excluded;
`src/report.py` applies these rules automatically (`analysis/human_quality.csv`).

## Displacement convention

Normalized by the image size, with the origin at the top-left corner:
horizontal `d = (x_target - x_reference) / W` (`d > 0`: *right of*);
vertical `d = (y_reference - y_target) / H` (`d > 0`: *above*).
Scenes with `d = 0` are marked `ambiguous` and excluded from accuracy.
