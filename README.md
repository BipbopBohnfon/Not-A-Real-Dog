# That's Not a Real Dog

A small image classifier that looks at a picture and decides whether it's a real dog, a drawing of a dog, or not a dog at all. It's a YOLOv8 Nano classification model trained with transfer learning, wrapped in a Streamlit app so you can upload a photo and get a verdict. Three classes: `real_dog`, `fake_dog`, and `not_dog`.

<div style="display: flex; gap: 16px; align-items: flex-start;">
  <img src="docs/realdog.png" alt="realdog" style="height: 300px; width: auto;" />
  <img src="docs/fakedog.png" alt="fakedog" style="height: 300px; width: auto;" />
  <img src="docs/notdog.png" alt="notdog" style="height: 300px; width: auto;" />
</div>

## What this is and why it exists

This started as a final project for CSCI 581, and I'll be honest about the motivation: I made it because it's funny. Distinguishing a muffin from a chihuahua is one of those ML party tricks that has been done to death, so I aimed the same idea at a slightly weirder target, telling apart photos of real dogs from drawings of dogs from things that aren't dogs at all. There's no real-world use case here. Nobody's life is improved. The best I can claim is that it might get a chuckle out of someone having a rough Monday.

Under the hood it's a normal supervised image classifier built on transfer learning, so even though the subject is silly, the pipeline (scrape, preprocess, dedupe names, train, benchmark, deploy) is the same one you'd use for something serious.

## What it does

- Classifies an uploaded image into one of three classes: `real_dog`, `fake_dog` (drawings and paintings of dogs), or `not_dog`.
- Reports the model's confidence as a percentage.
- Runs as a Streamlit web app you point a browser at, so there's no command line involved once it's up.
- Ships with the training, benchmarking, and data-collection scripts so you can retrain it on your own data if you want to.

## How it works

The model is `yolov8n-cls`, the Nano classification variant from Ultralytics, fine-tuned on my three-class dataset. Training is the usual setup for this kind of thing: stochastic gradient descent minimizing cross-entropy loss, with the gradients produced by backpropagation. A softmax over the final layer turns the logits into a probability distribution across the three classes, and the class with the highest probability is the verdict. Ultralytics and YOLO handle the optimizer, the pooling layers, and the backprop internally, so the heavy math is black-boxed. My job was mostly assembling a clean dataset and choosing reasonable hyperparameters.

The full pipeline, roughly in order:

1. `collection/e6_scraper.py` and `collection/fa_scraper.py` pull images by tag for the `fake_dog` class (drawings of dogs). Safe-rating filters are applied in the search queries.
2. `collection/preprocess.py` resizes and center-crops everything to 256x256 RGB.
3. `collection/name_process.py` strips shell metacharacters out of filenames so nothing downstream chokes on a weird character.
4. `rename.py` reassigns every file a random numeric name so that alphabetical ordering doesn't sneak any bias into the splits.
5. `train.py` fine-tunes `yolov8n-cls` on the prepared dataset using AMD ROCm for hardware-accelerated training.
6. `benchmark.py` runs the trained weights against the held-out test set and produces the metric plots.
7. `deploy.py` serves the model as a Streamlit app where you upload an image and see the classification.

The `real_dog` images came from the Stanford Dogs dataset, and the `not_dog` images came from COCO with category 18 ("dog") removed via the COCO API, so the negatives are real photos that just happen to not contain a dog. The data was split 80/10/10 into train, validation, and test.

## Requirements

Training was done in a conda environment on Linux with an AMD GPU using ROCm. You'll need:

| Package | Version / note |
| --- | --- |
| Python | 3.x (whatever your conda env ships) |
| Ultralytics | for YOLOv8 |
| Torch | 2.5.1 |
| TorchVision | 0.20.1 |
| Pillow | image loading and preprocessing |
| Streamlit | the deployment app |
| matplotlib, seaborn, scikit-learn, tqdm | only needed for `benchmark.py` |
| PyTorch Triton ROCm | AMD only, from https://download.pytorch.org/whl/rocm6.1 |

If you're on NVIDIA, you can ignore the ROCm pieces and the environment variables in `train.py`; install the CUDA build of Torch instead.

## Setup

1. Create and activate a fresh conda environment.
2. Install the packages from the table above.
3. If you're on an AMD card, note that `train.py` exports two environment variables at the top:

   ```python
   os.environ["HSA_OVERRIDE_GFX_VERSION"] = "10.3.0"
   os.environ["ROCM_PATH"] = "/opt/rocm"
   ```

   The `HSA_OVERRIDE_GFX_VERSION` value is specific to the card it was trained on (a 6800 XT). If you have a different AMD GPU, you'll need the value the Arch wiki or the ROCm docs list for your architecture. I don't fully understand the override myself; I just did what the wiki told me to do and it worked.

## Running it

### Classify an image (the fun part)

The trained weights live at `model_to_test/best.pt`. To launch the app:

```bash
streamlit run deploy.py
```

Streamlit opens on port 8501 by default. Upload a `.jpg`, `.png`, or `.jpeg`, and the app shows your image, the verdict, and a confidence score. If the verdict is `fake_dog` it tells you "That's not a real dog!", and if it's `not_dog` it tells you it isn't a dog at all. You may learn something unsettling about your pet.

![streamlit](docs/streamlit.png)

### Train your own

Put your three class folders under `dataset/train` and `dataset/val` (folder names become the class labels, so `fake_dog`, `not_dog`, `real_dog`), then run:

```bash
python train.py
```

The trained weights land in `runs/classify/train/weights`. A couple of gotchas baked into the script:

- `batch=512` assumes a fair amount of VRAM. If you have less than 8 GB, drop the batch size in `train.py` before running.
- There are commented-out lines pointing `data` at `/mnt/tmpfs/dataset` and `/mnt/ramdisk/dataset`. During training I mounted the dataset on a tmpfs RAM disk to speed up disk reads. If you uncomment those, point them at a path that actually exists on your machine, or just leave them commented and use the default `dataset` folder next to the script.
- `epochs` is set to `2` in the committed version, which is really just a smoke-test value. The runs that produced the saved weights used 10, 50, and 100 epochs.

### Benchmark

With weights at `model_to_test/best.pt` and a test set at `dataset/test`, run:

```bash
python benchmark.py
```

It writes out `benchmark_metrics_bar.png`, `benchmark_roc_curve.png`, and `benchmark_confusion_matrix.png`. I'll admit `benchmark.py` was generated with help from Google Gemini, because I really don't enjoy wrangling matplotlib by hand. The metric calculations and inference loop are straightforward scikit-learn and Ultralytics; the plotting code is the part I outsourced.

## Results

I trained three runs at different lengths so I could see where the accuracy plateaued. Top-1 validation accuracy from each run's `results.csv`:

| Training length | Best top-1 accuracy (val) |
| --- | --- |
| 10 epochs | ~0.926 |
| 50 epochs | ~0.925 |
| 100 epochs | ~0.933 |

The honest read here is that 10 epochs already gets you most of the way, and pushing to 100 buys less than a point of accuracy while the training loss keeps dropping (a sign it's starting to memorize rather than generalize). On the held-out test set, `benchmark.py` reported precision and recall both around 0.96, which makes the F1 about 0.96 as well.

The pre-generated benchmark plots are checked into the repo root:

<div align="center">

  <h3>Confusion Matrix</h3>
  <img src="docs/benchmark_confusion_matrix.png" alt="Confusion matrix" style="height: auto; width: 600px;" />

  <h3>Metrics Bar Chart</h3>
  <img src="docs/benchmark_metrics_bar.png" alt="Metrics bar chart" style="height: auto; width: 600px;" />

  <h3>ROC Curve</h3>
  <img src="docs/benchmark_roc_curve.png" alt="ROC curve" style="height: auto; width: 600px;" />

</div>

## Known issues and limitations

- The classifier has a noticeable false-positive rate for `real_dog` when shown a `not_dog` image. My best guess is that a lot of the Stanford Dogs photos have humans holding or playing with the dog, and a lot of the COCO `not_dog` images also contain humans, so the model has learned to associate "a person is present" with "dog" more than it should. The fix would be cleaner negative data, not a bigger model.
- The committed `train.py` has `epochs=2`, which trains a barely-functional model. That's intentional as a quick sanity check, but it means you can't just clone and run it and expect good weights. Use the provided `model_to_test/best.pt` for inference, or bump the epoch count for a real training run.
- A couple of the helper scripts are rough. `rename.py` and `collection/name_process.py` have unfinished or broken control flow as committed (a `while True` with no body in `rename.py`, an undefined `files` in `name_process.py`), so treat them as references for the approach rather than turnkey tools. They did their job on my machine during the original run; cleaning them up is on the list below.
- The ROCm setup is finicky and tied to specific hardware. If you're not on the exact card I used, expect to spend time on environment variables before training will start.

## Next steps

- Rebalance the negatives so "person present" stops leaking into the `real_dog` class, probably by filtering COCO `not_dog` images to ones without people, or by adding photos of people without dogs to the `not_dog` set.
- Fix `rename.py` and `name_process.py` so the data-prep scripts run end to end without hand-holding.
- Host the Streamlit app properly instead of forwarding port 8501 from my desktop, so anyone can find out whether their dog is, in fact, a real dog.

## Credits and attribution

Written in Python. The model is Ultralytics YOLOv8n-CLS via transfer learning. Of the code here, roughly 40% is new for this project, about 40% is reused from an earlier personal scraping project (`fa_scraper.py`, `e6_scraper.py`, `name_process.py`, `preprocess.py`), and the benchmarking/plotting script was generated with Google Gemini. Datasets used: Stanford Dogs (real dogs), COCO 2014 with category 18 removed (not dogs), and tagged art scraped for the fake-dog class.
