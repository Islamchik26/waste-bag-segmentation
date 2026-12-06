# Deploying the demo

The demo is a Gradio app ([app/](../app/)) that runs on a free CPU Space on Hugging Face. The weights live
in a separate Hub model repo and the app downloads each model the first time it is used.
Replace `USER` with your Hugging Face username.

## 1. Run it locally

```bash
pip install -r requirements.txt -e . gradio huggingface_hub
python scripts/stage_weights.py --runs-dir outputs/runs --repo-id USER/waste-bag-models
WEIGHTS_DIR=outputs/hub_weights python app/app.py      # http://127.0.0.1:7860
```

`stage_weights.py` copies each run's `best.pt` to `outputs/hub_weights/<model>/best.pt` and writes the model
card (`README.md`). YOLO checkpoints store absolute training paths (for example Google Drive folders); the
script replaces them with relative paths and refuses to stage a file that still contains a Colab or Drive path.

## 2. Upload the weights

Create a token with *write* access at <https://huggingface.co/settings/tokens>, then:

```bash
hf auth login
hf upload USER/waste-bag-models outputs/hub_weights . --repo-type model --commit-message "Add weights"
```

This uploads 13 files (about 870 MB) and the model card. The command creates the repo if it does not exist
yet and can be re-run to resume an interrupted upload.

## 3. Create the Space

```bash
hf repos create USER/waste-bag-explorer --repo-type space --space-sdk gradio --public
hf upload USER/waste-bag-explorer app . --repo-type space \
  --exclude "examples/*" --exclude "__pycache__/*" --commit-message "Add app"
```

The Space installs `app/requirements.txt` (CPU PyTorch and this repository's package from GitHub) and
`app/packages.txt`. The first build takes a few minutes.

If your username is not `Islamchik26`, open the Space's *Settings → Variables and secrets* and add the
variable `WEIGHTS_REPO = USER/waste-bag-models`, then restart the Space.

Example photos are excluded on purpose. To add some, put approved `.jpg` files in `app/examples/` and
upload them with `hf upload USER/waste-bag-explorer app/examples examples --repo-type space`.

## 4. Update

- App code: re-run the `hf upload ... app .` command.
- Package code (`src/wastebags`): push to GitHub, then *Settings → Factory rebuild* in the Space.
  The Space installs the package from the `main` branch.
