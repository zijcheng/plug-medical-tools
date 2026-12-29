# The app

[plug-medical-tools](../README.md). How to install it: [README](../README.md#install-the-app).

## Good to know

- **Your images stay on your laptop.** The page and MedGemma answer this laptop alone, and no image is sent anywhere or written to
  a file. It works without the internet once it is installed.
- **A report is kept for an hour**, or until Quit or Update. Print the page to keep it.
- **It costs nothing and asks for no password and no account.**
- **You can read what it does before you run it:** [`install.sh`](../install.sh), [`install.ps1`](../install.ps1), and
  [`install.py`](../src/medgemma_tools/install.py), which does the work. MedGemma 2, llama.cpp and uv come in fixed versions and are
  checked against their checksums; the Python packages come in the versions of [`laptop.txt`](../laptop.txt).
- **MedGemma 2 is Google's**, under [terms of its own](https://developers.google.com/health-ai-developer-foundations/terms).
  Installing it means that you accept them.
- **Where it has been run:** on one Mac with an Apple chip and 16 GB, and on GitHub's machines with Windows Server 2025 and
  Ubuntu 26.04, each from this line to a report of MedGemma 2 and an update. Not yet on somebody's own PC. If it fails, please
  [say so](https://github.com/zijcheng/plug-medical-tools/issues), with the last lines it wrote.


## The classifier in it

The app comes with a **practice classifier**: it finds a brighter square in grey noise and knows nothing of medicine. Three
pictures on its page are there to try: one with a clear square, one without, and one that is hard to tell. Another classifier
takes its place:

**Your own.** Describe it in [a card](tools.md#your-model-as-a-tool), [set its limits](limits.md#limits-and-the-guard), and name the card once; the
app keeps it. The app takes from the limits file how the probabilities are recalibrated, and applies no limit.

```bash
~/.medgemma-tools/venv/bin/medgemma-tools app --tool my_classifier/tool.yaml
```

In PowerShell: `& "$env:LOCALAPPDATA\medgemma-tools\venv\Scripts\medgemma-tools.exe" app --tool my_classifier\tool.yaml`

PyTorch is there already. Another package it needs is added with
`~/.medgemma-tools/uv pip install --python ~/.medgemma-tools/venv NAME`, in PowerShell with
`& "$env:LOCALAPPDATA\medgemma-tools\uv.exe" pip install --python "$env:LOCALAPPDATA\medgemma-tools\venv" NAME`.

**The fundus lesion localizer and segmentators** of [`examples/fundus`](../examples/fundus). A public MIT-licensed **pretrained binary fundus lesion localizer**
([`lesions.yaml`](../examples/fundus/lesions.yaml), using [`ClementP/fundus-lesions-segmentation-unet_seresnext50_32x4d`](https://huggingface.co/ClementP/fundus-lesions-segmentation-unet_seresnext50_32x4d)) outlines suspicious lesion regions to guide MedGemma 2 where to look alongside a retinal classifier card, and optional 4-class continual-learning cards ([`lesions_bayesian.yaml`](../examples/fundus/lesions_bayesian.yaml), [`lesions_deterministic.yaml`](../examples/fundus/lesions_deterministic.yaml)) are also included. *(The earlier binary yes/no referable diabetic retinopathy classifier was retired; a five-grade DR classifier is in training.)*

## Remove the app

Press **Quit** first. Then, on a Mac:

```bash
rm -rf ~/.medgemma-tools ~/Applications/"Plug Medical Tools.app"
```

On Linux:

```bash
rm -rf ~/.medgemma-tools ~/.local/share/applications/plug-medical-tools.desktop
```

On Windows, in PowerShell:

```powershell
Remove-Item -Recurse -Force "$env:LOCALAPPDATA\medgemma-tools"
'Desktop', 'Programs' | ForEach-Object { Remove-Item (Join-Path ([Environment]::GetFolderPath($_)) 'Plug Medical Tools.lnk') }
```
