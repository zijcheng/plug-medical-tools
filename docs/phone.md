# On a phone

[plug-medical-tools](../README.md). The commands here need [the package](../README.md#install-the-package), in its folder; the app for a
laptop does not bring them.

The phone as screen and camera, the pipeline unchanged on your machine:

```bash
python examples/card/make_cases.py        # the example tool: made-up images and a small trained network
medgemma-tools calibrate examples/card/tool.yaml --cases examples/card/cases/validation.csv
medgemma-tools phone --tool examples/card/tool.yaml --llm mock
```

Leave out `--llm mock` to run MedGemma 2, and put a card of your own in the place of the example. It prints an
address. Open it on a phone in the same network as the machine (the same Wi-Fi), choose or take a picture, and the page
shows [a report](../README.md#the-report) when the agent has read it: what MedGemma 2 saw in the image itself, what your classifier
measured, what follows from both, and what happens next. The guard has the last word. Under the report stands how it came
about, step by step, down to every turn of the model word for word. `--no-report` leaves out the look and the report: MedGemma
then only calls the tool and decides. From Python: `from medgemma_tools.phone import serve`, then
`serve(Agent(MedGemma(), [classify_pneumonia], report=True))`.

`--tool` takes several cards. With [a tool that marks lesions](../README.md#a-tool-that-marks-where-to-look) among them, say
`--tool examples/fundus/lesions.yaml --tool examples/fundus/tool.yaml`, the page shows under the report the image as that tool
marked it: a full line round a mark it is certain of, a broken line round one that is possible. Under the picture stands how many
marks each kind has, and, folded, the marks one by one. The classifier's number comes after it.

- **The image goes from the phone to your machine and no further** (online it takes [another way](#online-from-any-network)).
  It is held in memory, never written to a file, and dropped when it has been read. A small copy for the result card
  (112 pixels) and what the model wrote stay until the case is forgotten. With a tool that marks lesions, the image with
  the marks drawn in stays as long (at most 1,024 pixels a side; the page shows it at up to 880). Within the network it
  travels without https: use a network you trust.
- **The key in the address is the only lock.** A new one is made at every start; `--key` keeps one. A case and its
  result are forgotten an hour after the image was read; online, an hour after it came.
- **One image is read at a time**, in the order they came. The page shows what the model has written so far, and the
  result when it is there.
- **The first start** may bring a question from macOS or Windows whether Python may accept connections. Allow it, or
  the phone cannot reach the page.
- **The stand-in model writes two lines, not a reading.** With `--llm mock` the page shows what a model would be
  shown and answered, but only MedGemma 2 looks at the image and reasons about it.
- **An image of another kind than the tool was trained on** gets numbers all the same, and they mean nothing. Its passes
  may scatter or agree, so the interval is no reliable warning. [Show the tool the images it
  knows](../README.md#images-of-another-kind), and it refers most of the others.

It needs nothing beyond the package. With `pip install -e ".[phone]"` the terminal also shows the address as a code for
the phone's camera, which saves typing it. It has been run with MedGemma 2 behind it (the build with 4 bits a weight, on
a Mac), near by and online, in a browser the size of a phone, and its page has been opened on an iPhone.

## Online, from any network

```bash
medgemma-tools phone --tool examples/card/tool.yaml --llm mock --online
```

The same page at an address on the internet, over https, for a phone anywhere. A quick tunnel of Cloudflare leads from
that address to your machine. The program `cloudflared` opens it, without an account and without a change to your router
(macOS: `brew install cloudflared`; [other systems](https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/downloads/)).

- **The image passes through Cloudflare**, where it is in the clear between two stretches of https. The page says so
  before an image is chosen. For the images of patients, ask first whoever answers for them.
- **Whoever has the address can use the tools.** Online the key in it has 24 letters, and your machine answers the tunnel
  alone, not its own network.
- **The address lasts as long as the command runs**; the next start brings another one, and Cloudflare promises nothing
  about how long such a tunnel stays up. An address that stays needs a tunnel or a host of your own, which leads to
  `http://127.0.0.1:8000` on your machine (`--port` for another number): `--public-url https://eyes.example.org --key ...`
  in the place of `--online`, with a key of 16 characters or more.
- **Your machine does the work, so it has to stay awake.** On a Mac: `caffeinate -i medgemma-tools phone ...`, and leave
  the lid open.
