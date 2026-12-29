# Results and the report

[plug-medical-tools](../README.md). What a case gives back.

## Results

`agent.run(image)` returns a dict: `action` (`'report'` or `'refer'`), `findings_present`, `findings_absent`, `why`
(the guard's reason), `findings` (per finding: probability, interval, limits, verdict), and the whole conversation.
`show(result, image=image)` draws it as a card in a notebook, in light or dark as the system is, and prints it as
text in a terminal. `result_card(result)` gives the card as HTML for a page of your own.

## The report

`Agent(MedGemma(), [tool], report=True)`, `--report` on the command line, and the app and the page for a phone by themselves. The
order of a case is then:

1. **MedGemma looks at the image**, before any tool has spoken, and notes each lesion with its place: clear or possible.
2. **Your classifier reads the same image**, never the notes, and answers with its probability (the mean of the passes),
   their variance and the interval.
3. **MedGemma weighs both**, the image still in front of it, and hands in its decision.
4. **MedGemma writes the report** on the case as it was decided: what it saw, what was measured, what follows from both.

With [a tool that marks where to look](tools.md#a-tool-that-marks-where-to-look) the marks come before step 1 (in the app the model asks for them, or not, after step 2), and MedGemma's look is
at the image with the marks in it. The report may quote the numbers of the marks, like those of the classifier, and no others.
A whole number without a per cent sign is read as a count there, not as a percentage.

The look comes first because a number pulls what a language model sees: with a wrong result in the prompt, an earlier
MedGemma called 43 % of the eyes without the disease free of it, and 76 % without that result
([arXiv 2509.13234](https://arxiv.org/html/2509.13234)). Two rules hold it to its notes. A lesion it saw clearly while every
tool says absent sends the case to a doctor, also when it gives in to the number later. And the program checks the report: a
number nobody measured, a lesion it had not noted, one it left out, a word on treatment, and that part is written by the
program instead, and says so.

`agent.run` then also returns `seen` (the notes) and `report` (each part with who wrote it). What to look for is up to you:

```python
@medical_tool(name='classify_retinopathy', ..., variance=True,                 # tell the model the variance too
              signs={'haemorrhages': 'dark red blots', 'drusen': 'dull yellow spots'},     # the lesions, each with its look
              questions=['Where are the optic disc and the macula?'],          # what it describes first
              mild=['drusen'])                                                 # may be there although the tool says absent
```

A card has the same four keys. **The lesions are the weak part.** Earlier versions of MedGemma, not trained further, named
very few lesions and places right in photographs of the retina ([arXiv 2605.22414](https://arxiv.org/html/2605.22414)); for
MedGemma 2 nothing is published yet. It overlooks some, and now and then takes the macula for a haemorrhage. That is why its
notes can send a case to a doctor and never keep one from it. A case takes about twice as long as without the report.
