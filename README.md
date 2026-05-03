# Face Morphing

Morphs between two faces by warping each image along a triangulated mesh of
corresponding feature points while cross-dissolving their pixel values. Also
computes the population average ("mean face") of an annotated dataset,
extrapolates away from that mean to produce caricatures, and synthesizes
gender-swapped portraits.

Full writeup: [martinhodde.com/projects/face-morphing](https://martinhodde.com/projects/face-morphing/)

## Setup

```
pip install -r requirements.txt
```

## Run

```
python main.py
```

A single sweep generates every figure in the writeup:

- a mid-way face and a 45-frame morph sequence between the two supplied
  portraits, covering *Computing the "Mid-Way Face"* and
  *The Morph Sequence*
- the population average over the annotated Danes set, covering
  *The "Mean Face" of a Population*
- warps of the author into the mean (and vice versa), plus four
  extrapolated caricatures at α = -1.0, -0.5, 1.5, 2.0, covering
  *Caricatures: Extrapolating from the Mean*
- a male → female reprojection through the Danes-women mean, covering
  *Gender Change*

Correspondences for the supplied portraits are pre-serialized under
`coordinates/`. To pick your own, uncomment the labelled section at the
top of `correspondence.py`.
