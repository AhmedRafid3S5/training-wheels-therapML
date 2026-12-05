# Why model keeps on guessing randomly

## Observations
- Grad norms are blown up due to loss function, since model cannot understand the language, the loss function is adding too much noise
- To optimize for the loss function, the model learned to answer all MCQs as B since it was the majority answer class
- Increasing size of model or creating a deeper architecture did not help as well. 20M Param is not enough to score abover 25% in MMLU.

## Conclusion
- Randomly initialized model is not sufficient to learn English, Grammar and Knowledge all from a single MMLU benchmark.
- Finetuning on a per trained model is required.