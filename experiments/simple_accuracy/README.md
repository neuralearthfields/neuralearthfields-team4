# Table-free accuracy model

Trial `c451b1e82b16` maps longitude and latitude to a point on the unit sphere. Fixed sine and cosine functions describe position at twelve scales. Three hidden layers learn the relationship between position and WorldCover labels from the training blocks. The only fitted values are the weights and biases of the network.

The archived export scored **69.75%** on the fixed geographic holdout and **71.11%** on the public test. A CPU rescore gave 383,864 correct holdout predictions and the original CUDA run gave 383,865, out of 550,378. Both scored 1,888 of 2,655 on the public test.

```sh
uv run experiments/simple_accuracy.py --data data --output outputs/simple_accuracy
```
