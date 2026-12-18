# Thesis discussion: speech

About 1,280 words: 9 to 10 minutes at a calm pace, leaving a little room for pauses. The slide numbers match the deck.

---

## 1 · Cover (25 s)

Good morning. My name is Luca Villani, and my thesis is titled *Applying Explainability Methods to Financial Models*. Deep learning models for stock forecasting are usually compared only by their accuracy. In this work I looked at something else: what these models rely on, how stable that is, and what it means for the portfolios built from their predictions.

## 2 · The problem (50 s)

The starting point is that the signal these models try to capture is very weak. The rank correlation between the predicted scores and the realised returns, the RankIC, is close to zero for all six models I studied: at the five-day horizon, its mean lies between minus and plus zero point zero zero eight.

And the portfolios are unstable. If I train the same model twice, changing only the random seed, the two top-ranked portfolios overlap by only four to forty-nine percent on average.

So, if a decision changes with the random initialisation, what has the model actually learned? Explainability methods can help answer that, provided their explanations are reliable.

## 3 · Research questions (20 s)

I turned this into six research questions. The first four are about the explanations: which features matter, whether models agree, how much the attributions vary, and whether they hold across market regimes. The last two are about the portfolio. I will answer them one by one.

## 4 · Setup (50 s)

I studied six models in two groups. MASTER, MATCC and FactorVAE read the Alpha158 features: twenty days of one hundred and fifty-seven engineered indicators, in seven families. HIST, DiscoverPLF and FinFormer read Alpha360: six raw price and volume series over sixty days.

All of them follow the protocol of the FinBench benchmark: five universes, three horizons and three seeds, for one thousand two hundred and forty-two runs. I could explain seven hundred and fifty-six of them: explaining them all was beyond the computing power available, so the two largest universes, the S&P 500 and the STOXX Europe 600, are not explained. Everything runs in one package I wrote, xaifin, whose predictions match the FinBench code within two millionths.

## 5 · Alpha158 models (35 s)

On the next two slides, the dark blocks are the ones that mix the stocks of a day. MASTER rescales the features with a gate driven by the market, then alternates attention over the days of each stock and across stocks. MATCC builds on MASTER, adding the market trend and a causal recurrent block. FactorVAE is a factor model trained as a variational autoencoder, where an encoder that sees future returns teaches a predictor that only sees the past.

## 6 · Alpha360 models (30 s)

HIST splits each stock into what it shares through predefined concepts such as sectors, what it shares through hidden concepts, and an individual part. DiscoverPLF infers latent components at three time scales, then uses HIST's modules. FinFormer fuses a temporal branch with attention across stocks through a gate. Their internal signals cannot be compared across models, so I used model-agnostic attribution methods.

## 7 · Method (40 s)

The main method is Integrated Gradients, together with exact Shapley values on the feature families. Before using them, I checked them. Removing the inputs in the order given by Integrated Gradients lowers the score more than random removal in all fifty-four evaluated runs, while plain gradients do so in only twelve. The family rankings agree with exact Shapley values at zero point nine nine. One limit: for MASTER, MATCC and HIST, the attributions barely change with the initial weights, so for them they say less about what was learned.

## 8 · RQ1: Which input features contribute most? (40 s)

The first question: which input features contribute most to the predictions of each model?

In the Alpha158 group, position and momentum come first, with about twenty percent of the attribution each, and candle patterns last, with eight. The three models differ by at most about three points per family. In the Alpha360 group, past prices dominate: momentum takes seventy-two percent. But these shares largely mirror how many columns each family has, and within the window the attribution follows the order in which the reference code feeds the columns, not the calendar.

## 9 · RQ2: Do different architectures rely on the same features? (40 s)

The second question: do different architectures trained on the same data rely on the same features?

On the same kind of information, yes; on the same features, no. Comparing two runs that differ in one factor only, the family rankings agree at around zero point eight, and still at zero point seven four between two different models. But two different models share only nine percent of their ten most important features. The reason is redundancy: many Alpha158 features are near-duplicates, and the credit moves among them from run to run.

## 10 · RQ3: How much does instability vary across models? (40 s)

The third question: to what extent does attribution instability vary across models?

I split the variance of the family attributions into model, seed, year, universe and their interactions. In the Alpha158 group the seed explains forty-three percent and the model only ten: for MASTER and FactorVAE, and also FinFormer, a new seed reorders the features as much as a new model. In the Alpha360 group the model explains forty-nine percent, but those differences follow the column order of the reference code. And the model factor includes every difference between the models, not only the architecture.

## 11 · RQ4: How stable are attributions across market regimes? (35 s)

The fourth question: how stable are the attributions across market regimes?

Very stable. Between calm years and the volatile years, 2020 and 2022, no family share moves by more than about three points, and the family rankings of consecutive years agree at zero point nine three either way. What changes is the performance: 2020 is the best year for five models, 2022 is negative for five. The regime changes what the models earn more than what they rely on.

## 12 · RQ5: Which features influence stock selection? (40 s)

The fifth question: which features influence the selection of stocks in a top-k portfolio?

The same ones that drive the score: the global feature rankings of the score and of the distance from the portfolio cut-off are practically identical. Shuffling a family replaces a large part of the portfolio, up to eighty-three percent for momentum in the Alpha360 models. Yet the RankIC drops by at most zero point zero one one. The features change which stocks are held, with almost no effect on the ranking skill.

## 13 · RQ6: How sensitive is the portfolio to small changes in the scores? (45 s)

The last question: how sensitive is the composition of the portfolio to small changes in the scores?

Very sensitive. For each held stock, I compared its distance from the cut-off with the seed noise of its score, how much it moves from one seed to another. Between forty-six and seventy-seven percent of the held positions are closer to the cut-off than this noise, so another seed could push them out. Across the eighteen model and universe pairs, this share tracks the actual difference between the portfolios of two seeds, with a correlation of zero point nine six.

## 14 · Conclusions (35 s)

To sum up: the results are compatible with a weak signal spread over redundant inputs, with training randomness shaping how it is used. The models agree on the kind of information; the seed, and in places the implementation, decide how the credit is shared and which stocks are held; and the explanations make this visible. This does not exclude a role of the architectures, which the design cannot separate from the other choices of the reference implementations.

## 15 · Limits and next steps (45 s)

The study has limits. The explanations describe weak models, not what drives returns. To stay comparable with FinBench, I kept some choices of the reference code, such as the Alpha360 input order and FactorVAE's label. The performance results are descriptive, without transaction costs. And for lack of computing power, the two largest universes are not explained. The next steps are to retrain the models without those choices and with a common loss, and to test whether averaging several seeds before ranking stabilises the portfolios, which the fragility measure makes directly testable.

Thank you for your attention. I'm happy to take your questions.
