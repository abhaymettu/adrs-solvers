# Optimal GPU placements for all 50 ADRS cases, checked in Lean

I wrote a program to put language models on GPUs. Suppose I hand you the placement it found and tell you it's optimal. What would I have to send along with it to convince you?

For one of the examples, this is enough.

```
3  1  1  2  1  0  3  3  1  1
```

## Try splitting up this pair

The problem comes from [ADRS](https://arxiv.org/abs/2510.06189). Each GPU has 80 GB of memory. Some of it holds the models. The rest holds the cache they use while serving requests. Put another model on a GPU and two things happen at once. You give it more requests to serve and less space to serve them in.

The benchmark divides each model's request rate by its latency target. Call that its load. Add the loads on a GPU and divide by the space left for cache. That's the pressure on that GPU. I want the highest pressure to be as low as possible.

Take case 22. I put models 6 and 2 on the same GPU. They occupy 20 and 11 GB and have loads of 1 and 1/7. That leaves 49 GB for cache.

```
(1 + 1/7) / 49 = 8/343
```

This is the busiest GPU in my placement. You might move model 2 to another GPU. Maybe you could make room for it by moving a third model. You can start over and move all ten if you like.

## How much cache does a model need?

To serve a load of 1 at pressure 8/343, you need 343/8 GB of cache. Add the 20 GB the model takes up, and its effective size is 62.875. Do the same calculation for model 2 and you get 17.125.

They add to exactly 80. That makes sense. I chose the pressure by looking at this pair.

Now keep those effective sizes fixed. If you can beat my placement, every GPU in yours has to come in **strictly below 80**. A single tie anywhere leaves your worst pressure at least as high as mine.

## Spend the credits

The little list at the top assigns credits to models 0 through 9. Model 6 has three. Model 2 has one. They carry four credits together.

How many credits could you put on a GPU if you had to stay below 80?

- Start with a three-credit model. Even the lightest one takes 62.875. The lightest other model worth anything takes 17.125. You're already at 80.
- There's only one two-credit model. It takes 46.725. The two lightest one-credit models take 17.125 and 21.359375. That puts you over.
- Try four one-credit models. Even the four lightest add up to more than 80.

So you can put at most three credits on each GPU. You have five GPUs. That's 15 credits. Add up the list again.

**There are 16.**

Allow equality and models 6 and 2 can share a GPU again. That's where I put the last credit.

## Where did the list come from?

I asked a linear program to price the models. I gave it every group that fit strictly below the threshold, 52 groups in this example including the empty one. Each group could cost at most one unit. I asked it to make the sum of all the prices as large as possible.

If the total exceeds the number of GPUs, I have a proof. I can multiply through to get small integers and throw away the linear program. This is an old idea from [Gilmore and Gomory's 1961 paper on cutting stock](https://doi.org/10.1287/opre.9.6.849), and [this overview](https://en.wikipedia.org/wiki/Cutting_stock_problem) is free to read. It can fail if a fractional packing fits where an integer one can't.

I tried this on all 50 public placement problems. It worked on every one. In each certificate the total exceeds the available credits by exactly one. The [upstream program called best_program](https://github.com/UCB-ADRS/ADRS/blob/2139fd86c0be3fb41c75768033fa8af5e4872c1a/openevolve/examples/ADRS/prism/best_program.py) reached the optimum on 31 of them. My search reached it on all 50.

## Checking the answer without the search

The search uses floating point and can stop when it runs out of nodes. The [checker](adrs/credits.py) uses fractions. I also wrote a [Lean proof](lean/Optimality.lean) that counts the credits on any assignment and checks the pressure inequalities. It takes the [50 concrete inputs](lean/Cases.lean) as given. A [separate comparison](docs/provenance.md) checks them against the public benchmark.

In the [repository](https://github.com/abhaymettu/adrs-solvers), run the following with Python 3.11 or newer. You don't need a GPU.

```
python3 -m adrs verify --case 22
python3 -m adrs.credits
```

The second command checks 4,526 groups across the whole suite. I can now check someone else's solver against the same answers. If it finds a better score on these exact inputs, the first thing I'd check is whether all the models made it onto a GPU.
