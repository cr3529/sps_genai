# Assignment 5: Reinforcement Learning Theory

Codie Rose | APANPS5560 Applied Generative AI | December 2026

## Question 1: Value functions for three-word text generation

The vocabulary has three choices at each position: `I`, `like`, and `pizza`.
The policy chooses each word with probability (1/3), and the only rewarded
sentence is `I like pizza`, which receives (+10). Because the reward occurs
only at the terminal state and (γ=1), a state's value is the probability
of completing that exact sentence from the state, multiplied by 10.

### 1. All one-word and two-word states

There are three one-word states:

`[I]`, `[like]`, `[pizza]`

There are (3^2=9) two-word states:

`[I, I]`, `[I, like]`, `[I, pizza]`, `[like, I]`, `[like, like]`,
`[like, pizza]`, `[pizza, I]`, `[pizza, like]`, `[pizza, pizza]`.

### 2. Terminal states and rewarded states

Each of the three positions has three possible actions, so there are

\[
3\times 3\times 3=3^3=27
\]

three-word terminal states. Only one terminal state, `[I, like, pizza]`,
receives non-zero reward.

### 3. Requested state values

**(a) Empty state** `s_0=[]`

All three words must match the target. Under the uniform policy:

\[
P(\text{target}\mid [])=\frac13\cdot\frac13\cdot\frac13=\frac1{27}.
\]

Therefore,

\[
V([])=10\cdot\frac1{27}=\frac{10}{27}\approx0.3704.
\]

**(b) State** `s_1=[I]`

The next two words must be `like`, then `pizza`:

\[
P(\text{target}\mid[I])=\frac13\cdot\frac13=\frac19,
\qquad V([I])=10\cdot\frac19=\frac{10}{9}\approx1.1111.
\]

**(c) State** `s_2=[I, like]`

Only the final choice remains, and it must be `pizza`:

\[
P(\text{target}\mid[I,like])=\frac13,
\qquad V([I,like])=10\cdot\frac13=\frac{10}{3}\approx3.3333.
\]

**(d) State** `s_3=[I, pizza]`

This prefix already differs from the only rewarded sentence. No choice for
the third word can turn it into `I like pizza`, so

\[
P(\text{target}\mid[I,pizza])=0,
\qquad V([I,pizza])=10\cdot0=0.
\]

## Question 2: Q-learning update

The Q-learning update rule is

\[
Q(s,a)\leftarrow Q(s,a)+\alpha\left[r+\gamma\max_{a'}Q(s',a')-Q(s,a)\right].
\]

For the current state `[I]` and action `like`, the next state is `[I, like]`.
The reward on this transition is (r=0), because the sentence is not yet
complete. The given next-state values are 1.0, 0.5, and 2.0, so

\[
\max_{a'}Q([I,like],a')=2.0.
\]

Substitute (Q([I],like)=1.0), α=0.5, and γ=1:

\[
\begin{aligned}
Q_{new}([I],like)
&=1.0+0.5\left[0+1(2.0)-1.0\right]\\
&=1.0+0.5(1.0)\\
&=\boxed{1.5}.
\end{aligned}
\]
