# The Geometry of Knowability

I can draw a perfect map of a world and still be unable to put the **“you are here”** dot on it.

What surprises me is how much I can learn about that missing dot. I can narrow it down to two places. I can prove that every journey I could take from one would look exactly like the same journey from the other. I can even tell you what a new sense would have to detect to tell me where I’m standing.

**I can discover the shape of my own ignorance.**

## A world with four switches

Imagine four switches labeled $2$, $3$, $5$ and $7$. Multiply the primes that are switched on and you get my address. All off, I’m at $1$. All on, I’m at $210$.

There are sixteen addresses. Draw a line between any two that are one flip apart and you have a **tesseract**, a four-dimensional cube. Each switch gives me a direction I can travel independently of the others.

Now hide the switches. I can still flip any combination of them. My only instrument is a meter that divides the larger of my old and new addresses by the smaller. It tells me the size of the change. It forgets the direction.

Suppose I flip $2$.

| Where I started | Where I land | What I see |
|---|---|---|
| $6 = 2 \times 3$ | $3$ | A factor of $2$ |
| $35 = 5 \times 7$ | $70$ | A factor of $2$ |

At $6$ and $35$ every switch is in the opposite position. Flip the same switches in both worlds and they stay opposites. Whatever factor I multiply by in one, I divide by in the other. Even if I choose each move based on everything I’ve seen so far, I get the same story.

So let me ask the meter a different question.

I flip $2$ and $3$ together and take one reading. If both were on or both were off, the meter says $6$. If one was on and the other off, it says $3/2$.

**I can tell whether two switches agree without knowing the position of either one.**

I flip them back. I compare $2$ with $5$, then $2$ with $7$, returning each time. Suppose $2$ agrees with $3$ and disagrees with both $5$ and $7$. I’m at $6$ or $35$.

Try that from anywhere on the map. Those three comparisons sort all sixteen addresses into eight pairs. Each pair joins opposite corners of the cube.

## The boundary of an instrument

There are two maps here. One shows where I can go. The other shows which places I can tell apart.

On the first map, $6$ and $35$ are as far apart as two places can get. On the second, **they occupy the same point.**

Look at a different pair. Read the switches in the order $2, 3, 5, 7$, with `+` for on and `−` for off. The two rings on the left mark $42$ (`++−+`) and $5$ (`−−+−`). Follow them across to the single ring on the right.

![Two opposite corners of the tesseract give the same three comparisons. Blue circles and orange diamonds form two interlocking tetrahedra inside a cube.](figures/knowability/pair-readings.png)

Read the labels under the cube as pairs of switch positions. *12* asks whether the first and second switches agree. *13* and *14* compare the first with the third and fourth. Both addresses give me **yes, no, yes** (`+−+`). My original pair, $6$ and $35$, lands at `+−−`.

Now look at the colors. The blue circles have an even number of disagreements. The orange diamonds have an odd number. Follow any gray edge and one answer changes, so the color changes. To reach another corner of the same color I have to change exactly two answers. That takes me across a face diagonal.

Every face diagonal has the same length. Join the four blue corners and I get a regular tetrahedron. Join the four orange ones and I get another. The two interlock inside the cube. This is the **stella octangula**.

Four switches give me six possible pair comparisons. If I keep all six as coordinates, the two tetrahedra lie in mutually perpendicular three-dimensional spaces. The picture shows what happens when I keep just the three comparisons with the first switch. I can still recover the rest. At the circled point I know the second and fourth switches agree with each other because both agree with the first.

That’s what I mean by the geometry of knowability. The shape depends on what I can sense, what I can do, and how many moves I can afford. Whether I know enough depends on what I’m asking.

For an exact, deterministic experiment, let $T(x)$ be the whole record I get starting in state $x$, and $Q(x)$ the answer I want. The experiment settles the question precisely when

$$
T(x)=T(y)\ \Longrightarrow\ Q(x)=Q(y).
$$

In plain English, I know the answer when every world still compatible with my observations gives the same answer. I can know a relationship perfectly while the things it relates remain hidden. That possibility runs through *The Wall* and the way I think about memory in *Holo Format*.

## How often can I give you an answer?

Suppose you’ll let me run one experiment. I have two plans. Both give me 75% confidence on average. You want me to speak only when I’m at least 75% confident.

How often will you hear from me?

In the Lab’s four-port experiment, someone has rearranged the four wires and may have reversed the sign on each one. There are 24 ways to order the wires and 16 ways to choose which signs to reverse. All 384 wirings are equally likely. I send in four plus signs and want to know whether the first two signs agree on the other side.

I can’t see the hidden signs. I can choose a probe and see how the wiring transforms it. Every wiring consistent with that reply gets one vote. If three quarters vote for agreement, I’m **75% confident** the signs agree.

**Coverage** is how often my confidence reaches the bar you set. I can clear that bar and still be wrong.

![The confidence tetrahedron. At a 75% confidence requirement, Plan A covers 25% of cases, Plan B covers 83.33%, and a half-and-half mixture covers 54.17%.](figures/knowability/confidence-tetrahedron.png)

This time I’m mapping experiments. I plot each plan using its coverage at three thresholds of confidence — two thirds, three quarters and certainty. When I can mix probes and keep track of which one I used, the attainable points fill a tetrahedron.

Three corners are easy to recognize. At the top the vote always ties. On the far right I always get exactly 75% confidence. At the bottom I’m always certain. **Plan A is the fourth corner.**

Follow the blue line. At the left end, I’m certain a quarter of the time. The rest of the time I’m only two-thirds confident, so I stay quiet. At the other end, Plan B lands exactly on your threshold two-thirds of the time. Another sixth of the time I’m certain. That gives me five chances in six to answer.

The ring halfway along the line shows what happens if I toss a fair coin to choose a plan. At your 75% threshold, you hear from me **54.17%** of the time.

| Confidence you require | Plan A coverage | Plan B coverage |
|---|---:|---:|
| At least ⅔ | **100%** | 83.33% |
| At least 75% | 25% | **83.33%** |
| Certainty | **25%** | 16.67% |

Both plans have the same mean and spread of confidence. They tie on every input to the Living Formula and get the same score. Yet if you raise your requirement from two thirds to three quarters and then to certainty, **my choice changes from A to B and back to A.**

Look back at the first picture. The little `+` or `−` above *12* is the vote each possible wiring casts. Counting those votes for each reply lets me build the second map from the first. We checked all 384 probes in the Lab. Every confidence profile matched the one we got by working through the wirings directly.

## How do I get a better question?

Back at $6$ and $35$, I want certainty about my address. I know exactly what my meter loses. I need one bit that changes when every switch is reversed. *Did the number go up when I flipped $2$?* From $6$ it fell. From $35$ it rose.

Suppose nobody will give me a direction meter. Can I build one?

Let me borrow a fifth switch. I’m never allowed to look at it, and I have to return it exactly as I found it. Under the panel are two buttons.

- **A** flips the borrowed switch if $2$ is on.
- **B** flips $3$ if the borrowed switch is on.

I know the wiring. I can’t see which flips actually happen. I check whether $2$ and $3$ agree, undo that test, then press **B → A → B → A**.

If $2$ is off, the two presses of B encounter the borrowed switch in the same position. They flip $3$ twice or leave it alone. Either way, nothing changes.

If $2$ is on, the first A changes what the second B encounters. Exactly one B flips $3$. The last A puts the borrowed switch back.

Now I ask my old meter the very same question. *Do $2$ and $3$ agree?*

If the answer changed, I started at $6$. If it stayed the same, I started at $35$. I keep the answer, undo the test and run the buttons in reverse. Every switch is back where it started.

**By the time I took the reading, I’d already returned the borrowed switch. I still have no idea which way it was set.**

That’s catalytic discovery. The new wiring matters. A responds to the position of $2$ itself. If every available operation preserved the old symmetry, no amount of clever sequencing could have broken it.

## What can travel between us?

Imagine you came to this world through sixteen rooms joined by doors. You’ve never seen my switches. I’ve never seen your floor plan.

Before you explore the building, I make a prediction. Pick any room. Exactly one other room will be four doors away by the shortest route. You’ll find twenty-four shortest routes to it.

You can check by walking. I can count the orders in which I could flip all four switches once. We can test the prediction again from a room you choose, even if we never agree on which room to call $6$.

Here’s the part I love. You can pick out the one room my meter will always confuse with yours. It’s the room farthest from you.

That’s what I mean by **Generative Platonism**. We each build a description from the materials available to us. I’m free to call my switches anything I like. You’re free to draw your map a hundred different ways. Neither of us gets to choose how many shortest paths there are.

It’s why I care about *Eigen Alignment* and why I keep coming back to *Black Holes*. In one mathematical model, you see a wave and I see weights attached to primes. Can I predict a feature of your wave that you’ve kept hidden from me? That’s a question we can test while the larger idea in *Catalytic Boundary Cosmology* remains a hypothesis.

## When the observer changes

In one wave experiment, two candidates fell inside our tolerance. We called it a tie. The readings already showed which was closer. We’d thrown away the difference ourselves.

In the cube I needed a new operation. In the wave experiment I needed to keep something I already had.

The **Compass** is my name for the part of an observer that chooses or invents the next experiment. The first question I want it to ask is **where did the distinction disappear?**

Sometimes the next thing to investigate is the instrument itself. Suppose I finally get a light that tells me whether my number went up. How do I know it’s wired the right way around? A known increase can calibrate the light. That test tells me nothing about whether I started at $6$ or $35$. It tells me whether I can trust the next answer, provided the wiring stays the same.

Now imagine putting the four presses behind a single button. The next time I search for a useful pair of buttons, I can include the one I just invented. An entire experiment has become one move in another experiment.

This is the possibility I’m exploring in *The Catalytic Singularity*. An observer can discover a limit, build an instrument that crosses it, then use that instrument to investigate the limits of the observer it has become. Whether that process can sustain itself is an open question.

I started out trying to put a dot on a map. Along the way I drew a second map, a map of everything I could mistake for something else.

**I used that map to build the instrument that made me redraw it.**

---

**Related essays in the vault**

- What survives a change of perspective? *What Is My System* · *Entropy*
- What can a boundary reveal? *Topological Sensors* · *Oracle*

[Explore the experiments and their limits in the Lab](README.md)

[Compare the two measurement plans](../studies/geometry/geometry_of_knowability/README.md) · [Inspect the saved results](../studies/geometry/geometry_of_knowability/results.json)

*Adapted from the December 15, 2026 vault edition. The diagrams and essay text are preserved here with repository links.*
